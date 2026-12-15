#!/usr/bin/env python3
"""Diagnose CUDA precision, then validate ONE full sample; never train models."""
import argparse
from contextlib import nullcontext
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.environ['JAX_PLATFORMS'] = 'cuda'
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')


def gpu_memory():
    command = ['nvidia-smi', '--query-gpu=index,name,driver_version,memory.total,memory.used,memory.free', '--format=csv']
    try:
        return subprocess.check_output(command,text=True,stderr=subprocess.STDOUT,timeout=10).strip()
    except (OSError,subprocess.SubprocessError) as error:
        return 'nvidia-smi unavailable: '+str(error)


def summary(report):
    output = {key:value for key,value in report.items() if key!='kernels'}
    if 'kernels' in report:
        output['kernels']={name:{key:value for key,value in evidence.items() if key!='gemm_instructions'}
                           for name,evidence in report['kernels'].items()}
    return json.dumps(output,indent=2)


def run_probe(args,report,report_dir):
    import numpy as np
    import jax
    import jax.numpy as jnp
    import jaxlib
    import haiku as hk
    from omiclass.features.bulkrnabert_worker import require_requested_backend
    from full_runs.tools.bulkrnabert_cuda_python import configure_cuda
    from full_runs.tools.bulkrnabert_attention import bounded_attention
    from full_runs.tools.bulkrnabert_validation import (load_checkpoint, first_sample, executable,
        memory_stats, prefix_reference, compare_arrays, compiler_evidence)
    devices=configure_cuda(jax)
    require_requested_backend(jax,'gpu')
    result=jax.jit(lambda x:x@x)(jnp.eye(4,dtype=jnp.float32))
    np.testing.assert_array_equal(np.asarray(result),np.eye(4,dtype=np.float32))
    report.update(python=sys.executable,platform=jax.config.jax_platforms,jax=jax.__version__,
        jaxlib=importlib.metadata.version('jaxlib'),haiku=hk.__version__,jax_module=jax.__file__,
        jaxlib_module=jaxlib.__file__,devices=[str(d) for d in devices],
        incoming_jax_default_matmul_precision=jax.config.jax_default_matmul_precision,tiny_gpu_jit='passed',
        precision_config_mapping=dict(default=None,highest='float32 (Precision.HIGHEST in JAX 0.4.19)'))
    params,_,tokenizer,config=load_checkpoint(args.root_dir,args.checkpoint_directory)
    assert (config.n_genes,config.embed_dim,config.num_layers)==(19062,256,4)
    reference=None
    if args.reference:
        with np.load(args.reference,allow_pickle=False) as bundle:
            tokens,reference=bundle['tokens'].copy(),bundle['pooled'].copy()
            token_sha=hashlib.sha256(tokens.tobytes()).hexdigest()
            if token_sha!=str(bundle['token_sha256'].item()):
                raise ValueError('Reference token checksum mismatch')
    else:
        tokens,token_sha=first_sample(tokenizer,config,args.input)
    if tokens.shape!=(1,config.n_genes) or tokens.dtype.kind not in 'iu':
        raise ValueError('Probe must use exactly one complete integer-token sample')
    chunk=int(os.environ.get('OMICLASS_BULKRNABERT_QUERY_CHUNK_SIZE','128'))
    if chunk<1:
        raise ValueError('Query chunk must be positive')
    report.update(token_sha256=token_sha,query_chunk_size=chunk)
    token_file=report_dir/'tokens.npz'
    np.savez(token_file,tokens=tokens)
    print('[probe] Building independent, explicit CPU prefix references (not a fallback)',flush=True)
    cpu_dir=report_dir/'cpu'
    command=[sys.executable,'-B',str(Path(__file__).with_name('bulkrnabert_validation.py')),
        '--root-dir',str(args.root_dir.resolve()),'--checkpoint-directory',str(args.checkpoint_directory.resolve()),
        '--tokens',str(token_file),'--output-dir',str(cpu_dir),'--chunk',str(chunk)]
    env=dict(os.environ,JAX_PLATFORMS='cpu',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    with (report_dir/'cpu-reference.log').open('x') as log:
        subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
    report['cpu_reference']=json.loads((cpu_dir/'reference.json').read_text())
    subparams,subconfig,subtokens=prefix_reference(params,config,tokens)
    if report['cpu_reference']['token_sha256']!=hashlib.sha256(subtokens.tobytes()).hexdigest():
        raise ValueError('CPU/GPU diagnostic token identity differs')
    outputs={}
    report['kernels']={}
    for precision in ('default','highest'):
        for mode in ('dense','blocked'):
            name=precision+'_'+mode
            outputs['cpu_'+name]=np.load(cpu_dir/(name+'.npy'),allow_pickle=False)
            print('[probe] GPU 257-gene contextual diagnostic: '+name,flush=True)
            with bounded_attention(args.root_dir,chunk) if mode=='blocked' else nullcontext():
                compiled=executable(subparams,subconfig,subtokens,contextual=True,precision=precision,
                    evidence_path=report_dir/('gpu_'+name))
                values=np.asarray(compiled(jnp.asarray(subtokens)))
            outputs['gpu_'+name]=values
            np.save(report_dir/('gpu_'+name+'.npy'),values,allow_pickle=False)
            report['kernels'][name]=compiler_evidence(report_dir/('gpu_'+name))
            del compiled
    pairs={
        'gpu_default_dense_vs_blocked':('gpu_default_blocked','gpu_default_dense'),
        'gpu_highest_dense_vs_blocked':('gpu_highest_blocked','gpu_highest_dense'),
        'cpu_default_dense_vs_blocked':('cpu_default_blocked','cpu_default_dense'),
        'cpu_highest_dense_vs_blocked':('cpu_highest_blocked','cpu_highest_dense'),
        'default_dense_gpu_vs_cpu':('gpu_default_dense','cpu_default_dense'),
        'default_blocked_gpu_vs_cpu':('gpu_default_blocked','cpu_default_blocked'),
        'highest_dense_gpu_vs_cpu':('gpu_highest_dense','cpu_highest_dense'),
        'highest_blocked_gpu_vs_cpu':('gpu_highest_blocked','cpu_highest_blocked'),
        'highest_blocked_gpu_vs_original_dense_cpu':('gpu_highest_blocked','cpu_default_dense'),
        'gpu_dense_default_vs_highest':('gpu_default_dense','gpu_highest_dense'),
        'gpu_blocked_default_vs_highest':('gpu_default_blocked','gpu_highest_blocked'),
        'cpu_dense_default_vs_highest':('cpu_default_dense','cpu_highest_dense')}
    report['comparisons']={name:compare_arrays(outputs[actual],outputs[expected]) for name,(actual,expected) in pairs.items()}
    for name,comparison in report['comparisons'].items():
        print('[probe] '+name+': '+json.dumps(comparison),flush=True)
    # Baseline DEFAULT discrepancies are evidence, not silently reclassified as
    # acceptable. Only independently checked HIGHEST can advance to full length.
    required=('gpu_highest_dense_vs_blocked','cpu_default_dense_vs_blocked',
        'cpu_highest_dense_vs_blocked','highest_dense_gpu_vs_cpu','highest_blocked_gpu_vs_cpu',
        'highest_blocked_gpu_vs_original_dense_cpu','cpu_dense_default_vs_highest')
    failures=[name for name in required if not report['comparisons'][name]['passed']]
    precision_verified=all(e['lowered_dot_count']>0 and e['lowered_highest_dot_count']==e['lowered_dot_count']
        for name,e in report['kernels'].items() if name.startswith('highest'))
    report['highest_precision_present_on_all_dots']=precision_verified
    report['numerical_gate_passed']=not failures and precision_verified
    if not report['numerical_gate_passed']:
        raise RuntimeError('Numerical gate failed; full-length inference NOT started: '+str(failures))
    report['validated_matmul_precision']='highest'
    if args.diagnostic_only:
        report['status']='diagnostics_passed'
        return
    print('[probe] Numerical gate passed; ONE full 19,062-gene sample under HIGHEST, no training',flush=True)
    start=time.monotonic()
    with bounded_attention(args.root_dir,chunk) as execution:
        execution=dict(execution,matmul_precision='highest',precision='FP32 inputs and highest multiplication precision')
        full=executable(params,config,tokens,contextual=True,precision='highest',evidence_path=report_dir/'gpu_full_highest')
        compiled_memory=memory_stats(full)
        device_contextual=full(jnp.asarray(tokens))
        pooled=np.asarray(device_contextual.mean(axis=1))
        contextual=np.asarray(device_contextual)
    if contextual.shape!=(1,19062,256) or not np.isfinite(contextual).all():
        raise ValueError('Invalid full-length contextual embedding')
    report.update(full_sample_seconds=time.monotonic()-start,full_sample_count=1,
        official_checkpoint_shape=list(contextual.shape),execution=execution,compiled_memory=compiled_memory,
        device_memory_stats=devices[0].memory_stats(),gpu_memory_after=gpu_memory())
    if reference is not None:
        report['full_pooled_gpu_vs_original_dense_cpu']=compare_arrays(pooled,reference,atol=1e-5,rtol=1e-5)
        report['reference_compared']=True
        if not report['full_pooled_gpu_vs_original_dense_cpu']['passed']:
            raise RuntimeError('Full-length pooled CPU/GPU numerical comparison failed')
    report['status']='passed' if reference is not None else 'passed_without_full_cpu_reference'


def main():
    from omiclass.utils.native import model_root
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root-dir',type=Path,default=model_root('BulkRNABert'))
    parser.add_argument('--checkpoint-directory',type=Path)
    parser.add_argument('--input',type=Path,help='Existing aligned worker-input.npz; first sample only')
    parser.add_argument('--reference',type=Path,help='Original dense CPU reference with tokens, pooled and checksum')
    parser.add_argument('--report-dir',type=Path,help='New directory for diagnostics; must not exist (default: unique /tmp directory)')
    parser.add_argument('--diagnostic-only',action='store_true',help='Stop after the short comparisons; skip full-length sample')
    args=parser.parse_args()
    if args.checkpoint_directory is None:
        args.checkpoint_directory=args.root_dir/'checkpoints'
    from omiclass.features.bulkrnabert_runtime import prepare_cuda_libraries
    prepare_cuda_libraries('gpu')
    if args.input and args.reference:
        parser.error('Choose --input or --reference, not both')
    if args.report_dir:
        report_dir=args.report_dir.resolve()
        report_dir.mkdir(exist_ok=False,parents=True)
    else:
        report_dir=Path(tempfile.mkdtemp(prefix='brna-precision-probe-'))
    report=dict(status='running',report_dir=str(report_dir),gpu_memory_before=gpu_memory(),
        seed=11,contextual_tolerance=dict(atol=1e-4,rtol=1e-4),pooled_tolerance=dict(atol=1e-5,rtol=1e-5),
        full_sample_count=0,reference_compared=False,full_embedding_extraction_started=False,classifier_training_started=False,
        environment={key:os.environ.get(key,'<unset>') for key in ('JAX_DEFAULT_MATMUL_PRECISION',
            'NVIDIA_TF32_OVERRIDE','XLA_FLAGS','XLA_PYTHON_CLIENT_PREALLOCATE','XLA_PYTHON_CLIENT_MEM_FRACTION',
            'XLA_PYTHON_CLIENT_ALLOCATOR')})
    print('[probe] Evidence directory: '+str(report_dir),flush=True)
    print('[probe] GPU memory before initialization:\n'+report['gpu_memory_before'],flush=True)
    try:
        run_probe(args,report,report_dir)
    except Exception as error:
        report.update(status='failed',error_type=type(error).__name__,error=str(error))
        raise
    finally:
        (report_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        print(summary(report),flush=True)


if __name__=='__main__':
    main()

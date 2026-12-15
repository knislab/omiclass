"""Checkpoint-based numerical validation helpers; never fit a classifier."""
from pathlib import Path
from contextlib import nullcontext
import hashlib
import json
import sys


def load_checkpoint(root_dir, checkpoint_directory):
    sys.path.insert(0,str(Path(root_dir).resolve()))
    from omiclass.features.bulkrnabert_runtime import pydantic_compatibility
    with pydantic_compatibility(root_dir):
        from multiomics_open_research.bulk_rna_bert.pretrained import get_bulkrnabert_pretrained_model
        return get_bulkrnabert_pretrained_model('bulk_rna_bert_gtex_encode',embeddings_layers_to_save=(4,),
            checkpoint_directory=str(Path(checkpoint_directory).resolve()))


def first_sample(tokenizer, config, input_path=None):
    import numpy as np
    from multiomics_open_research.common.preprocess import preprocess_omic
    # Load the existing worker functions without importing the main environment.
    from omiclass.features.bulkrnabert_worker import tokenize_values
    if input_path is not None:
        with np.load(input_path,allow_pickle=False) as bundle:
            values=bundle['tpm'][:1].copy()
        scale='log10_tpm'
    else:
        values=np.random.RandomState(11).uniform(0,100,(1,config.n_genes)).astype(np.float32)
        scale='tpm'
    tokens=tokenize_values(values,input_scale=scale,config=config,tokenizer=tokenizer,preprocess=preprocess_omic)
    return tokens,hashlib.sha256(tokens.tobytes()).hexdigest()


def executable(params, config, tokens, contextual=False, precision=None, evidence_path=None):
    import haiku as hk
    import jax
    import jax.numpy as jnp
    from multiomics_open_research.bulk_rna_bert.model import build_bulk_rna_bert_forward_fn
    # Cover EVERY dot, including Haiku Linear projections and feed-forward
    # layers. Pinning only the two attention einsums would leave TF32 elsewhere.
    # The installed JAX 0.4.19 config accepts float32, not the modern config
    # alias highest. Its canonicalizer maps float32 to Precision.HIGHEST.
    # None requests the original unconfigured DEFAULT, not a dtype conversion.
    if precision not in (None,'default','highest'):
        raise ValueError('precision must be default or highest')
    policy={'default':None,'highest':'float32'}
    with jax.default_matmul_precision(policy[precision]) if precision is not None else nullcontext():
        forward=hk.transform(build_bulk_rna_bert_forward_fn(config,model_name='bulk_bert'))
        key=jax.random.PRNGKey(11)
        def pooled(x):
            values = forward.apply(params,key,x)['embeddings_4']
            return values if contextual else values.mean(axis=1)
        lowered = jax.jit(pooled).lower(jnp.asarray(tokens))
        if evidence_path is not None:
            Path(str(evidence_path)+'.lowered.hlo').write_text(lowered.compiler_ir(dialect='hlo').as_hlo_text())
        compiled = lowered.compile()
        if evidence_path is not None:
            Path(str(evidence_path)+'.optimized.hlo').write_text(compiled.as_text())
        return compiled


def compare_arrays(actual, expected, *, atol=1e-4, rtol=1e-4):
    """Report every comparison, including failures; do not hide default errors."""
    import numpy as np
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape:
        raise ValueError('Comparison shape mismatch')
    finite = bool(np.isfinite(actual).all() and np.isfinite(expected).all())
    delta = np.abs(actual.astype(np.float64)-expected.astype(np.float64))
    close = np.isclose(actual,expected,atol=atol,rtol=rtol) if finite else np.zeros(actual.shape,dtype=bool)
    return dict(passed=bool(close.all()), shape=list(actual.shape),atol=atol,rtol=rtol,
        mismatched=int((~close).sum()),elements=int(actual.size),finite=finite,
        max_absolute_difference=float(delta.max()) if finite else None,
        rms_difference=float(np.sqrt(np.mean(delta*delta))) if finite else None,
        max_relative_difference=float((delta/np.maximum(np.abs(expected.astype(np.float64)),np.finfo(np.float32).tiny)).max()) if finite else None)


def compiler_evidence(path):
    """Compiler GEMM configuration, not a claim of runtime profiler evidence."""
    import re
    source=Path(str(path)+'.lowered.hlo').read_text()
    optimized=Path(str(path)+'.optimized.hlo').read_text()
    dots=[line.strip() for line in source.splitlines() if ' dot(' in line]
    return dict(lowered_dot_count=len(dots),
        lowered_highest_dot_count=sum('operand_precision={highest,highest}' in line for line in dots),
        custom_call_targets=sorted(set(re.findall(r'custom_call_target="([^"]+)"',optimized))),
        backend_precision_configs=sorted(set(re.findall(r'"operand_precision"\s*:\s*\[[^\]]*\]',optimized))),
        backend_algorithms=sorted(set(re.findall(r'"(?:selected_algorithm|algorithm)"\s*:\s*"?[-\d]+"?',optimized))),
        gemm_instructions=[line.strip() for line in optimized.splitlines()
            if 'custom-call(' in line and any(s in line.lower() for s in ('gemm','blas','triton'))],
        lowered_hlo=str(path)+'.lowered.hlo', optimized_hlo=str(path)+'.optimized.hlo')


def memory_stats(executable):
    result=executable.memory_analysis()
    if result is None:return None
    stats = {name:int(getattr(result,name)) for name in ('argument_size_in_bytes','output_size_in_bytes','temp_size_in_bytes','alias_size_in_bytes')}
    # JAX 0.4.19's CPU backend reports zeros for every field. This is missing
    # accounting, not evidence that a dense execution uses zero memory.
    return stats if any(stats.values()) else None


def prefix_reference(params, config, tokens, count=257):
    """Diagnostic only: same pretrained prefix/weights for dense vs blocked math."""
    import numpy as np
    small=config.copy(update={'n_genes':min(count,config.n_genes)})
    subset={module:dict(values) for module,values in params.items()}
    changed=0
    for module,values in subset.items():
        if module.split('/')[-1]=='gene_embedding':
            for name,array in values.items():
                if array.shape[0]==config.n_genes:
                    values[name]=array[:small.n_genes];changed+=1
    if changed!=1:raise ValueError('Unexpected official gene-embedding parameter schema')
    return subset,small,np.asarray(tokens[:,:small.n_genes])


def cpu_reference_main():
    """Explicit diagnostic CPU subprocess, never a fallback for GPU inference."""
    import argparse
    import os
    import time
    parser=argparse.ArgumentParser(description=cpu_reference_main.__doc__)
    parser.add_argument('--root-dir',type=Path,required=True)
    parser.add_argument('--checkpoint-directory',type=Path,required=True)
    parser.add_argument('--tokens',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--chunk',type=int,required=True)
    args=parser.parse_args()
    os.environ['JAX_PLATFORMS']='cpu'
    os.environ['OPENBLAS_NUM_THREADS']='1'
    os.environ['OMP_NUM_THREADS']='1'
    if hasattr(os,'sched_getaffinity'):
        os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:8]))
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
    import numpy as np
    import jax
    import jax.numpy as jnp
    from full_runs.tools.bulkrnabert_attention import bounded_attention
    if any(device.platform!='cpu' for device in jax.devices()):
        raise RuntimeError('CPU reference requires explicit CPU backend')
    params,_,_,config=load_checkpoint(args.root_dir,args.checkpoint_directory)
    with np.load(args.tokens,allow_pickle=False) as bundle:
        tokens=bundle['tokens'].copy()
    params,config,tokens=prefix_reference(params,config,tokens)
    args.output_dir.mkdir(exist_ok=False)
    timings={}
    for precision in ('default','highest'):
        for mode in ('dense','blocked'):
            name=precision+'_'+mode
            start=time.monotonic()
            with bounded_attention(args.root_dir,args.chunk) if mode=='blocked' else nullcontext():
                compiled=executable(params,config,tokens,contextual=True,precision=precision,
                    evidence_path=args.output_dir/name)
                array=np.asarray(compiled(jnp.asarray(tokens)))
            np.save(args.output_dir/(name+'.npy'),array,allow_pickle=False)
            timings[name]=time.monotonic()-start
    (args.output_dir/'reference.json').write_text(json.dumps(dict(device='explicit CPU diagnostic, not fallback',
        jax=jax.__version__,token_sha256=hashlib.sha256(tokens.tobytes()).hexdigest(),seconds=timings),indent=2)+'\n')


if __name__=='__main__':
    cpu_reference_main()

"""Gate tests: a precision diagnostic must not silently approve a bad GPU path."""
from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from full_runs.tools import bulkrnabert_validation as validation
from full_runs.tools import bulkrnabert_cuda_python as bootstrap
from omiclass.features import bulkrnabert_worker as worker


def load_probe():
    spec=importlib.util.spec_from_file_location('precision_probe_test',ROOT/'full_runs/tools/probe_bulkrnabert_cuda.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('failure',[None,'highest_blocked','highest_dense','missing_highest_hlo'])
def test_probe_separates_default_error_and_requires_all_highest_checks(monkeypatch,tmp_path,failure):
    probe=load_probe()
    from full_runs.tools import bulkrnabert_attention as attention
    events=[]
    device=SimpleNamespace(platform='gpu')
    jax=SimpleNamespace(numpy=np,jit=lambda f:f,config=SimpleNamespace(jax_platforms='cuda',jax_default_matmul_precision=None),
        __version__='fake-test',__file__='fake-jax')
    monkeypatch.setitem(sys.modules,'jax',jax)
    monkeypatch.setitem(sys.modules,'jax.numpy',np)
    monkeypatch.setitem(sys.modules,'jaxlib',SimpleNamespace(__file__='fake-jaxlib'))
    monkeypatch.setitem(sys.modules,'haiku',SimpleNamespace(__version__='fake-test'))
    monkeypatch.setattr(bootstrap,'configure_cuda',lambda jax: [device])
    monkeypatch.setattr(worker,'require_requested_backend',lambda jax,platform:events.append(('backend',platform)))
    monkeypatch.setattr(probe.importlib.metadata,'version',lambda name:'fake-test')
    tokens=np.zeros((1,19062),dtype=np.int32)
    sha=hashlib.sha256(tokens.tobytes()).hexdigest()
    reference=tmp_path/'reference.npz'
    np.savez(reference,tokens=tokens,token_sha256=sha,pooled=np.ones((1,256)))
    monkeypatch.setattr(validation,'load_checkpoint',lambda *args: ({},None,None,SimpleNamespace(n_genes=19062,embed_dim=256,num_layers=4)))
    monkeypatch.setattr(validation,'prefix_reference',lambda params,cfg,tokens: (params,cfg,tokens[:,:257]))
    real_run=probe.subprocess.run
    def child(command,**kwargs):
        if not isinstance(command,list) or '--output-dir' not in command:
            return real_run(command,**kwargs)
        out=Path(command[command.index('--output-dir')+1]);out.mkdir()
        for name in ('default_dense','default_blocked','highest_dense','highest_blocked'):
            np.save(out/(name+'.npy'),np.ones((1,257,256)))
        (out/'reference.json').write_text(json.dumps(dict(token_sha256=hashlib.sha256(tokens[:,:257].tobytes()).hexdigest())))
    monkeypatch.setattr(probe.subprocess,'run',child)
    state={'blocked':False}
    @contextmanager
    def bounded(*args):
        state['blocked']=True
        try: yield {}
        finally: state['blocked']=False
    monkeypatch.setattr(attention,'bounded_attention',bounded)
    def executable(params,cfg,tokens,**kwargs):
        name=kwargs['precision']+('_blocked' if state['blocked'] else '_dense')
        events.append(('compile',name,tokens.shape[-1]))
        values=np.ones((1,257,256))
        if kwargs['precision']=='default':
            values+=0.01 if state['blocked'] else 0.02
        if failure==name: values+=0.0094
        return lambda tokens:values
    monkeypatch.setattr(validation,'executable',executable)
    def evidence(path):
        highest='highest' in str(path)
        return dict(lowered_dot_count=4,lowered_highest_dot_count=4 if highest and failure!='missing_highest_hlo' else 0)
    monkeypatch.setattr(validation,'compiler_evidence',evidence)
    args=SimpleNamespace(root_dir=tmp_path,checkpoint_directory=tmp_path,reference=reference,input=None,diagnostic_only=failure is None)
    report={}
    if failure:
        with pytest.raises(RuntimeError,match='Numerical gate failed'):
            probe.run_probe(args,report,tmp_path)
        assert not report['numerical_gate_passed']
    else:
        probe.run_probe(args,report,tmp_path)
        assert report['status']=='diagnostics_passed'
        assert report['validated_matmul_precision']=='highest'
    assert report['comparisons']['gpu_default_dense_vs_blocked']['passed'] is False
    assert all(event[2]==257 for event in events if event[0]=='compile')
    assert events[0]==('backend','gpu')
    assert report['comparisons']['gpu_highest_dense_vs_blocked']['atol']==1e-4
    assert report['comparisons']['gpu_highest_dense_vs_blocked']['rtol']==1e-4


def test_comparisons_reject_nonfinite_and_preserve_strict_tolerance():
    assert not validation.compare_arrays(np.array([np.nan]),np.array([np.nan]))['passed']
    report=validation.compare_arrays(np.array([1.00939798]),np.array([1.0]))
    assert not report['passed'] and report['mismatched']==1
    assert report['atol']==report['rtol']==1e-4

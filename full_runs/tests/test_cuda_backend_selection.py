"""GPU selector regressions; no experiment worker is launched."""
import importlib.util
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

HOME = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HOME))
from tools import bulkrnabert_cuda_python as bootstrap


def test_default_and_previous_raw_runtime_automatically_select_bootstrap():
    for previous in (None, str(bootstrap.PYTHON), str(bootstrap.PYTHON.with_name('python3.10'))):
        env = {} if previous is None else {'OMICLASS_BULKRNABERT_PYTHON':previous}
        chosen=bootstrap.configure_runtime(env)
        assert chosen==str(Path(bootstrap.__file__).resolve())
        assert os.access(chosen,os.X_OK)
    env={'OMICLASS_BULKRNABERT_PYTHON':'/custom/cuda/python'}
    assert bootstrap.configure_runtime(env)=='/custom/cuda/python'


@pytest.mark.parametrize('seed',[11,12,13,14,15])
def test_cll_gpu_entrypoint_selects_cuda_for_future_seeds_without_overrides(monkeypatch,seed):
    monkeypatch.delenv('OMICLASS_BULKRNABERT_PYTHON',raising=False)
    observed=[]
    def main(task,lane):
        observed.append((task,lane,os.environ['OMICLASS_BULKRNABERT_PYTHON'],list(sys.argv)))
        return 0
    monkeypatch.setitem(sys.modules,'model_runner',SimpleNamespace(main=main))
    args=['run_gpu.py','--seed',str(seed)]
    monkeypatch.setattr(sys,'argv',args)
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(HOME/'cll/internal/run_gpu.py'),run_name='__main__')
    assert result.value.code==0
    assert observed==[('cll/internal','gpu',str(Path(bootstrap.__file__).resolve()),
                      [str(HOME/'cll/internal/run_gpu.py'),*args[1:]])]


def test_bootstrap_forwards_original_worker_arguments_and_sets_cuda_first(monkeypatch):
    events=[]
    fake=SimpleNamespace(config=SimpleNamespace(update=lambda key,value:events.append((key,value))),
        devices=lambda backend: events.append(('devices',backend)) or [SimpleNamespace(platform='gpu')])
    monkeypatch.setitem(sys.modules,'jax',fake)
    monkeypatch.setattr(bootstrap,'worker_attention',lambda args: nullcontext())
    args=[str(bootstrap.WORKER),'--root-dir','/fixture/BulkRNABert',
          '--device','gpu','--seed','11','--input-scale','log10_tpm']
    monkeypatch.setattr(bootstrap.runpy,'run_path',lambda path,run_name:events.append(('run',path,run_name,list(sys.argv))))
    monkeypatch.setattr(sys,'argv',['bootstrap'])
    monkeypatch.setenv('JAX_PLATFORMS','gpu')
    bootstrap.main(['-B',*args])
    assert os.environ['JAX_PLATFORMS']=='cuda'
    assert events[:2]==[('jax_platforms','cuda'),('devices','cuda')]
    assert events[2]==('run',str(bootstrap.WORKER),'__main__',args)


def test_bootstrap_rejects_unintended_script_and_cpu_requests():
    with pytest.raises(ValueError,match='existing BulkRNABERT'):
        bootstrap.main(['not-the-worker.py'])
    with pytest.raises(ValueError,match='requires --device gpu'):
        bootstrap.main([str(bootstrap.WORKER),'--device','cpu'])


def test_probe_sets_concrete_cuda_platform_before_import(monkeypatch):
    monkeypatch.setenv('JAX_PLATFORMS','gpu')
    path=HOME/'tools/probe_bulkrnabert_cuda.py'
    spec=importlib.util.spec_from_file_location('cuda_probe_test',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    assert os.environ['JAX_PLATFORMS']=='cuda'


def test_installed_jax_alias_reproduction_and_fix():
    python=bootstrap.PYTHON
    if not python.exists(): pytest.skip('Isolated BulkRNABERT runtime not installed')
    result=subprocess.run([str(python),'-B',str(HOME/'tests/cuda_backend_contract.py')],
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'),
        capture_output=True,text=True,check=True)
    report=json.loads(result.stdout)
    assert report['original_backends']==['cuda','rocm']
    assert report['fixed_backends']==['cuda']
    assert report['worker_environment_override_handled'] and report['no_cpu_fallback']

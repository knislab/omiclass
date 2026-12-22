"""Interpreter routing and selective GPU validation, without running a GPU job."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

from omiclass.config.schema import Config
from omiclass.config.loaders import freeze_config
from omiclass.foundation.runner import _resolve_paths
from omiclass.foundation.extraction import _extract_bert_worker


def validation_tool():
    path = Path(__file__).resolve().parents[1]/'tools/validate_native.py'
    spec = importlib.util.spec_from_file_location('gpu_validation_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_phase2_gpu_tool_isolated_help_and_actual_production_context(tmp_path):
    root=Path(__file__).resolve().parents[1];path=root/'tools/validate_phase2_gpu.py'
    result=subprocess.run([sys.executable,'-I','-B',str(path),'--help'],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    spec=importlib.util.spec_from_file_location('phase2_gpu_validation_test',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    command=module.gpu_command(root,tmp_path,tmp_path/'models','bulkrnabert')
    assert command[:4]==[sys.executable,'-I','-B','-c']
    compile(command[4],'<production-gpu-validation>','exec')
    assert "with encoder_mode(cfg,'bulkrnabert')" in command[4]


def test_configured_console_bootstrap_preserves_its_venv_python(tmp_path,monkeypatch):
    from omiclass.features.bulkrnabert_runtime import worker_command
    binary=tmp_path/'bin';binary.mkdir()
    python=binary/'python';python.symlink_to(sys.executable)
    wrapper=binary/'omiclass-bulkrnabert-python';wrapper.write_text('#!/usr/bin/env python3\n')
    monkeypatch.delenv('OMICLASS_BULKRNABERT_BASE_PYTHON',raising=False)
    monkeypatch.delenv('OMICLASS_BULKRNABERT_PYTHON',raising=False)
    command=worker_command(tmp_path/'worker.py',['--device','gpu'],configured=wrapper)
    assert command[:4]==[str(python),'-B',str(wrapper),'-B']


def test_api_preserves_virtualenv_through_normalization_freeze_and_worker(tmp_path, monkeypatch):
    environment = tmp_path/'venv'
    (environment/'bin').mkdir(parents=True)
    python = environment/'bin/python'
    python.symlink_to(sys.executable)
    (environment/'pyvenv.cfg').write_text('home = '+str(Path(sys.executable).parent)+'\n')
    assets = tmp_path/'assets'; assets.mkdir()
    alias = tmp_path/'asset-link'; alias.symlink_to(assets, target_is_directory=True)
    cfg = Config(project=dict(meta_path=tmp_path/'metadata.csv',cluster_column='label'),
                 foundation=dict(enabled=True,model='bulkrnabert',input_scale='tpm'),
                 bulkrnabert=dict(root_dir=alias,python_executable=python,device='gpu'))
    normalized = _resolve_paths(cfg)
    freeze = freeze_config(normalized, tmp_path/'frozen')
    restored = _resolve_paths(Config(**yaml.safe_load(freeze.read_text())))
    assert restored.bulkrnabert.python_executable == python
    assert restored.bulkrnabert.root_dir == assets.resolve()
    assert cfg.bulkrnabert.root_dir == alias  # The caller's config was not changed.
    result = subprocess.run([str(restored.bulkrnabert.python_executable),'-I','-B','-c',
                             'import sys; print(sys.prefix)'],capture_output=True,text=True,check=True)
    assert Path(result.stdout.strip()) == environment
    observed = []
    def worker(command, **kwargs):
        observed.append(command)
        output = Path(command[command.index('--output')+1])
        np.savez(output, embeddings=np.ones((2,256)),sample_ids=np.asarray(['a','b']),
                 metadata=json.dumps(dict(devices=['cuda:0'])))
    monkeypatch.setattr('omiclass.foundation.extraction.subprocess.run',worker)
    exchange = tmp_path/'exchange'; exchange.mkdir()
    fitted = _extract_bert_worker(pd.DataFrame([[1.,2.]],index=['g'],columns=['a','b']),
                                 restored,exchange,False,durable_out=tmp_path)
    assert observed[0][0] == str(python)
    assert observed[0][observed[0].index('--device')+1] == 'gpu'
    assert fitted.features.shape == (2,256)


def test_production_bootstrap_is_bound_under_hostile_path(tmp_path,monkeypatch):
    from full_runs.tools.bulkrnabert_cuda_python import configure_runtime
    from omiclass_runtime.config import activate,load
    config=load(overrides={'commands':{'python':sys.executable},'bert_python':sys.executable},environ={})
    monkeypatch.setenv('PATH','/usr/bin:/bin')
    monkeypatch.delenv('OMICLASS_BULKRNABERT_PYTHON',raising=False)
    monkeypatch.delenv('OMICLASS_BULKRNABERT_BASE_PYTHON',raising=False)
    captured=[]
    def worker(command,**kwargs):
        captured.append((command,kwargs['env']))
        np.savez(Path(command[command.index('--output')+1]),embeddings=np.ones((2,256)),
                 sample_ids=np.asarray(['a','b']),metadata=json.dumps({'devices':['cuda:0']}))
    monkeypatch.setattr('omiclass.foundation.extraction.subprocess.run',worker)
    cfg=Config(project={'meta_path':tmp_path/'metadata.csv','cluster_column':'label'},
               foundation={'enabled':True,'model':'bulkrnabert','input_scale':'tpm'},
               bulkrnabert={'root_dir':tmp_path,'python_executable':sys.executable,'device':'gpu'})
    exchange=tmp_path/'exchange';exchange.mkdir()
    with activate(config):
        wrapper=configure_runtime()
        _extract_bert_worker(pd.DataFrame([[1.,2.]],index=['g'],columns=['a','b']),cfg,
                             exchange,False,durable_out=tmp_path)
    command,env=captured[0]
    assert command[:4]==[sys.executable,'-B',wrapper,'-B']
    assert env['OMICLASS_BULKRNABERT_BASE_PYTHON']==sys.executable
    assert env['PATH']=='/usr/bin:/bin'


def successful_native(folder):
    folder.mkdir()
    (folder/'result.json').write_text(json.dumps(dict(status='passed',model='bulkrnabert',
        reference=False,samples=12,api_save_reload_external_prediction='passed',
        metadata=dict(worker=dict(devices=['cuda:0'])))))
    np.savez(folder/'outputs.npz',embeddings=np.ones((12,256)))


def test_selective_rerun_never_executes_native_or_other_models(tmp_path, monkeypatch):
    tool = validation_tool()
    native = tmp_path/'successful-native'; successful_native(native)
    original = (native/'outputs.npz').read_bytes()
    output = tmp_path/'new-run'
    calls = []
    def execute(command, out, env, name):
        calls.append(list(map(str,command)))
        return dict(returncode=0,command=list(map(str,command)))
    monkeypatch.setattr(tool,'execute',execute)
    monkeypatch.setattr(sys,'argv',['validate','--gpu','--model','bulkrnabert','--python',sys.executable,
        '--reference-python',sys.executable,'--models',str(tmp_path/'assets'),
        '--reuse-native',str(native),'--reuse-bert-cache',str(tmp_path/'old-cache'),
        '--output',str(output)])
    tool.main()
    workers = [c for c in calls if '--worker' in c]
    assert len(workers) == 2
    reference = next(c for c in workers if c[c.index('--worker')+1]=='gpu')
    assert '--reference' in reference and '--reuse-bert-cache' in reference
    assert reference[reference.index('--model')+1] == 'bulkrnabert'
    summary = json.loads((output/'summary.json').read_text())
    assert summary['models'] == ['bulkrnabert']
    assert summary['checks']['bulkrnabert/native']['reused'] is True
    assert (output/'bulkrnabert/native').is_symlink()
    assert (native/'outputs.npz').read_bytes() == original


def test_native_reuse_rejects_failed_or_cpu_evidence(tmp_path):
    tool = validation_tool()
    native = tmp_path/'native'; successful_native(native)
    result = json.loads((native/'result.json').read_text())
    result['metadata']['worker']['devices'] = ['cpu:0']
    (native/'result.json').write_text(json.dumps(result))
    with pytest.raises(ValueError,match='CUDA'):
        tool.reuse_native_result(native,tmp_path/'reused','bulkrnabert')
    result['status'] = 'failed'
    (native/'result.json').write_text(json.dumps(result))
    with pytest.raises(ValueError,match='successful native'):
        tool.reuse_native_result(native,tmp_path/'reused','bulkrnabert')


def test_cache_reuse_preserves_source_and_requires_selected_cuda_interpreter(tmp_path):
    tool = validation_tool()
    source = tmp_path/'old-cache';source.mkdir()
    python = tmp_path/'venv/bin/python'
    path = source/'cache.npz'
    np.savez(path,embeddings=np.ones((12,256)),metadata=json.dumps(
        dict(worker=dict(python_executable=str(python),devices=['cuda:0']))))
    original = path.read_bytes()
    provenance = tool.reuse_bert_cache(source,tmp_path/'new-cache',python)
    assert path.read_bytes() == original == (tmp_path/'new-cache/cache.npz').read_bytes()
    assert provenance['files_sha256']['cache.npz']
    with pytest.raises(ValueError,match='selected BERT interpreter'):
        tool.reuse_bert_cache(source,tmp_path/'wrong-cache',tmp_path/'other/bin/python')

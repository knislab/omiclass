"""Execution readiness checks use file/import/device queries, never training."""
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('execution_preflight_tests', ROOT/'tools/article_execution_preflight.py')
preflight = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preflight)


def test_missing_input_is_reported(tmp_path):
    present = tmp_path/'expression.csv';present.write_text('gene,p1\na,1\n')
    preflight.require_files([present])
    with pytest.raises(ValueError, match='metadata.csv'):
        preflight.require_files([present,tmp_path/'metadata.csv'])


def test_scratch_check_uses_existing_parent_without_creating_job_directory(tmp_path, monkeypatch):
    from full_runs.tools import cpu_job_runtime
    checked=[]
    monkeypatch.setattr(cpu_job_runtime,'scratch_info',lambda path:checked.append(path))
    requested=tmp_path/'new-host'/'job'
    assert preflight.scratch_parent(requested)==tmp_path
    assert checked==[tmp_path] and not requested.parent.exists()


@pytest.mark.parametrize('state', ['missing','version','import'])
def test_python_environment_errors_are_explicit(tmp_path, monkeypatch, state):
    (tmp_path/'setup.cfg').write_text('[options]\ninstall_requires =\n    example-package>=2,<3\n')
    def version(name):
        if state=='missing':raise preflight.importlib.metadata.PackageNotFoundError(name)
        return '1.0' if state=='version' else '2.1'
    monkeypatch.setattr(preflight.importlib.metadata,'version',version)
    def module(name):raise ImportError('incompatible shared library')
    monkeypatch.setattr(preflight.importlib,'import_module',module)
    with pytest.raises(ValueError, match='environment is incompatible' if state!='import' else 'cannot import'):
        preflight.check_python_environment(tmp_path)


@pytest.mark.parametrize('available,count,passed', [(True,1,True),(False,0,False),(True,0,False)])
def test_gpu_requires_a_visible_usable_cuda_device(monkeypatch, available, count, passed):
    torch=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:available,device_count=lambda:count))
    monkeypatch.setattr(preflight.importlib,'import_module',lambda name:torch)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','')
    if passed:
        assert preflight.check_torch_gpu()==dict(backend='pytorch',devices=1)
    else:
        with pytest.raises(ValueError,match='No usable CUDA GPU'):
            preflight.check_torch_gpu()


@pytest.mark.parametrize('report,code', [({'backend':'jax','devices':1},0),
    ({'backend':'jax','devices':0},0),({'backend':'cpu','devices':1},0),({},1)])
def test_bert_probe_uses_selected_cuda_runtime_without_extracting(tmp_path, monkeypatch, report, code):
    from full_runs.tools import bulkrnabert_cuda_python as bootstrap
    python=tmp_path/'python';python.write_text('fixture, never executed');python.chmod(0o755)
    monkeypatch.setattr(bootstrap,'PYTHON',python)
    monkeypatch.delenv('OMICLASS_BULKRNABERT_PYTHON',raising=False)
    observed=[]
    def run(command,**kwargs):
        observed.append((command,kwargs))
        return SimpleNamespace(returncode=code,stdout=json.dumps(report),stderr='CUDA driver unavailable')
    monkeypatch.setattr(preflight.subprocess,'run',run)
    if report=={'backend':'jax','devices':1} and code==0:
        assert preflight.check_bert_runtime()==report
    else:
        with pytest.raises(ValueError):preflight.check_bert_runtime()
    command,kwargs=observed[0]
    assert command[:3]==[str(python),'-B','-c']
    assert 'jax.devices("cuda")' in command[3]
    assert 'jit' not in command[3] and 'load_checkpoint' not in command[3]
    assert kwargs['env']['XLA_PYTHON_CLIENT_PREALLOCATE']=='false'
    assert kwargs['env']['JAX_PLATFORMS']=='cuda'


def test_input_requirements_follow_eligible_jobs_and_prediction_protocol():
    source=dict(definition=dict(expression='/source.csv',metadata='/meta.csv',split={},
        bert_tpm='/bert.csv',de_training_counts='/counts.csv',foundation_counts='/counts.csv'))
    plain=dict(kind='core',condition='none',kwargs=dict(run_de=False))
    assert preflight.input_paths(source,[plain])=={'/source.csv','/meta.csv','/bert.csv'}
    de=dict(plain,kwargs=dict(run_de=True))
    assert '/counts.csv' in preflight.input_paths(source,[de])
    prediction=dict(mode='prediction_only')
    job=dict(target=dict(expression='/target.csv',metadata='/target_meta.csv'),source_receipt='/receipt.json',
             source_job=plain,source_definition=dict(expression='/source.csv',metadata='/meta.csv'))
    assert preflight.input_paths(prediction,[job])=={'/target.csv','/target_meta.csv','/receipt.json'}
    job['source_job']=dict(plain,condition='limma')
    assert preflight.input_paths(prediction,[job])=={'/target.csv','/target_meta.csv','/receipt.json','/source.csv','/meta.csv'}


@pytest.mark.parametrize('loaded', [True,False])
def test_r_check_only_queries_required_namespaces(monkeypatch, loaded):
    expressions=[]
    def r(expression):expressions.append(expression);return [loaded]
    monkeypatch.setattr(preflight.importlib,'import_module',lambda name:SimpleNamespace(r=r))
    jobs=[dict(condition='none',kwargs=dict(run_de=True))]
    if loaded:preflight.check_r_environment(jobs)
    else:
        with pytest.raises(ValueError,match='R/rpy2 environment is unavailable'):
            preflight.check_r_environment(jobs)
    assert len(expressions)==1 and 'requireNamespace' in expressions[0]
    assert 'edgeR' in expressions[0] and 'limma' in expressions[0]
    assert 'voom(' not in expressions[0] and 'lmFit(' not in expressions[0]


def test_temporary_import_cache_environment_is_restored_and_cleaned(tmp_path, monkeypatch):
    monkeypatch.setenv('MPLCONFIGDIR','original-matplotlib-cache')
    with preflight.preflight_environment(tmp_path):
        cache=Path(os.environ['MPLCONFIGDIR'])
        assert cache.parent.is_dir() and cache.parent.is_relative_to(tmp_path)
    assert os.environ['MPLCONFIGDIR']=='original-matplotlib-cache'
    assert not cache.parent.exists()


def test_cellfm_parquet_preflight_reads_only_the_gene_index(tmp_path, monkeypatch):
    from omiclass.features import cellfm
    pq=pytest.importorskip('pyarrow.parquet')
    path=tmp_path/'counts.parquet'
    # Write a tiny input with an explicit pandas gene index, matching the
    # original IBD input format; preflight must not treat it as text CSV.
    import pandas as pd
    pd.DataFrame([[1,2]],index=['ENSG0001'],columns=['p1','p2']).to_parquet(path)
    schema=pq.read_schema(path)
    mapping=tmp_path/'mapping.csv';mapping.write_text('gene_id,gene_name\nENSG0001,A\n')
    encoder=SimpleNamespace(gene_mapping_path=mapping)
    monkeypatch.setattr(cellfm,'_validate_resources',lambda cfg:None)
    actual=pq.ParquetFile;calls=[]
    class IndexOnlyReader:
        def __init__(self,source):self.reader=actual(source)
        def iter_batches(self,*,batch_size,columns):
            calls.append((batch_size,columns))
            assert 'p1' not in columns and 'p2' not in columns
            return self.reader.iter_batches(batch_size=batch_size,columns=columns)
    monkeypatch.setattr(pq,'ParquetFile',IndexOnlyReader)
    monkeypatch.setattr(pq,'read_schema',lambda source:schema)
    preflight.check_model_resources(dict(model='cellfm_20view',expression=str(path)),SimpleNamespace(cellfm=encoder))
    assert len(calls)==1 and calls[0][0]==1

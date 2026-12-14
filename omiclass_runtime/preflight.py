"""Environment checks without fitting, loading weights or installing packages."""
import importlib
import importlib.metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def environment(config,backends=None,require_gpu=False):
    report=dict(python=sys.version,modules={},errors=[],gpu='not requested')
    with tempfile.TemporaryDirectory(prefix='omiclass-environment-') as temp:
        names=('MPLCONFIGDIR','XDG_CACHE_HOME','NUMBA_CACHE_DIR','PYTHONDONTWRITEBYTECODE')
        old={k:os.environ.get(k) for k in names}
        os.environ.update(MPLCONFIGDIR=temp,XDG_CACHE_HOME=temp,NUMBA_CACHE_DIR=temp,PYTHONDONTWRITEBYTECODE='1')
        try:
            modules=['numpy','pandas','scipy','sklearn','skopt','imblearn','pydantic','joblib',
                     'torch','pyarrow','api']
            for backend in backends or []:
                modules+= {'bulkformer':['torch_geometric','torch_sparse','performer_pytorch'],
                           'cellfm':['scanpy','anndata']}.get(backend,[])
            for name in modules:
                try:
                    module=importlib.import_module(name)
                    report['modules'][name]=getattr(module,'__version__','imported')
                except Exception as exc:report['errors'].append(name+': '+str(exc))
            executable=config.get('rscript') or 'Rscript'
            rscript=shutil.which(executable) or str(Path(sys.executable).parent/'Rscript')
            code='for(p in c("limma","edgeR","sva","jsonlite","BiocParallel")){loadNamespace(p);cat(p,as.character(packageVersion(p)),"\\n")}'
            env=dict(os.environ)
            env.pop('R_HOME',None)
            if config.get('r_library'):env['R_LIBS_USER']=config['r_library']
            try:
                result=subprocess.run([rscript,'--vanilla','-e',code],env=env,capture_output=True,text=True,timeout=60)
                if result.returncode:report['errors'].append('R packages: '+result.stderr[-2000:])
                else:report['r']=result.stdout.strip()
            except (OSError,subprocess.TimeoutExpired) as exc:report['errors'].append('Rscript: '+str(exc))
            try:
                import rpy2.robjects
                report['rpy2']='imported'
            except Exception as exc:report['errors'].append('rpy2: '+str(exc))
            if require_gpu:
                try:
                    import torch
                    report['gpu']=dict(torch_available=torch.cuda.is_available(),visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
                    if not torch.cuda.is_available() and (not backends or set(backends)-{'bulkrnabert'}):
                        report['errors'].append('Requested CUDA PyTorch runtime unavailable')
                except Exception as exc:report['errors'].append('CUDA: '+str(exc))
            if backends and 'cellfm' in backends:
                try:
                    from omiclass.config.schema import CellFMCfg
                    from omiclass.features.cellfm import _import_cellfm
                    _import_cellfm(CellFMCfg(root_dir=Path(config['roots']['models'])/'CellFM/CellFM-torch'))
                    report['cellfm_port']='imported, no checkpoint loaded'
                except Exception as exc:report['errors'].append('CellFM port: '+str(exc))
            if backends and 'bulkrnabert' in backends:
                python=config.get('bert_python') or os.environ.get('OMICLASS_BULKRNABERT_PYTHON')
                if python and Path(python).name in ('omiclass-bulkrnabert-python','bulkrnabert-python'):
                    from full_runs.tools.bulkrnabert_cuda_python import PYTHON
                    python=os.environ.get('OMICLASS_BULKRNABERT_BASE_PYTHON',str(PYTHON))
                if not python:report['errors'].append('Configure bert_python for the isolated JAX environment')
                else:
                    code='import json,jax,jaxlib,haiku,pydantic,joblib;print(json.dumps({"jax":jax.__version__,"jaxlib":jaxlib.__version__,"pydantic":pydantic.__version__,"joblib":joblib.__version__,"devices":[str(d) for d in jax.devices()]}))'
                    env=dict(os.environ,PYTHONNOUSERSITE='1',XLA_PYTHON_CLIENT_PREALLOCATE='false')
                    if require_gpu:env['JAX_PLATFORMS']='cuda'
                    try:
                        result=subprocess.run([python,'-B','-c',code],env=env,capture_output=True,text=True,timeout=60)
                        if result.returncode:report['errors'].append('JAX: '+result.stderr[-2000:])
                        else:report['jax_runtime']=result.stdout.strip()
                    except (OSError,subprocess.TimeoutExpired) as exc:report['errors'].append('JAX: '+str(exc))
        finally:
            for key,val in old.items():
                if val is None:os.environ.pop(key,None)
                else:os.environ[key]=val
    report['valid']=not report['errors']
    report['scope']='imports, versions and optional device discovery; no encoder weights loaded'
    return report

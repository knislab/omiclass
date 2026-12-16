"""Source-byte identities shared by the checkout and all four images."""
from pathlib import Path

from .io import sha256


def runtime_identity(config):
    """Dependency bytes/versions, not CPU/RAM/scheduler allocation settings."""
    import importlib.metadata
    import sys
    from .io import identity
    from omiclass.utils.native import settings
    packages={}
    for name in ('numpy','pandas','scipy','scikit-learn','scikit-optimize',
                 'imbalanced-learn','xgboost','lightgbm','torch','torch-geometric',
                 'torch-sparse','performer-pytorch','mindspore','scanpy','anndata',
                 'jax','jaxlib','dm-haiku','pydantic','joblib','pyarrow'):
        try:packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:packages[name]=None
    library=Path(config.get('r_library') or Path(sys.prefix)/'lib/R/library')
    r_packages={name:sha256(library/name/'DESCRIPTION') for name in
                ('limma','edgeR','sva','jsonlite','BiocParallel','preprocessCore')
                if (library/name/'DESCRIPTION').is_file()}
    bert=config.get('bert_python')
    bert=str(Path(bert).parent.resolve()/Path(bert).name) if bert else None
    return identity(dict(python=sys.version,packages=packages,r_packages=r_packages,
                         native_specification=settings().get('specification'),bert_python=bert))

SHARED=('__init__','common','catalogue','runner','worker','inputs','references','compatibility',
        'verification','execution_scheduler','third_cohort','resume_compat','native_comparison')
TOOLS=('cpu_job_runtime','dataset_labels','old_stacking_launch_guard','bulkrnabert_attention',
       'bulkrnabert_validation','bulkrnabert_cuda_python')


def source_inventory(root):
    root=Path(root)
    paths=[root/'api.py',root/'full_runs/model_runner.py',root/'full_runs/model_worker.py',
           root/'full_runs/third_cohort_runner.py']
    for directory in ('omiclass','omiclass_runtime'):
        paths+=sorted((root/directory).rglob('*.py'))+sorted((root/directory).rglob('*.R'))
    paths += [root/'full_runs/_shared'/(name+'.py') for name in SHARED]
    paths += [root/'full_runs/tools'/(name+'.py') for name in TOOLS]
    paths += [root/'full_runs/config'/name for name in ('registry.json','profiles.json','assets.json')]
    missing=[str(p.relative_to(root)) for p in paths if not p.is_file()]
    if missing:raise ValueError('Incomplete runtime source checkout: '+', '.join(missing))
    return {str(p.relative_to(root)):sha256(p) for p in paths}

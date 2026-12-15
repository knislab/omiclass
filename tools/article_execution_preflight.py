"""Single-task execution checks. Never fit, extract embeddings or load weights."""
import configparser
from contextlib import contextmanager
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile


def require_files(paths):
    missing = sorted({str(p) for p in paths if not Path(p).is_file() or not os.access(p, os.R_OK)})
    if missing:
        raise ValueError('Required input files are missing or unreadable: '+', '.join(missing))


def check_python_environment(root):
    if sys.version_info < (3, 9):
        raise ValueError('Omiclass requires Python 3.9 or newer; selected '+sys.executable)
    from packaging.requirements import Requirement
    config = configparser.ConfigParser()
    config.read(root/'setup.cfg')
    problems = []
    for line in config.get('options', 'install_requires').splitlines():
        if not line.strip():
            continue
        requirement = Requirement(line.strip())
        if requirement.marker and not requirement.marker.evaluate():
            continue
        try:
            version = importlib.metadata.version(requirement.name)
        except importlib.metadata.PackageNotFoundError:
            problems.append(str(requirement)+' is not installed')
            continue
        if version not in requirement.specifier:
            problems.append(str(requirement)+' is required; installed '+version)
    if problems:
        raise ValueError('Selected Python environment is incompatible: '+'; '.join(problems))
    for name in ('numpy', 'pandas', 'scipy', 'sklearn', 'imblearn', 'skopt',
                 'xgboost', 'lightgbm', 'pydantic', 'yaml', 'joblib', 'torch', 'api'):
        try:
            importlib.import_module(name)
        except Exception as error:
            raise ValueError('Required module '+name+' cannot import in '+sys.executable+': '+str(error)) from error


def scratch_parent(path):
    path = Path(path).resolve()
    while not path.exists():
        path = path.parent
    from full_runs.tools.cpu_job_runtime import scratch_info
    scratch_info(path)  # Existing local, writable directory and >=16 GiB free.
    return path


@contextmanager
def preflight_environment(local):
    with tempfile.TemporaryDirectory(prefix='omiclass-preflight-', dir=local) as temporary:
        values = {name: str(Path(temporary)/suffix) for name, suffix in
                  [('MPLCONFIGDIR','matplotlib'),('NUMBA_CACHE_DIR','numba'),('XDG_CACHE_HOME','cache')]}
        r_home = Path(sys.base_prefix)/'lib/R'
        if r_home.is_dir():
            values.update({key: os.environ.get(key, str(r_home/'library'))
                           for key in ('R_LIBS','R_LIBS_USER','R_LIBS_SITE')})
            values['R_HOME'] = os.environ.get('R_HOME', str(r_home))
            values['R_ENVIRON_USER'] = os.environ.get('R_ENVIRON_USER', '/dev/null')
            values['R_PROFILE_USER'] = os.environ.get('R_PROFILE_USER', '/dev/null')
        before = {key: os.environ.get(key) for key in values}
        os.environ.update(values)
        try:
            yield
        finally:
            for key, value in before.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def check_torch_gpu():
    torch = importlib.import_module('torch')
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise ValueError('No usable CUDA GPU in the selected PyTorch environment '
                         '(CUDA_VISIBLE_DEVICES='+repr(os.environ.get('CUDA_VISIBLE_DEVICES'))+'). '
                         'Check the GPU allocation, driver and CUDA-enabled PyTorch. No controller started.')
    return dict(backend='pytorch', devices=torch.cuda.device_count())


def check_bert_runtime():
    from full_runs.tools import bulkrnabert_cuda_python as bootstrap
    environment = dict(os.environ)
    configured = Path(bootstrap.configure_runtime(environment)).expanduser().absolute()
    # Both Omiclass wrappers accept worker scripts only, never ``python -c``.
    managed_wrapper = configured.name == 'omiclass-bulkrnabert-python'
    python = bootstrap.PYTHON if configured == Path(bootstrap.__file__).resolve() or managed_wrapper else configured
    if not python.is_file() or not os.access(python, os.X_OK):
        raise ValueError('BulkRNABERT CUDA Python is missing or not executable: '+str(python))
    environment.update(JAX_PLATFORMS='cuda', XLA_PYTHON_CLIENT_PREALLOCATE='false',
                       PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1')
    environment.pop('PYTHONPATH', None)
    code = ('import json,jax,haiku; jax.config.update("jax_platforms","cuda"); '
            'devices=jax.devices("cuda"); '
            'assert devices and all(d.platform=="gpu" for d in devices); '
            'print(json.dumps({"backend":"jax","devices":len(devices)}))')
    # Select the same pinned pip CUDA libraries as the real BERT worker before
    # starting JAX; glibc reads LD_LIBRARY_PATH only at process startup.
    code = ('import os,sys,sysconfig; from pathlib import Path; '
            'nvidia=Path(sysconfig.get_path("purelib"))/"nvidia"; '
            'directories=sorted(str(p) for p in nvidia.glob("*/lib") if p.is_dir()); '
            'env=dict(os.environ); '
            'env["LD_LIBRARY_PATH"]=os.pathsep.join(directories+([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else [])); '
            'compiler=nvidia/"cuda_nvcc/bin"; '
            'env["PATH"]=(str(compiler)+os.pathsep if compiler.is_dir() else "")+env.get("PATH",""); '
            'os.execve(sys.executable,[sys.executable,"-I","-B","-c",'+repr(code)+'],env)')
    result = subprocess.run([str(python), '-B', '-c', code], env=environment,
                            capture_output=True, text=True, timeout=60)
    if result.returncode:
        raise ValueError('BulkRNABERT CUDA runtime is unavailable: '+result.stderr[-2000:])
    try:
        report = json.loads(result.stdout.strip().splitlines()[-1])
        if report.get('backend') != 'jax' or not isinstance(report.get('devices'),int) or report['devices'] < 1:
            raise ValueError('No usable CUDA device in the BulkRNABERT report')
        return report
    except (ValueError, IndexError) as error:
        raise ValueError('BulkRNABERT runtime did not return a CUDA-device report') from error


def input_paths(plan, jobs):
    paths = set()
    if plan.get('mode') == 'prediction_only':
        for job in jobs:
            target = job['target']
            paths.update([target['expression'], target['metadata'], job['source_receipt']])
            if target.get('holdout'):
                paths.add(target['holdout'])
            if job['source_job']['condition'] == 'limma':
                paths.update(job['source_definition'][key] for key in ('expression','metadata'))
    else:
        task = plan['definition']
        paths.update([task['expression'], task['metadata']])
        paths.update(task['split'][key] for key in ('source','holdout') if task['split'].get(key))
        if task.get('bert_tpm'):  # prepare_shared uses this even for the CPU lane.
            paths.add(task['bert_tpm'])
        if any(job['kwargs'].get('run_de') for job in jobs) and task.get('de_training_counts'):
            paths.add(task['de_training_counts'])
        if any(job.get('model','').startswith('cellfm') for job in jobs) and task.get('foundation_counts'):
            paths.add(task['foundation_counts'])
        external = task.get('external') or {}
        if external:
            paths.update(external[key] for key in ('metadata','label_metadata') if external.get(key))
            keys = {'core_tpm'} if any(job['kind']=='core' for job in jobs) else set()
            if any(job.get('model')=='bulkrnabert' for job in jobs):
                keys.add('tpm')
            if any(job['kind']=='foundation' and job.get('model')!='bulkrnabert' for job in jobs):
                keys.add('counts')
            paths.update(external[key] for key in keys)
    return paths


def check_r_environment(jobs):
    packages = {'limma','jsonlite'} if any(job['condition']=='limma' or job['kwargs'].get('run_de') for job in jobs) else set()
    if any(job['kwargs'].get('run_de') for job in jobs):
        packages.add('edgeR')
    if not packages:
        return
    try:
        ro = importlib.import_module('rpy2.robjects')
        expression = 'all(vapply(c('+','.join(json.dumps(name) for name in sorted(packages))+'),requireNamespace,logical(1),quietly=TRUE))'
        if not bool(ro.r(expression)[0]):
            raise ValueError('Required R packages are not loadable: '+', '.join(sorted(packages)))
    except Exception as error:
        raise ValueError('Required R/rpy2 environment is unavailable: '+str(error)) from error


def check_model_resources(job, cfg):
    # The worker normally sees a prepared CSV. A launch preflight must also
    # support original Parquet inputs without materializing/correcting them.
    if job.get('model','').startswith('cellfm') and Path(job['expression']).suffix == '.parquet':
        from omiclass.features.cellfm import _validate_resources
        import pyarrow.parquet as pq
        _validate_resources(cfg.cellfm)
        schema = pq.read_schema(job['expression'])
        indexes = json.loads((schema.metadata or {}).get(b'pandas', b'{}')).get('index_columns', [])
        if not indexes or not isinstance(indexes[0], str):
            raise ValueError('CellFM Parquet input needs an explicit gene index: '+job['expression'])
        batch = next(pq.ParquetFile(job['expression']).iter_batches(batch_size=1, columns=[indexes[0]]), None)
        if batch is None or batch.num_rows == 0:
            raise ValueError('CellFM expression input has no gene rows')
        first_gene = str(batch.column(0)[0].as_py())
        mapping = cfg.cellfm.gene_mapping_path or Path(__file__).resolve().parents[1]/'omiclass/data/gencode_v34_GRCh38_hg38.csv'
        if first_gene.startswith('ENSG'):
            require_files([mapping])
        return
    from _shared.worker import resources
    resources(job, cfg)


def check_execution(root, plan, jobs, lane, scratch_root):
    """Check eligible jobs before a controller can create outputs or seed locks."""
    local = scratch_parent(scratch_root)
    paths = input_paths(plan, jobs)
    require_files(paths)
    with preflight_environment(local):
        check_python_environment(root)
        if any(Path(path).suffix == '.parquet' for path in paths):
            importlib.import_module('pyarrow.parquet')
        if plan.get('mode') != 'prediction_only':
            from full_runs.tools.dataset_labels import check_metadata
            check_metadata(plan['definition'])
        from _shared.catalogue import validate_schema
        science = [job['source_job'] if plan.get('mode')=='prediction_only' else job for job in jobs]
        backends = {'cellfm' if job.get('model','').startswith('cellfm') else job.get('model')
                    for job in science if job['kind']=='foundation'}
        if lane == 'gpu' and (backends-{'bulkrnabert'} or not backends):
            report = check_torch_gpu()
            print('GPU preflight: '+json.dumps(report), file=sys.stderr)
        checked = set()
        for original, job in zip(jobs, science):
            cfg = validate_schema(job)
            actual = dict(job)
            if plan.get('mode') == 'prediction_only':
                actual['expression'] = original['target']['expression']
            else:
                task = plan['definition']
                actual['expression'] = task.get('foundation_counts') if job.get('model','').startswith('cellfm') else task['expression']
                actual['expression'] = actual['expression'] or task['expression']
            check_model_resources(actual, cfg)  # Resource validators only; no weight loading.
            if job['kind'] != 'foundation':
                continue
            backend = 'cellfm' if job['model'].startswith('cellfm') else job['model']
            encoder = getattr(cfg, backend)
            key = (backend, str(encoder.root_dir), str(getattr(encoder,'vendor_dir',None)))
            if key in checked:
                continue
            checked.add(key)
            if backend == 'bulkformer':
                typing = importlib.import_module('torch_geometric.typing')
                if getattr(typing,'SparseTensor',None) is None:
                    raise ValueError('BulkFormer requires torch_geometric.typing.SparseTensor')
                importlib.import_module('torch_sparse')
                importlib.import_module('performer_pytorch')
            elif backend == 'cellfm':
                from omiclass.features.cellfm import _import_cellfm
                _import_cellfm(encoder)  # Import definitions only; no model/checkpoint construction.
            elif backend == 'bulkrnabert':
                report = check_bert_runtime()
                print('GPU preflight: '+json.dumps(report), file=sys.stderr)
        check_r_environment(science)
    print('Execution preflight passed on '+socket.gethostname().split('.')[0]+
          ': environment, inputs/resources and local scratch; no fits or extraction.', file=sys.stderr)

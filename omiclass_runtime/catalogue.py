"""Load portable, non-patient catalogue snapshots through the existing planner."""
import copy
import os
from pathlib import Path
import shutil
import sys

from .config import ROOTS, expand, source_root
from .io import read, identity


def bootstrap(config=None):
    root = Path(config['source_root']) if config else source_root()
    for p in (root, root/'full_runs'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    return root


def registry(settings=None, *, hydrate=True):
    base = bootstrap() / 'full_runs/config'
    roots = {k: os.environ.get('OMICLASS_' + k.upper() + '_ROOT', str(Path.cwd()/'omiclass-work'/k)) for k in ROOTS}
    data, profiles = expand(read(base/'registry.json'), roots), expand(read(base/'profiles.json'), roots)
    for profile in profiles.values():
        profile['effective']['bulkrnabert']['python_executable'] = sys.executable
    reference = data['cpu_reference_protocol']
    reference['rscript_path'] = os.environ.get('OMICLASS_RSCRIPT') or shutil.which('Rscript') or 'Rscript'
    reference['r_library_path'] = os.environ.get('OMICLASS_R_LIBRARY', str(Path(sys.base_prefix)/'lib/R/library'))
    if hydrate:
        for task in data['tasks'].values():
            descriptor = task.get('private_protocol')
            if descriptor:
                path = Path(descriptor['path'])
                if path.is_file():
                    from .io import sha256
                    if sha256(path) != descriptor['sha256']:
                        raise ValueError('Private cohort protocol checksum differs: ' + str(path))
                    task.update(expand(read(path),roots))
                # Enumeration is possible offline; actual preparation must refuse.
                else:
                    task['_missing_private_protocol'] = str(path)
    if settings:
        from _shared.catalogue import remap
        document = read(settings)
        if set(document)-{'path_replacements'}:
            raise ValueError('Catalogue settings accept path_replacements only')
        replacements = document.get('path_replacements', {})
        if any(not Path(k).is_absolute() or not Path(v).is_absolute() for k,v in replacements.items()):
            raise ValueError('Catalogue path replacements must be absolute')
        data, profiles = remap(data,replacements), remap(profiles,replacements)
    return data, profiles


def training_plan(task, seed, config):
    """The current native plan, with only operational resource/location changes."""
    bootstrap(config)
    from model_runner import build_plan
    plan = build_plan(task, seed, 1, within_task_jobs=1, run_tag=config['run_tag'])
    if plan.get('mode') != 'prediction_only':
        # Apply the same task label mapping as the existing GPU entrypoint,
        # without needing to read patient metadata to enumerate an offline plan.
        for job in plan['jobs']:
            project = job['kwargs']['project']
            if project['cluster_column'] != plan['definition']['label']:
                if job['lane'] != 'gpu':
                    raise ValueError('Unexpected CPU label mismatch')
                project['cluster_column'] = plan['definition']['label']
        plan['identity'] = identity({k:v for k,v in plan.items() if k!='identity'})
    return plan


def select(jobs, *, lane=None, backend=None, classifier=None, configuration=None):
    def matches(job):
        model = job.get('model', 'native')
        return ((not lane or job['lane'] in lane) and
                (not backend or model in backend or ('cpu' in backend and job['kind']=='core') or
                 ('cellfm' in backend and model.startswith('cellfm'))) and
                (not classifier or job.get('classifier') in classifier) and
                (not configuration or job['id'] in configuration or job.get('comparison_group') in configuration))
    return [copy.deepcopy(j) for j in jobs if matches(j)]

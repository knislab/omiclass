"""Construct API calls from recovered parameter snapshots; never fit anything."""
import copy
import json
import os
from pathlib import Path

from .common import HOME, read, identity

REPRESENTATIONS = ('full', 'supervised', 'pca', 'supervised_pca')
CLASSIFIERS = ('mlp', 'mlp_smote', 'svm', 'lr', 'omiclass')
NATIVE_CLASSIFIERS = ('omiclass', 'mlp', 'svm', 'lr')
RAW_OMICLASS = 'expression__none__omiclass'
SUPPLEMENTARY_TASK = 'cll/internal'
MODELS = ('bulkformer', 'bulkrnabert', 'cellfm_1view', 'cellfm_20view')
REFERENCE_METHODS = ('frozen_quantile', 'fsva_exact')
PATH_FIELDS = {'root_dir', 'graph_path', 'graph_weights_path', 'gene_embedding_path',
    'checkpoint_path', 'gene_info_path', 'gene_lengths_path', 'interested_gene_path',
    'vendor_dir', 'checkpoint_directory', 'vocabulary_path', 'python_executable', 'gtf_path',
    'covariates_path', 'control_genes_path', 'rscript_path', 'r_library_path', 'annotation_path', 'gene_mapping_path'}


def benchmark_classifiers(task, configuration):
    if configuration=='expression__none' and task!=SUPPLEMENTARY_TASK:
        return tuple(name for name in NATIVE_CLASSIFIERS if name!='omiclass')
    return NATIVE_CLASSIFIERS


def benchmark_scope(task, configuration):
    if configuration==RAW_OMICLASS:
        return 'supplementary' if task==SUPPLEMENTARY_TASK else 'excluded'
    if configuration=='expression__limma__omiclass':return 'excluded'
    if task not in {'cll/internal','cll/dkfz'} and 'fsva_exact' in configuration.split('__'):return 'excluded'
    return 'primary'


def local_annotations(cfg):
    directory = HOME/'resources/annotations'
    if os.environ.get('OMICLASS_PORTABLE'):
        directory = Path(os.environ['OMICLASS_ANNOTATIONS_ROOT'])
    name = 'gencode_v34_GRCh38_hg38.csv' if cfg['project']['version'] == 38 else 'gencode_GRCh37_hg19.csv'
    cfg['normalization']['annotation_path'] = str(directory/name)
    original = cfg['normalization'].get('gene_lengths_path')
    if original and Path(original).name in {'gencode_GRCh37_hg19.csv', 'gencode_v34_GRCh38_hg38.csv'}:
        cfg['normalization']['gene_lengths_path'] = str(directory/Path(original).name)
    if 'cellfm' in cfg:
        cfg['cellfm']['gene_mapping_path'] = str(directory/'gencode_v34_GRCh38_hg38.csv')
    return cfg


def remap(value, replacements):
    if isinstance(value, dict):
        return {k: remap(v, replacements) for k, v in value.items()}
    if isinstance(value, list):
        return [remap(v, replacements) for v in value]
    if isinstance(value, str):
        for old, new in sorted(replacements.items(), key=lambda x: -len(x[0])):
            if value == old or value.startswith(old.rstrip('/') + '/'):
                return new.rstrip('/') + value[len(old.rstrip('/')):]
    return value


def registry(settings=None):
    if os.environ.get('OMICLASS_PORTABLE') or not (HOME/'registry.json').is_file():
        from omiclass_runtime.catalogue import registry as portable_registry
        return portable_registry(settings)
    data = read(HOME/'registry.json')
    profiles = read(HOME/'profiles.json')
    overrides = read(settings) if settings else {}
    if set(overrides) - {'path_replacements'}:
        raise ValueError('Settings accept path_replacements only; scientific parameters are snapshotted')
    replacements = overrides.get('path_replacements', {})
    if not isinstance(replacements, dict) or any(not Path(k).is_absolute() or not Path(v).is_absolute()
                                                for k, v in replacements.items()):
        raise ValueError('path_replacements must map absolute source paths to absolute replacement paths')
    return remap(data, replacements), remap(profiles, replacements)


def absolute_resources(cfg, root):
    for group in ['bulkformer', 'cellfm', 'bulkrnabert', 'normalization', 'batch_correction']:
        for key, value in cfg.get(group, {}).items():
            if key in PATH_FIELDS and value and not Path(value).is_absolute():
                cfg[group][key] = str(Path(root) / value)
    return cfg


def build_plan(task_key, seed, n_jobs, *, settings=None, run_tag=None):
    if seed < 0 or seed > 2**32 - 1:
        raise ValueError('--seed must be in [0, 2**32-1]')
    if n_jobs == 0 or n_jobs < -1:
        raise ValueError('--n-jobs must be -1 or a positive integer')
    if run_tag and (not run_tag.replace('-', '').replace('_', '').isalnum()):
        raise ValueError('--run-tag must contain only letters, digits, hyphens and underscores')
    data, profiles = registry(settings)
    if task_key not in data['tasks'] and task_key in data.get('retired_tasks', {}):
        raise ValueError(data['retired_tasks'][task_key]['reason'])
    task = copy.deepcopy(data['tasks'][task_key])
    if task.get('protocol') == 'prediction_only':
        from .third_cohort import build_prediction_plan
        return build_prediction_plan(task_key, seed, n_jobs, settings=settings, run_tag=run_tag)
    from omiclass_runtime.config import root
    result_root = root('results', HOME)/task_key/'results'
    namespace = task.get('results_namespace')
    if namespace:
        if not namespace.replace('-', '').replace('_', '').isalnum():
            raise ValueError('Invalid task results namespace')
        result_root /= namespace
    if run_tag:
        result_root /= run_tag
    seed_root = result_root/f'seed_{seed}'
    shared = seed_root/'shared'
    split_path = shared/'split.json'
    protocol = data['foundation_protocols']
    jobs = []

    def base(profile):
        cfg = absolute_resources(copy.deepcopy(profiles[profile]['effective']), data['research_root'])
        cfg.pop('foundation', None)
        cfg['project'].update(meta_path=task['metadata'], classes_names=task['classes'],
                              hold_out_path=task['split'].get('holdout'), geneset_path=None)
        cfg['runtime'].update(random_state=seed, n_jobs=n_jobs)
        cfg['runtime']['survival_prediction']['enabled'] = False
        cfg['runtime']['feature_reduction']['enabled'] = False
        cfg['surface_markers']['enabled'] = False
        for backend in ['bulkformer', 'cellfm', 'bulkrnabert']:
            if backend in cfg:
                cfg[backend]['enabled'] = False
        return cfg

    conditions = ('none',) if task['correction_na'] else ('none', 'limma')
    for condition in conditions:
        for de in [True, False]:
            job_id = f'{"de" if de else "expression"}__{condition}'
            profile = task['cpu_profiles'][condition]
            cfg = base(profile)
            cfg['project'].update(name='Omiclass_'+task_key.replace('/', '_')+'_'+job_id,
                                  out_dir=str(seed_root/'cpu'/job_id/'ATTEMPT'/'output'),
                                  split_data_dir=str(seed_root/'cpu'/job_id/'ATTEMPT'/'output'))
            cfg['batch_correction']['algorithm'] = condition
            cfg['de']['geneset_selection'] = de
            if not de:
                cfg['runtime']['feature_selection']['enabled'] = False
            local_annotations(cfg)
            classifiers=benchmark_classifiers(task_key,job_id)
            cfg['classification'] = dict(classifiers=list(classifiers),
                mlp=dict(protocol['article_head'], smote_k_neighbors=5), lr_c_values=protocol['lr']['C'])
            kwargs = dict(cfg, raw_count=True, run_de=de, run_batch=condition=='limma',
                          reuse_split=True, split_json=str(split_path))
            jobs.append(dict(id=job_id, lane='cpu', kind='core', profile=profile,
                classifiers=list(classifiers),
                condition=condition, expression=str(shared/'expression.csv'), kwargs=kwargs,
                external=task.get('external') if task['protocol']=='frozen_external' else None))

    if not task['correction_na']:
        # Full-expression reference conditions inherit the corrected native
        # profile and fit their references within each training partition.
        template = next(job for job in jobs if job['id']=='expression__limma')
        reference_protocol = data['cpu_reference_protocol']
        for method in REFERENCE_METHODS:
            job = copy.deepcopy(template)
            job_id = 'expression__'+method
            attempt = seed_root/'cpu'/job_id/'ATTEMPT'
            cfg = job['kwargs']
            cfg['project'].update(name='Omiclass_'+task_key.replace('/', '_')+'_'+job_id,
                out_dir=str(attempt/'output'),split_data_dir=str(attempt/'output'))
            cfg['batch_correction'].update(algorithm=method,input_scale='log1p_tpm',
                training_samples_path=str(attempt/'reference_input/train_ids.txt'),
                reference_path=None,reference_random_state=seed)
            if method=='fsva_exact':
                cfg['batch_correction'].update(n_factors=reference_protocol['n_factors'],
                    rscript_path=reference_protocol['rscript_path'],
                    r_library_path=reference_protocol['r_library_path'])
            cfg.update(raw_count=False,run_de=False,run_batch=True)
            job.update(id=job_id,condition=method,
                normalization_source=str(shared/'expression.csv'),
                expression=str(attempt/'reference_input/log1p_tpm.csv'))
            jobs.append(job)

    for model in MODELS:
        backend = 'cellfm' if model.startswith('cellfm') else model
        for pooling in protocol['encoders'][model]['poolings']:
            for condition in conditions:
                for representation in REPRESENTATIONS:
                    profile = task['gpu_profiles'][model][representation]
                    cfg = base(profile)
                    # Keep task-specific gene/count normalization and correction
                    # variables from the successful native task, not a CLL template.
                    native = profiles[task['cpu_profiles'][condition]]['effective']
                    cfg['normalization'] = copy.deepcopy(native['normalization'])
                    cfg['batch_correction'] = copy.deepcopy(native['batch_correction'])
                    cfg['batch_correction']['algorithm'] = 'limma' if condition=='limma' else 'none'
                    cfg['project']['version'] = native['project']['version']
                    cfg['runtime']['feature_selection']['enabled'] = False
                    cfg[backend]['enabled'] = True
                    cfg[backend]['device'] = 'gpu' if backend=='bulkrnabert' else 'cuda'
                    cfg[backend]['batch_size'] = protocol['encoders'][model]['batch_size']
                    if backend == 'cellfm':
                        cfg[backend]['num_views'] = protocol['encoders'][model]['num_views']
                        cfg[backend]['random_state'] = seed
                    reduction = cfg[backend]['reduction']
                    if task['legacy'] in {'als','ibd'}:
                        reduction.update(copy.deepcopy(protocol['reduction']))
                    reduction.update(strategy=representation, random_state=seed)
                    if backend == 'bulkformer':
                        cfg[backend]['aggregate_type'] = 'all' if pooling=='max_mean_median' else pooling
                    if backend == 'bulkrnabert':
                        cfg[backend]['tpm_input_path'] = str(shared/'bert_tpm.csv') if task['bert_tpm'] else None
                        cfg[backend]['cache_dir'] = str(seed_root/'gpu'/'bert_legacy_cache_unused')
                    article = dict(protocol['article_head'], smote_k_neighbors=5)
                    bert = dict(learning_rate=0.001, batch_size=32, max_epochs=200,
                        patience=20, validation_fraction=0.2, min_delta=0.0, threads=1, smote_k_neighbors=5)
                    cfg['foundation'] = dict(enabled=True, model=model, classifier='omiclass', classifiers=list(CLASSIFIERS),
                        representation=representation, pooling=pooling, extraction_seed=seed,
                        seed_policy='runtime_v1',
                        input_scale='counts', correction=condition, allow_transductive_correction=condition=='limma',
                        mode='train', prediction_scope='external', run_dir=None,
                        split_path=str(split_path), article_head=article, bert_head=bert,
                        lr_c_values=protocol['lr']['C'])
                    job_id = '__'.join([model, pooling, condition, representation, 'all_classifiers'])
                    output = str(seed_root/'gpu'/job_id/'ATTEMPT'/'output')
                    cfg['project'].update(name='Omiclass_'+task_key.replace('/', '_'),
                                          meta_path=str(shared/'foundation_metadata.csv'),
                                          out_dir=output, split_data_dir=output)
                    local_annotations(cfg)
                    jobs.append(dict(id=job_id, lane='gpu', kind='foundation', profile=profile,
                        condition=condition, model=model, representation=representation,
                        pooling=pooling, classifiers=list(CLASSIFIERS),
                        expression=str(shared/'expression.csv'), kwargs=cfg,
                        external=task.get('external') if task['protocol']=='frozen_external' else None))
    if len({j['id'] for j in jobs}) != len(jobs):
        raise AssertionError('Duplicate configuration IDs')
    exclusions = [dict(configuration='tokens', reason='Outside the four requested pooled representations'),
        dict(configuration='cls', reason='Unsupported by the current API'),
        dict(configuration='BulkFormer max-only/median-only', reason='Outside recovered manuscript pooling options'),
        dict(configuration='foundation reference corrections', reason='Not requested; foundation runners retain none/limma'),
        dict(configuration='reference_ruv', reason='Not requested')]
    if not task['correction_na']:
        exclusions.extend(dict(configuration='de__'+method,status='unsupported',
            reason='Existing frozen-reference API forces run_de=False; combining original DE with this method needs additional implementation')
            for method in REFERENCE_METHODS)
    if task['correction_na']:
        exclusions.append(dict(configuration='all corrected CPU/GPU configurations',
                               status='N/A', reason=task['correction_na']))
    # Task-specific input and correction designs reuse the profile snapshots.
    for job in jobs:
        for group, values in task.get('config_overrides', {}).items():
            job['kwargs'][group].update(copy.deepcopy(values))
        if task.get('config_overrides'):
            local_annotations(job['kwargs'])
    # New tasks declare real source units; original tasks retain their defaults.
    if task.get('input_units') == 'log1p_tpm':
        for job in jobs:
            if job['lane'] == 'cpu':
                if job['kwargs'].get('run_de') and not task.get('de_training_counts'):
                    job['blocked_reason'] = task.get('count_input_blocker',
                        'Native DE requires counts; external cohort supplies normalized expression only.')
                else:
                    job['kwargs'].update(raw_count=False,
                                         run_batch=job['condition'] != 'none')
                    if job['kwargs'].get('run_de'):
                        job['kwargs']['de']['training_counts_path'] = task['de_training_counts']
                    job['kwargs']['runtime']['log_transform'] = False
                    if job['condition'] in REFERENCE_METHODS:
                        job['normalization_input_scale'] = 'log1p_tpm'
            elif job.get('model', '').startswith('cellfm') and task.get('foundation_counts'):
                job['expression'] = task['foundation_counts']
                job['kwargs']['foundation']['input_scale'] = 'counts'
            elif job.get('model') in task.get('normalized_foundation_models', ['bulkrnabert']):
                job['expression'] = str(shared/'bert_tpm.csv')
                job['kwargs']['foundation']['input_scale'] = 'tpm'
            else:
                job['blocked_reason'] = task.get('count_encoder_blocker',
                    'BulkFormer/CellFM require counts under the existing API; external expression is normalized.')
                if job.get('model', '').startswith('cellfm') and task.get('de_training_counts'):
                    # Keep even blocked previews on genuine training counts.
                    # Missing external counts remain an explicit launch blocker.
                    job['expression'] = task['de_training_counts']
    plan = dict(schema_version=1, task=task_key, title=task['title'], seed=seed,
        seed_root=str(seed_root), shared=str(shared), definition=task, jobs=jobs,
        expected={lane: [j['id'] for j in jobs if j['lane']==lane] for lane in ['cpu','gpu']},
        exclusions=exclusions, seed_exceptions=[],
        cache_policy='One extraction per encoder/pooling/representation/correction group; five classifier protocols share only raw frozen embeddings.')
    # n_jobs affects execution resources and is audited per receipt; callers may
    # choose different CPU worker counts for the two lanes of the same seed.
    scientific = copy.deepcopy(plan)
    for j in scientific['jobs']:
        j['kwargs']['runtime'].pop('n_jobs')
    plan['identity'] = identity(scientific)
    return plan


def validate_schema(job):
    from omiclass.config.schema import Config
    from omiclass.config.overrides import RUNTIME_OPTIONS, normalize_user_overrides
    from sklearn.metrics import get_scorer
    cfg = Config(**{k:v for k,v in job['kwargs'].items() if k not in RUNTIME_OPTIONS})
    # Full historical settings are loaded through the API's supported frozen
    # config mechanism, not incorrectly submitted as restricted CLI overrides.
    normalize_user_overrides(api_kwargs(job))
    get_scorer(cfg.runtime.scoring)
    if cfg.runtime.tuning.method!='bayes' or cfg.runtime.bayesian_iterations<0:
        raise ValueError('Unsupported native tuning settings')
    if cfg.runtime.random_state != job['kwargs']['runtime']['random_state']:
        raise ValueError('Seed changed during API configuration loading')
    if job['condition'] in REFERENCE_METHODS:
        from omiclass.cli.runtime import create_runtime_options_from_path_conf_kwargs
        if job['kwargs'].get('run_de') or cfg.de.geneset_selection or cfg.runtime.feature_selection.enabled:
            raise ValueError('Frozen-reference jobs are full-expression conditions; original DE is not supported on this API route')
        options=create_runtime_options_from_path_conf_kwargs(cfg,Path(job['expression']),api_kwargs(job))
        if options.run_de or options.input_mode!='batch_correction' or cfg.batch_correction.input_scale!='log1p_tpm':
            raise ValueError('Frozen-reference input scale or runtime routing changed')
        if cfg.batch_correction.reference_random_state!=cfg.runtime.random_state:
            raise ValueError('Reference seed must match the runtime seed')
    return cfg


def api_kwargs(job):
    from_keys={'raw_count','run_de','run_batch','reuse_split','split_json'}
    values={key:copy.deepcopy(value) for key,value in job['kwargs'].items() if key in from_keys}
    values['output_dir']=job['kwargs']['project']['out_dir']
    return values

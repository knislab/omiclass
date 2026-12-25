"""Verify native outputs and receipts without fitting or unpickling a model."""
import csv
import math
import os
from pathlib import Path

from .common import read, sha256, owned

_asset_hashes={}


def _hasher(checksum):
    if checksum is not None:return checksum
    if os.environ.get('OMICLASS_PORTABLE')=='1':
        from omiclass_runtime.verification_cache import checksum as shared_checksum
        return shared_checksum
    return sha256


def verify_encoder_assets(manifest,*,checksum=None):
    hash_file=_hasher(checksum)
    assets=manifest.get('encoder_assets',{})
    required=['checkpoint_config','checkpoint_weights'] if manifest['model']=='bulkrnabert' else ['checkpoint_path']
    for key in required:
        require(isinstance(assets.get(key),dict) and bool(assets[key].get('sha256')),
                f'Encoder checkpoint identity missing: {key}')
    def walk(value):
        if isinstance(value,dict):
            if 'path' in value and 'sha256' in value:
                path=Path(value['path'])
                require(path.is_file(),f'Encoder/resource no longer exists: {path}')
                stat=path.stat()
                cache_key=(str(path),stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)
                if cache_key not in _asset_hashes:
                    _asset_hashes[cache_key]=hash_file(path)
                require(_asset_hashes[cache_key]==value['sha256'],f'Encoder/resource changed: {path}')
            for child in value.values():
                walk(child)
        elif isinstance(value,list):
            for child in value:
                walk(child)
    walk(assets)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def table(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def exact_split(path, expected):
    observed=read(path)
    for key in ['train_index','test_index']:
        require(observed[key]==expected[key],f'{path}: {key} differs from the shared patient assignments')


def safe_file(root, relative, *, nonempty=True):
    path=(root/relative).resolve()
    require(path.is_relative_to(root.resolve()) and path!=root.resolve(),'Artifact path escapes output')
    require(path.is_file() and (not nonempty or path.stat().st_size>0),f'Missing/empty artifact: {path}')
    return path


def verify_selection_components(run):
    """Empty component lists are legitimate; the final selection must be usable."""
    directory = run / 'train_artifacts'
    final = directory / 'selected_genes_final.txt'
    if not final.exists():
        return
    genes = safe_file(directory, final.name).read_text().splitlines()
    require(len(genes) == len(set(genes)) and all(genes), 'Invalid final DE selection')
    sources = table(safe_file(directory, 'selected_gene_sources.csv'))
    require([row['gene'] for row in sources] == genes, 'DE sources differ from final selection')
    for source, filename in [('one_vs_rest', 'selected_genes_one_vs_rest.txt'),
                             ('pairwise_close_class', 'selected_genes_pairwise_close_class.txt')]:
        observed = safe_file(directory, filename, nonempty=False).read_text().splitlines()
        require(observed == [row['gene'] for row in sources if row['source'] == source],
                'DE component differs from selected-gene provenance: ' + filename)


def verify_training(run, job, split, expected_models=None):
    run=owned(run)
    verify_selection_components(run)
    for name in ['config.freeze.yaml','split.json','leaderboard.csv','test_metrics.csv']:
        safe_file(run,name)
    exact_split(run/'split.json',split)
    board=table(run/'leaderboard.csv')
    require(bool(board),'Empty leaderboard')
    keys=[row['model'] for row in board]
    require(len(keys)==len(set(keys)),'Duplicate leaderboard candidates')
    if expected_models:
        require(set(keys)==set(expected_models),'Missing/unexpected native model candidates')
    if job['kind']=='core' or job.get('classifier')=='omiclass' or 'omiclass' in job.get('classifiers',[]):
        require(all(row.get('status')=='ok' for row in board),'A native candidate failed or was skipped')
        require(any('random_forest' in key for key in keys) and
                any('xgboost' in key for key in keys) and
                any('light_gbm' in key for key in keys) and any(key.split('__')[-1]=='stacked_ensemble' for key in keys),
                'Native model selection suite is incomplete')
    metrics=table(run/'test_metrics.csv')
    require({row['model'] for row in metrics}==set(keys),'Holdout evaluation missing for a fitted candidate')
    for row in metrics:
        require(int(row['n_test'])==len(split['test_index']),'Holdout evaluation population changed')
        for metric in (['accuracy','f1_macro','precision_macro','recall_macro'] if job.get('classifiers') else ['accuracy','f1_macro']):
            value=float(row[metric])
            require(math.isfinite(value) and 0<=value<=1,f'Invalid {metric}')
    if job['kind']=='foundation':
        manifest=read(run/'foundation.json')
        require(manifest['status']=='complete' and manifest['format_version']==2,'Incomplete foundation bundle')
        verify_encoder_assets(manifest)
        require(set(manifest['models'])==set(keys),'Foundation model inventory differs from leaderboard')
        for relative, digest in manifest['artifact_sha256'].items():
            require(sha256(safe_file(run,relative,nonempty=False))==digest,'Foundation artifact checksum mismatch')
        require(manifest['model']==job['model'] and
                manifest['representation']==job['representation'] and manifest['pooling']==job['pooling'],
                'Foundation configuration differs from planned configuration')
        if job.get('classifiers'):
            require(manifest.get('classifiers')==job['classifiers'],'Classifier group differs from plan')
            require(set(manifest.get('model_classifiers',{}))==set(keys) and
                    set(manifest['model_classifiers'].values())==set(job['classifiers']),
                    'A classifier family is missing')
            for name in ['selection.json','cv_metrics.csv','oof_predictions.csv','cv_results.joblib','final_report.html']:
                safe_file(run,name)
            chosen=read(run/'selection.json')
            require(chosen.get('holdout_used') is False and chosen.get('source')=='training_outer_cv' and
                    chosen['selected_model']==manifest['selected_model'],'Selection lacks training-only CV provenance')
            require(all(row.get('status')=='ok' for row in board),'A classifier failed')
            for row in board:
                for metric in ['selection_score_mean','accuracy_mean','f1_macro_mean','precision_macro_mean','recall_macro_mean']:
                    require(math.isfinite(float(row[metric])),f'Missing/nonfinite CV {metric}')
            scoring={row['selection_scoring'] for row in board}
            require(scoring=={chosen['scoring']},'Different selection scorers were compared')
            winner=sorted(board,key=lambda row:(-float(row['selection_score_mean']),row['model']))[0]['model']
            require(winner==manifest['selected_model'],'Saved winner differs from CV ranking')
            for key in keys:
                safe_file(run,f'reports/{key}.html')
        else:
            require(manifest['classifier']==job['classifier'],'Foundation classifier differs from plan')
        exact_split(run/'split.json',split)
        predictions=table(run/'holdout_predictions.csv')
        for key in keys:
            ids=[row['sample_id'] for row in predictions if row['model']==key]
            require(ids==split['test_index'],'Foundation predictions do not cover the exact holdout')
        selection=manifest['selected_model']
        require(selection in keys,'Missing selected foundation model')
    else:
        scope=read(run/'preprocessing/scoped.json')
        require(scope['train_ids']==split['train_index'] and scope['test_ids']==split['test_index'],
                'Fitted core partition differs from shared split')
        selection=scope['selected_model']
        require(selection in keys,'Missing training-CV-selected model')
        safe_file(run,scope['model_path'])
        # Every successful native candidate must retain its own fitted model.
        for key in keys:
            require(any((run/'train_artifacts').glob(key+'*.joblib')),
                    f'Missing fitted candidate artifact: {key}')
        if job.get('classifiers'):
            manifest=read(safe_file(run,'classification.json'))
            chosen=read(safe_file(run,'selection.json'))
            require(manifest['status']=='complete' and manifest['classifiers']==job['classifiers'],
                    'Native classifier group is incomplete or differs from plan')
            require(set(manifest['models'])==set(keys) and
                    set(manifest['model_classifiers'].values())==set(job['classifiers']),
                    'Native comparison is missing a candidate or classifier family')
            for relative in manifest['models'].values():safe_file(run,relative)
            for name in ['cv_metrics.csv','oof_predictions.csv','cv_results.joblib','final_report.html']:
                safe_file(run,name)
            require(chosen['source']=='training_outer_cv' and chosen['holdout_used'] is False,
                    'Native comparison lacks training-only selection provenance')
            winner=sorted(board,key=lambda row:(-float(row['selection_score_mean']),row['model']))[0]['model']
            require(winner==selection==manifest['selected_model']==chosen['selected_model'],
                    'Native selected model differs from CV ranking')
            for row in board:
                for metric in ['selection_score_mean','accuracy_mean','f1_macro_mean','precision_macro_mean','recall_macro_mean']:
                    require(math.isfinite(float(row[metric])),f'Missing/nonfinite native CV {metric}')
                safe_file(run,f'reports/{row["model"]}.html')
        if job.get('normalization_source'):
            require(scope.get('reference') is True and scope.get('de') is False and
                    scope.get('correction_transductive') is False,'Native reference fitting/routing changed')
            require(scope.get('input_mode')=='batch_correction','Native reference input mode changed')
            proof=read(safe_file(run,'preprocessing/reference_scopes.json'))
            require(proof['method']==job['condition'] and set(proof['models'])==set(keys),
                    'Reference method or candidate coverage changed')
            require(proof['allowed_train_ids']==split['train_index'] and
                    proof['holdout_used_for_reference_fit'] is False and
                    proof['native_reference_fitted_inside_estimators'] is True,'Reference ownership changed')
            for rows in proof['models'].values():
                require(bool(rows),'Candidate lacks fitted reference evidence')
                for row in rows:
                    require(row['method']==job['condition'] and bool(row['fit_ids']) and
                            set(row['fit_ids'])<=set(split['train_index']),'Reference includes held-out samples')
            safe_file(run,'final_report.html')
            for key in keys:safe_file(run,f'reports/{key}.html')
    return dict(models=keys,selected_model=selection,train_count=len(split['train_index']),
                test_count=len(split['test_index']))


def inventory(attempt):
    attempt=owned(attempt)
    scientific={'.json','.yaml','.yml','.csv','.npz','.npy','.joblib','.pt','.rds','.html','.svg','.txt'}
    return {str(p.relative_to(attempt)):sha256(p) for p in sorted(attempt.rglob('*'))
            if p.is_file() and p.suffix.lower() in scientific and p.name not in
            {'receipt.json','worker_result.json','progress_summary.json','runtime_policy.json'}}


def verify_receipt(receipt, fingerprint, *, hash_files=True, read_only_root=None,checksum=None):
    hash_file=_hasher(checksum)
    try:
        require(receipt.get('status')=='complete','Not completed')
        require(receipt['fingerprint']==fingerprint,'Configuration/input/implementation identity changed')
        if read_only_root is None:
            attempt=owned(receipt['attempt'])
        else:
            attempt=Path(receipt['attempt']).resolve()
            base=Path(read_only_root).resolve()
            require(attempt.is_relative_to(base) and attempt!=base, 'Source receipt escapes its read-only root')
        artifacts=receipt['artifacts']
        require(len(artifacts)>=5,'Completion receipt has insufficient artifacts')
        for relative,digest in artifacts.items():
            path=safe_file(attempt,relative,nonempty=False)
            if hash_files:
                require(hash_file(path)==digest,f'Artifact changed: {relative}')
        # A receipt certifies this actual worker result, including external
        # evaluation where required. Existence of an HTML report is insufficient.
        result=read(attempt/'worker_result.json')
        require(result['status']=='complete','Missing verified worker result')
        require(hash_file(attempt/'worker_result.json')==receipt['worker_result_sha256'],
                'Worker result changed')
        foundation=Path(result['out_dir'])/'foundation.json'
        if hash_files and foundation.is_file():
            verify_encoder_assets(read(foundation),checksum=hash_file)
        if hash_files:
            verify_shared_dependencies(attempt,checksum=hash_file)
        return True,None
    except (OSError,ValueError,KeyError,TypeError) as exc:
        return False,str(exc)


def verify_shared_dependencies(attempt,*,checksum=None):
    """Thin receipts certify the immutable producer tree transitively."""
    hash_file=_hasher(checksum)
    for path in Path(attempt).rglob('shared_cache.json'):
        document = read(path)
        if document.get('version') == 3:
            if 'canonical_manifest' in document:
                descriptor=document['canonical_manifest'];canonical=Path(descriptor['path'])
                require(hash_file(canonical)==descriptor['sha256'],'Canonical extraction manifest changed')
                manifest=read(canonical);payload=Path(manifest['payload'])
                require(manifest['payload_sha256']==document['payload']['sha256'] and
                        payload.resolve()==Path(document['payload']['path']).resolve(),
                        'Canonical embedding descriptor differs')
                handles=[document['payload']]
                for name,expected in manifest['files'].items():
                    dependency=(payload.parent/'extraction'/name).resolve()
                    require(dependency.is_relative_to((payload.parent/'extraction').resolve()),'Extraction dependency escapes canonical tree')
                    handles.append(dict(path=str(dependency),sha256=expected))
                    if dependency.name.endswith('.shared_artifacts.json'):
                        require(hash_file(dependency)==expected,'Shared correction descriptor changed')
                        handles.extend(read(dependency)['dependencies'])
            else:
                handles=document['dependencies']
            for handle in handles:
                require(Path(handle['path']).is_file() and hash_file(handle['path']) == handle['sha256'],
                        'Shared extraction dependency missing/changed: ' + handle['path'])
    paths=list(Path(attempt).rglob('artifact_dependencies.json')) + list(Path(attempt).rglob('final_artifact_dependencies.json'))
    for path in paths:
        for handle in read(path)['dependencies'].values():
            if not Path(handle['path']).exists():
                from omiclass_runtime.fsva_retirement import retired_dependency
                if retired_dependency(attempt,handle):continue
            require(Path(handle['path']).is_file() and hash_file(handle['path']) == handle['sha256'],
                    'Fitted artifact dependency missing/changed: ' + handle['path'])
    for path in Path(attempt).rglob('*.shared_artifacts.json'):
        for handle in read(path)['dependencies']:
            require(Path(handle['path']).is_file() and hash_file(handle['path'])==handle['sha256'],
                    'Shared preprocessing dependency missing/changed: '+handle['path'])

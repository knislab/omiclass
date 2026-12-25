"""Input alignment/format conversion and native split delegation only.

No expression normalization, DE, correction, learned transform or encoder is
implemented here. All source files are read-only dependencies.
"""
import csv
import json
import os
from pathlib import Path

from .common import REPO, atomic, identity, lock, owned, read, sha256


def matrix_columns(path):
    path = Path(path)
    if path.suffix == '.parquet':
        import pyarrow.parquet as pq
        schema = pq.read_schema(path)
        pandas = json.loads(schema.metadata[b'pandas'])
        index = set(x for x in pandas['index_columns'] if isinstance(x, str))
        return [name for name in schema.names if name not in index]
    with path.open(newline='') as stream:
        return next(csv.reader(stream, delimiter='\t' if path.suffix=='.tsv' else ','))[1:]


def dependency_paths(plan):
    task = plan['definition']
    paths = {task['expression'], task['metadata']}
    if task.get('private_protocol'):
        paths.add(task['private_protocol']['path'])
    if task['split'].get('source'):
        paths.add(task['split']['source'])
    if task['split'].get('holdout'):
        paths.add(task['split']['holdout'])
    if task.get('bert_tpm'):
        paths.add(task['bert_tpm'])
    for key in ['de_training_counts', 'foundation_counts']:
        if task.get(key):
            paths.add(task[key])
    if task.get('external'):
        paths.update(task['external'][k] for k in ['metadata','core_tpm','counts','tpm'])
        if task['external'].get('label_metadata'):
            paths.add(task['external']['label_metadata'])
    for job in plan['jobs']:
        path=job['kwargs']['normalization'].get('gene_lengths_path')
        if path:
            paths.add(path)
        for path in [job['kwargs']['normalization'].get('annotation_path'),
                     job['kwargs'].get('cellfm',{}).get('gene_mapping_path')]:
            if path:
                paths.add(path)
    return sorted(paths)


def source_identities(plan):
    resolve=Path
    checksum=sha256
    if os.environ.get('OMICLASS_PORTABLE'):
        from omiclass_runtime.verification_cache import checksum as shared_checksum
        checksum=shared_checksum
    if os.environ.get('OMICLASS_STAGE_RECOVERY_MANIFEST'):
        from omiclass_runtime.stage_adoption import resolver
        from omiclass.utils.artifacts import cached_checksum
        reader=resolver()
        if reader:resolve=reader.resolve;checksum=cached_checksum
    return {p: dict(sha256=checksum(resolve(p)), bytes=resolve(p).stat().st_size)
            if resolve(p).is_file() else dict(absent=True) for p in dependency_paths(plan)}


def write_matrix(source, destination, columns):
    """Keep measurements and the entire gene axis; only align sample columns."""
    if os.environ.get('OMICLASS_PORTABLE'):
        from omiclass_runtime.preparation import matrix
        return matrix(source, owned(destination), columns, _write_matrix)
    return _write_matrix(source, destination, columns)


def _write_matrix(source, destination, columns):
    from omiclass.utils.io import load_matrix
    from omiclass.utils.identifiers import validate_frame_identifiers
    source, destination=Path(source), owned(destination)
    if source.suffix == '.csv' and matrix_columns(source) == list(columns):
        destination.symlink_to(source.resolve())
        return
    frame = load_matrix(source)
    validate_frame_identifiers(frame)
    if set(columns)-set(frame.columns):
        raise ValueError(f'{source}: missing required sample columns')
    frame.loc[:, columns].to_csv(destination)


def prepare_shared(plan, source_hashes):
    if os.environ.get('OMICLASS_STAGE_RECOVERY_MANIFEST'):
        from omiclass_runtime.stage_adoption import prepared
        adopted=prepared(plan,materialize=True)
        if adopted is not None:return adopted
    if not os.environ.get('OMICLASS_PORTABLE'):
        return _prepare_shared_impl(plan, source_hashes)
    import copy
    from uuid import uuid4
    from .catalogue import remap
    shared = owned(plan['shared'])
    if plan['definition'].get('_missing_private_protocol'):
        raise ValueError('Required private cohort protocol missing: ' + plan['definition']['_missing_private_protocol'])
    # Complete shared inputs appear as one directory rename. Unpublished trees
    # are never consumed and can be released by the new-run lifecycle policy.
    with lock(shared.parent/'.preparation.lock'):
        if shared.exists():
            return _prepare_shared_impl(plan, source_hashes)
        temporary = shared.with_name('.shared-pending-' + uuid4().hex)
        local = copy.deepcopy(plan); local['shared'] = str(temporary)
        context = _prepare_shared_impl(local, source_hashes)
        context['prepared_hashes'] = {str(shared/Path(p).relative_to(temporary)):v
                                     for p,v in context['prepared_hashes'].items()}
        atomic(temporary/'context.json', context)
        os.replace(temporary, shared)
        return context


def _prepare_shared_impl(plan, source_hashes):
    import pandas as pd
    from omiclass.utils.io import load_labels, load_matrix
    from omiclass.utils.splits import holdout_split, validate_split
    from .catalogue import validate_schema
    shared = owned(plan['shared'])
    task = plan['definition']
    adaptation=task.get('input_adaptation',{})
    if adaptation.get('prepared_sha256') and source_hashes[task['expression']].get('sha256')!=adaptation['prepared_sha256']:
        raise ValueError('Audited CLL count export differs from its original recorded checksum')
    preparation_implementation=None
    if os.environ.get('OMICLASS_PORTABLE'):
        from omiclass_runtime.provenance import source_inventory
        from omiclass_runtime.config import source_root
        preparation_implementation=identity({k:v for k,v in source_inventory(source_root()).items()
            if k.startswith(('omiclass/','full_runs/_shared/'))})
    context_payload=dict(task=task, seed=plan['seed'], inputs=source_hashes)
    if preparation_implementation is not None:context_payload['implementation']=preparation_implementation
    context_identity = identity(context_payload)
    with lock(shared.parent/'.inputs.lock'):
        context_path = shared/'context.json'
        if context_path.is_file():
            context = read(context_path)
            if context['identity'] != context_identity:
                from omiclass_runtime.pool_continuation import prepared_context
                if not os.environ.get('OMICLASS_PORTABLE') or not prepared_context(plan,source_hashes,context):
                    raise ValueError('Input identities changed for this seed. Preserve old results and use --run-tag NEW_NAME.')
            verify_checksum=sha256
            if os.environ.get('OMICLASS_PORTABLE'):
                from omiclass_runtime.verification_cache import checksum as verify_checksum
            for path, sha in context['prepared_hashes'].items():
                if not Path(path).is_file() or verify_checksum(path) != sha:
                    raise ValueError(f'Shared input/split changed: {path}; use a new --run-tag')
            return context
        # A crash during preparation cannot turn partial inputs into success.
        if shared.exists():
            raise ValueError(f'Partial shared-input directory exists: {shared}; inspect it and use --run-tag NEW_NAME')
        shared.mkdir(parents=True)
        cfg=validate_schema(next(j for j in plan['jobs'] if j['lane']=='cpu'))
        raw_meta=pd.read_csv(task['metadata'],index_col=0,dtype=str)
        if not raw_meta.index.is_unique:
            raise ValueError('Duplicate metadata IDs')
        labels=load_labels(task['metadata'],task['label'],cfg=cfg)
        columns=matrix_columns(task['expression'])
        if len(set(columns)) != len(columns):
            raise ValueError('Duplicate expression sample IDs')
        eligible=[sid for sid in task.get('sample_order',columns) if sid in labels.index]
        if set(labels.index)-set(columns):
            raise ValueError('Labelled source metadata contains samples absent from the recovered expression input')
        y=labels.loc[eligible]
        # Match SplitStep's native canonical numeric code assignment.
        codes=sorted(y.unique()); mapping={value:i for i,value in enumerate(codes)}
        y=y.map(mapping).astype(int)
        X=pd.DataFrame(index=eligible)
        if task['split']['kind']=='fixed':
            split=read(task['split']['source'])
        else:
            *_, split=holdout_split(X,y,method=cfg.runtime.split.method,
                train_ratio=cfg.runtime.split.train_ratio,random_state=plan['seed'],
                hold_out_path=task['split'].get('holdout'))
        validate_split(X,y,split)
        if set(split['train_index']+split['test_index']) != set(eligible):
            raise ValueError('Recovered split does not cover exactly the recovered labelled cohort')
        patient=task.get('patient_column')
        if patient:
            if raw_meta.loc[eligible,patient].isna().any():
                raise ValueError('Missing patient identifiers')
            if set(raw_meta.loc[split['train_index'],patient]) & set(raw_meta.loc[split['test_index'],patient]):
                raise ValueError('Patient overlap between training and test')
        train_set,test_set=set(split['train_index']),set(split['test_index'])
        known_overlap=[(left,right) for left,right in task.get('known_patient_pairs',{}).items()
                       if (left in train_set and right in test_set) or (right in train_set and left in test_set)]
        if known_overlap and task.get('donor_overlap_policy')!='preserve_original_sample_protocol':
            raise ValueError('Original CLL sample-level split crosses known donor aliases: '+str(known_overlap)+
                '. A verified donor-resolved source cohort/split or an explicit historical-protocol decision is required.')
        # Never silently let correction discard a pinned sample.
        if not task['correction_na']:
            corrected=next(j for j in plan['jobs'] if j['lane']=='cpu' and j['condition']=='limma')
            bc=corrected['kwargs']['batch_correction']
            required=[bc['batch_column']]+(bc.get('design_columns') or [])
            values=raw_meta.loc[eligible,required]
            if values.isna().any().any() or values.eq('').any().any() or values[bc['batch_column']].nunique()<2:
                raise ValueError('Recovered correction metadata is incomplete or has fewer than two batches; no samples removed')
        atomic(shared/'split.json',split)
        write_matrix(task['expression'],shared/'expression.csv',eligible)
        fm_meta=raw_meta.loc[eligible].copy()
        label_map=dict(zip(map(str,task['raw_classes']),task['classes']))
        if set(fm_meta[task['label']])-set(label_map):
            raise ValueError('Source labels do not match the recovered explicit class mapping')
        fm_meta[task['label']]=fm_meta[task['label']].map(label_map)
        fm_meta.to_csv(shared/'foundation_metadata.csv')
        if task.get('bert_tpm'):
            write_matrix(task['bert_tpm'],shared/'bert_tpm.csv',eligible)
        prepared=[shared/'expression.csv',shared/'foundation_metadata.csv',shared/'split.json']
        if task.get('bert_tpm'):
            prepared.append(shared/'bert_tpm.csv')
        context=dict(identity=context_identity, source_identities=source_hashes,
            sample_ids=eligible, split=split, classes=task['classes'],
            known_patient_aliases_crossing_holdout=known_overlap,
            patient_check='native patient IDs disjoint' if patient else 'original sample-level design; no new donor grouping inferred',
            prepared_hashes={str(p):sha256(p) for p in prepared})
        atomic(context_path,context)
        return context


def external_ids(task):
    import pandas as pd
    spec=task['external']
    meta=pd.read_csv(spec['metadata'],index_col=0,dtype=str)
    ids=meta.index[meta[spec['cohort_column']].eq(spec['cohort_value'])].tolist()
    if len(ids)!=spec['expected_samples'] or len(set(ids))!=len(ids):
        raise ValueError('External metadata does not match the recovered 122-ID DKFZ cohort')
    if spec.get('label_metadata'):
        original=pd.read_csv(spec['label_metadata'],index_col=0,dtype=str)
        if not original.index.is_unique or set(ids)-set(original.index):
            raise ValueError('Original DKFZ labels do not cover the exact prediction cohort')
        raw=original.loc[ids,spec['label_column']]
        mapping=spec['label_map']
        if set(raw.dropna())-set(mapping):
            raise ValueError('Unexpected original DKFZ label; no guessed recoding permitted')
        truth=raw.map(mapping)
        known=truth.notna()
        if not meta.loc[truth.index[known],task['label']].equals(truth.loc[known].rename(task['label'])):
            raise ValueError('Known original DKFZ labels disagree with merged metadata')
        # The merged historical file calls nine original NA labels unmutated.
        # Restore only the original scoring truth in memory; never modify sources
        # or include these outcomes in classifier fitting/correction design.
        meta.loc[ids,task['label']]=truth
    labelled=meta.loc[ids,task['label']].isin(task['raw_classes'])
    if int(labelled.sum())!=spec['expected_labelled']:
        raise ValueError('DKFZ labelled cohort differs from the recovered 113 known labels')
    return meta,ids


def prepare_external_foundation(plan, model):
    """Align measured inputs only; never fill/drop missing gene measurements."""
    import numpy as np
    import pandas as pd
    from omiclass.utils.io import load_matrix
    shared=owned(plan['shared'])
    task=plan['definition']; spec=task['external']
    meta,ids=external_ids(task)
    reference=read(shared/'context.json')['sample_ids']
    all_ids=reference+ids
    with lock(shared.parent/'.external-inputs.lock'):
        destination=shared/('external_bert.csv' if model=='bulkrnabert' else 'external_counts.csv')
        if destination.is_file():
            sidecar=read(destination.with_suffix('.identity.json'))
            if sidecar['sha256']!=sha256(destination):
                raise ValueError('Prepared external expression changed')
            return destination, shared/'external_foundation_metadata.csv'
        source=load_matrix(spec['tpm'] if model=='bulkrnabert' else spec['counts'])
        reference_values=load_matrix(shared/'bert_tpm.csv' if model=='bulkrnabert' else shared/'expression.csv')
        if model=='bulkrnabert':
            job=next(j for j in plan['jobs'] if j.get('model')=='bulkrnabert')
            vocabulary=Path(job['kwargs']['bulkrnabert']['vocabulary_path']).read_text().splitlines()
            absent=set(vocabulary)-set(source.index)
            if absent:
                raise ValueError(f'DKFZ TPM lacks {len(absent)} measured vocabulary genes; compatible TPM export required')
            if not np.isfinite(source.loc[vocabulary,ids].to_numpy()).all():
                raise ValueError('DKFZ TPM contains missing/nonfinite vocabulary measurements; compatible TPM export required')
            # Shared measured gene universe, including the complete vocabulary.
            common=reference_values.index.intersection(source.index,sort=False)
            reference_values=reference_values.loc[common]
            source=source.loc[common]
        elif set(source.index)!=set(reference_values.index):
            raise ValueError(f'DKFZ counts differ from the reference gene universe: '
                f'{len(set(reference_values.index)-set(source.index))} missing, '
                f'{len(set(source.index)-set(reference_values.index))} extra. '
                'Compatible measured count export required; no intersection or zero fill is applied.')
        values=source.loc[reference_values.index,ids]
        if not np.isfinite(values.to_numpy()).all():
            raise ValueError('DKFZ expression contains missing/nonfinite measurements')
        pd.concat([reference_values.loc[:,reference],values],axis=1).to_csv(destination)
        fm_meta=meta.loc[all_ids].copy()
        fm_meta.to_csv(shared/'external_foundation_metadata.csv')
        atomic(destination.with_suffix('.identity.json'),dict(sha256=sha256(destination),sample_ids=all_ids))
        return destination,shared/'external_foundation_metadata.csv'

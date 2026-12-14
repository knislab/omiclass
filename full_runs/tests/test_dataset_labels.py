"""Task-label regressions with real metadata/native splits; no fitting/extraction."""
import copy
import csv
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

HOME=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(HOME),str(HOME.parent)]
import model_runner as models
from _shared.catalogue import registry,validate_schema
from _shared.common import sha256
from tools import dataset_labels as repair

AFFECTED=('als/internal','als/hiseq','ibd/internal','ibd/ibdmdb')
BASE_FINGERPRINTS=models.legacy.fingerprints


@pytest.mark.parametrize('task',list(registry()[0]['tasks']))
def test_registry_labels_classes_metadata_and_only_permitted_changes(task):
    original=models.build_plan(task,11,4)
    fixed=repair.repair_plan(original)
    assert original==models.build_plan(task,11,4)
    if fixed.get('mode')=='prediction_only':
        assert fixed==original and all(j['kind']=='prediction' for j in fixed['jobs'])
        return
    assert all(j['kwargs']['project']['cluster_column']==fixed['definition']['label'] for j in fixed['jobs'])
    assert all(j['kwargs']['project']['classes_names']==fixed['definition']['classes'] for j in fixed['jobs'])
    if task not in AFFECTED:
        assert fixed is original
        return
    assert fixed['identity']!=original['identity']
    assert fixed[repair.BASE_ID]==original['identity']
    restored=copy.deepcopy(fixed)
    restored['identity']=restored.pop(repair.BASE_ID)
    for job in restored['jobs']:
        if repair.KEY in job:
            assert job['lane']=='gpu'
            record=job.pop(repair.KEY)
            assert record['implementation_sha256']==sha256(Path(repair.__file__))
            job['kwargs']['project']['cluster_column']=record['original_column']
    assert restored==original  # All seeds, split/search/preprocessing/model settings identical.


@pytest.mark.parametrize('task',AFFECTED)
@pytest.mark.parametrize('model',('bulkformer','bulkrnabert','cellfm_1view','cellfm_20view'))
def test_original_failure_then_corrected_population_and_unchanged_native_split(task,model,tmp_path):
    from _shared.inputs import matrix_columns
    from omiclass.foundation.runner import _split
    from omiclass.utils.splits import holdout_split
    original=models.build_plan(task,11,4)
    fixed=repair.repair_plan(original)
    spec=fixed['definition']
    metadata=pd.read_csv(spec['metadata'],index_col=0,dtype=str)
    raw_to_canonical=dict(zip(map(str,spec['raw_classes']),spec['classes']))
    columns=matrix_columns(spec['expression'])
    ids=[sid for sid in spec.get('sample_order',columns) if sid in metadata.index
         and metadata.loc[sid,spec['label']] in raw_to_canonical]
    metadata=metadata.loc[ids].copy()
    metadata[spec['label']]=metadata[spec['label']].map(raw_to_canonical)
    expected_y=metadata[spec['label']].map({name:i for i,name in enumerate(spec['classes'])}).astype(int)
    # No expression values or models are needed by the real population/split guard.
    counts=pd.DataFrame(columns=ids)
    expected_y.index.name=counts.columns.name
    old_job=next(j for j in original['jobs'] if j.get('model')==model)
    old_cfg=validate_schema(old_job)
    with pytest.raises(ValueError,match='Missing classification column ighv_mut'):
        _split(counts,metadata,old_cfg)
    cpu_cfg=validate_schema(next(j for j in original['jobs'] if j['lane']=='cpu'))
    recorded=Path(original['shared'])/'split.json'
    if recorded.is_file():
        expected_split=json.loads(recorded.read_text())
    else:
        *_,expected_split=holdout_split(pd.DataFrame(index=ids),expected_y,
            method=cpu_cfg.runtime.split.method,train_ratio=cpu_cfg.runtime.split.train_ratio,
            random_state=11,hold_out_path=spec['split'].get('holdout'))
    split_path=tmp_path/'native_split.json';split_path.write_text(json.dumps(expected_split))
    new_job=next(j for j in fixed['jobs'] if j['id']==old_job['id'])
    cfg=validate_schema(new_job);cfg.foundation.split_path=split_path
    split,y,classes=_split(counts,metadata,cfg)
    assert split==expected_split
    pd.testing.assert_series_equal(y,expected_y)
    assert classes==spec['classes'] and cfg.runtime.random_state==11
    assert set(split['train_index']).isdisjoint(split['test_index'])


def test_cpu_fingerprints_preserved_and_corrected_gpu_fingerprints_are_distinct():
    original=models.build_plan('als/internal',11,4)
    fixed=repair.repair_plan(original)
    implementation={'code':'frozen'}
    before=BASE_FINGERPRINTS(original,{},implementation)
    after=repair.fingerprints(fixed,{},dict(implementation,**{repair.SOURCE:sha256(Path(repair.__file__))}),BASE_FINGERPRINTS)
    for job in original['jobs']:
        if job['lane']=='cpu': assert before[job['id']]==after[job['id']]
        else: assert before[job['id']]!=after[job['id']]
    altered=copy.deepcopy(fixed);altered['jobs'][-1]['kwargs']['project']['cluster_column']='wrong'
    with pytest.raises(ValueError,match='mismatch'):
        repair.fingerprints(altered,{},implementation,BASE_FINGERPRINTS)
    with pytest.raises(ValueError,match='mismatch'):
        repair.fingerprints(fixed,{},dict(implementation,**{repair.SOURCE:'unreviewed'}),BASE_FINGERPRINTS)


@pytest.mark.parametrize('seed',(11,61,73,80,89))
def test_existing_cll_cpu_gpu_fingerprints_unchanged(seed):
    plan=models.build_plan('cll/internal',seed,4)
    fixed=repair.repair_plan(plan)
    assert fixed is plan
    implementation={'code':'frozen'}
    assert BASE_FINGERPRINTS(plan,{},implementation)==repair.fingerprints(fixed,{},
        dict(implementation,**{repair.SOURCE:sha256(Path(repair.__file__))}),BASE_FINGERPRINTS)


def test_preflight_rejects_absent_label_before_preparation(tmp_path):
    plan=models.build_plan('als/internal',11,4)
    source=tmp_path/'wrong_metadata.csv';source.write_text('sample_id,wrong\ns1,ALS-TD\n')
    plan['definition']['metadata']=str(source)
    with pytest.raises(ValueError,match='absent from source metadata'):
        repair.repair_plan(plan)


def test_preflight_refuses_class_order_and_cpu_label_changes():
    plan=models.build_plan('als/internal',11,4)
    plan['jobs'][0]['kwargs']['project']['classes_names'].reverse()
    with pytest.raises(ValueError,match='class order'):
        repair.repair_plan(plan)
    plan=models.build_plan('als/internal',11,4)
    plan['jobs'][0]['kwargs']['project']['cluster_column']='wrong'
    with pytest.raises(ValueError,match='CPU task label mismatch'):
        repair.repair_plan(plan)


def test_context_restores_original_functions_and_guards_its_own_source():
    original=(models.build_plan,models.implementation,models.legacy.fingerprints)
    with repair.corrected_plans():
        implementation=models.implementation()
        assert implementation[repair.SOURCE]==sha256(Path(repair.__file__))
        plan=models.build_plan('als/internal',11,4)
        assert all(j['kwargs']['project']['cluster_column']=='subtype' for j in plan['jobs'])
        assert models.legacy.fingerprints(plan,{},implementation)
    assert original==(models.build_plan,models.implementation,models.legacy.fingerprints)


def test_als_cli_two_seed_preview_has_correct_labels_and_no_launch():
    result=subprocess.run([sys.executable,'-B',str(HOME/'als/internal/run_gpu.py'),
        '--seed','11','61','--task-jobs','4','--within-task-jobs','90','--cpu-budget','90',
        '--runnable-only','--dry-run','--validate-schema'],cwd='/tmp',capture_output=True,text=True,check=True,timeout=180)
    decoder=json.JSONDecoder();remaining=result.stdout;previews=[]
    while remaining.strip():
        value,end=decoder.raw_decode(remaining.lstrip());previews.append(value);remaining=remaining.lstrip()[end:]
    assert [p['seed'] for p in previews]==[11,61]
    for preview in previews:
        assert preview['schema_validation']=='passed'
        assert preview['required_experiments']==100
        for job in preview['configurations']:
            cfg=next(c['configuration'] for c in job['calls'] if c['function']=='omiclass.config.loaders.freeze_config')
            assert cfg['project']['cluster_column']=='subtype'
            assert cfg['project']['classes_names']==['ALS-Glia','ALS-Ox','ALS-TD']

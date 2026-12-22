"""Legacy reuse requires a live exact payload witness, not equal old scores."""
from pathlib import Path

import joblib
import shutil
import numpy as np
import pandas as pd
import pytest

from omiclass_runtime.io import atomic, sha256
from omiclass_runtime.recovery import prepare, legacy_functions, source_inventory
from omiclass.train.execution import Store


def fixture_archive(tmp_path):
    archive=tmp_path/'archive';source=archive/'project/omiclass'
    old=source/'omiclass/train/execution.py';old.parent.mkdir(parents=True)
    repo=Path(__file__).resolve().parents[1]
    shutil.copytree(repo/'installation/locks',source/'installation/locks')
    text=(repo/'tests/fixtures/legacy59_execution_identity.py').read_text()
    old.write_text(text)
    functions=legacy_functions(source)
    values=(pd.DataFrame(np.arange(12).reshape(4,3)),pd.Series([0,1,0,1]))
    key=joblib.hash((functions['source_identity'](),(values,)),hash_name='sha1')
    directory=archive/'project/run-storage/cll-pool-v1/cache/test/example'/key
    directory.mkdir(parents=True)
    joblib.dump(dict(score=.75),directory/'value.joblib')
    atomic(directory/'complete.json',dict(sha256=sha256(directory/'value.joblib'),source=functions['source_identity']()))
    changes=set(source_inventory(source))|set(source_inventory(repo))
    prepare(archive,tmp_path/'recovery',approved_changes=changes)
    return archive,values,directory


def test_exact_legacy_hit_new_provenance_and_changed_labels_miss(tmp_path,monkeypatch):
    archive,values,old=fixture_archive(tmp_path)
    manifest=tmp_path/'recovery/recovery.json'
    monkeypatch.setenv('OMICLASS_RECOVERY_MANIFEST',str(manifest))
    monkeypatch.setenv('OMICLASS_RECOVERY_SHA256',sha256(manifest))
    monkeypatch.setenv('OMICLASS_CACHE_ROOT',str(tmp_path/'new'))
    before={p:(p.stat().st_mtime_ns,sha256(p)) for p in old.iterdir()}
    def forbidden():pytest.fail('exact old scientific payload should be reused')
    assert Store('example').compute(values,forbidden)==dict(score=.75)
    # Once proven, the live current key and pinned witness avoid hashing the
    # same old matrix/constructor payload again, including in a fresh process.
    assert Store('example').compute(values,forbidden,legacy=forbidden)==dict(score=.75)
    assert list((tmp_path/'new').rglob('recovery.json'))
    assert not list((tmp_path/'new').rglob('complete.json'))
    changed=(values[0],1-values[1])
    assert Store('example').compute(changed,lambda:dict(score=.25))==dict(score=.25)
    assert before=={p:(p.stat().st_mtime_ns,sha256(p)) for p in old.iterdir()}


def test_preserved_payload_corruption_is_not_silently_reused(tmp_path,monkeypatch):
    _,values,old=fixture_archive(tmp_path)
    manifest=tmp_path/'recovery/recovery.json'
    monkeypatch.setenv('OMICLASS_RECOVERY_MANIFEST',str(manifest))
    monkeypatch.setenv('OMICLASS_RECOVERY_SHA256',sha256(manifest))
    monkeypatch.setenv('OMICLASS_CACHE_ROOT',str(tmp_path/'new'))
    (old/'value.joblib').write_bytes(b'corrupt synthetic fixture')
    with pytest.raises(ValueError,match='checkpoint changed'):Store('example').compute(values,lambda:None)


def test_recovery_requires_reviewed_source_changes(tmp_path):
    archive,_,_=fixture_archive(tmp_path)
    with pytest.raises(ValueError,match='Unreviewed'):prepare(archive,tmp_path/'unsafe')
    with pytest.raises(ValueError,match='outside'):prepare(archive,archive/'unsafe')


def test_verified_transfer_inventory_is_an_index_not_a_source_bypass(tmp_path,monkeypatch):
    import json
    from omiclass_runtime.recovery import cache_inventory
    archive,values,old=fixture_archive(tmp_path)
    preservation=archive/'preservation/session';preservation.mkdir(parents=True)
    rows=[dict(type='file',relative=str(p.relative_to(archive/'project')),sha256=sha256(p)) for p in old.iterdir()]
    atomic(preservation/'source_sha256_inventory.json',dict(rows=rows))
    atomic(preservation/'destination_verification.json',dict(ok=True))
    index=dict(cache_inventory(archive,archive/'project/run-storage/cll-pool-v1',archive/'project/omiclass'))
    assert len(index)==1 and 'inventory_sha256' in next(iter(index.values()))
    # A correctly checksummed inventory/marker with a different source still
    # cannot authorize adoption under the current reconstructed library identity.
    marker=old/'complete.json';doc=json.loads(marker.read_text());doc['source']='other-source';atomic(marker,doc)
    rows=[dict(type='file',relative=str(p.relative_to(archive/'project')),sha256=sha256(p)) for p in old.iterdir()]
    atomic(preservation/'source_sha256_inventory.json',dict(rows=rows))
    repo=Path(__file__).resolve().parents[1]
    prepare(archive,tmp_path/'fast',approved_changes=set(source_inventory(repo))|set(source_inventory(archive/'project/omiclass')))
    manifest=tmp_path/'fast/recovery.json'
    monkeypatch.setenv('OMICLASS_RECOVERY_MANIFEST',str(manifest));monkeypatch.setenv('OMICLASS_RECOVERY_SHA256',sha256(manifest))
    monkeypatch.setenv('OMICLASS_CACHE_ROOT',str(tmp_path/'new'))
    with pytest.raises(ValueError,match='source/payload binding'):Store('example').compute(values,lambda:None)


def test_relocated_transitive_artifacts_remain_checksum_verified(tmp_path,monkeypatch):
    from omiclass_runtime.io import read
    from omiclass.utils.artifacts import get
    archive,_,_=fixture_archive(tmp_path)
    manifest=tmp_path/'recovery/recovery.json';doc=read(manifest)
    run=archive/'project/run-storage/cll-pool-v1'
    artifact=run/'artifacts/reference.joblib';artifact.parent.mkdir()
    joblib.dump({'fitted':np.array([1.,2.])},artifact)
    doc['path_roots']={'/original/run':str(run)};atomic(manifest,doc)
    monkeypatch.setenv('OMICLASS_RECOVERY_MANIFEST',str(manifest))
    monkeypatch.setenv('OMICLASS_RECOVERY_SHA256',sha256(manifest))
    handle=dict(format='omiclass-artifact-v1',path='/original/run/artifacts/reference.joblib',sha256=sha256(artifact))
    np.testing.assert_array_equal(get(handle,pin=False)['fitted'],[1,2])
    artifact.write_bytes(b'corrupt synthetic dependency')
    with pytest.raises(ValueError,match='checksum changed'):get(handle,pin=False)

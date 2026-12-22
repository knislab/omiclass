"""Git-backed historical proof needs only the updated active checkout."""
import hashlib
import json
from pathlib import Path
import subprocess

import joblib
import pytest

from test_stage_adoption import case
from omiclass_runtime.io import atomic,identity,read,sha256
from omiclass_runtime.recovery import GitSource,legacy_functions,source_inventory
from omiclass_runtime.stage_adoption import prepare,preview

REPO=Path(__file__).resolve().parents[1]
OLD='59e56120f701a892997ca2ab7800ac65d35eea04'


@pytest.fixture
def historical():
    check=subprocess.run(['git','-C',str(REPO),'cat-file','-e',OLD+'^{commit}'],capture_output=True)
    if check.returncode:pytest.skip('Historical Git fixture is not in this clone')
    return GitSource(REPO,OLD)


def git_case(case,historical):
    from omiclass_runtime.provenance import source_inventory as runtime_inventory
    before={p:hashlib.sha256(historical.read(p)).hexdigest()
            for p in runtime_inventory(REPO) if p in historical.entries}
    old=read(case['original']);old['config']['source_root']=str(REPO)
    old['source_manifest']=before;old['identity']=identity({k:v for k,v in old.items() if k!='identity'})
    atomic(case['original'],old)
    state=read(case['state']);state['source_identity']=identity(before);atomic(case['state'],state)
    case['project']=REPO.parent  # Original and active source point at this same checkout.
    case['approved'] |= set(before)
    return case


def publish(case,**kwargs):
    return prepare(case['target'],case['original'],case['project'],case['destination'],
                   source_commit=OLD,execute=True,approved_changes=case['approved'],**kwargs)


def test_git_source_verifies_recorded_bytes_and_live_resource_paths(historical,tmp_path):
    expected={'omiclass/train/execution.py':hashlib.sha256(historical.read('omiclass/train/execution.py')).hexdigest()}
    historical.verify(expected)
    with pytest.raises(ValueError,match='checksum'):historical.verify({next(iter(expected)):'0'*64})
    asset=tmp_path/'annotation.csv';asset.write_text('live resource')
    scientific=legacy_functions(historical)['scientific']
    assert scientific({'annotation_path':str(asset)})['annotation_path']['sha256']==sha256(asset)
    asset.write_text('changed live resource')
    assert scientific({'annotation_path':str(asset)})['annotation_path']['sha256']==sha256(asset)


def test_git_adoption_never_reads_historical_source_files(case,historical,monkeypatch):
    case=git_case(case,historical)
    from omiclass_runtime.stage_adoption import Verifier
    original=Verifier.pin
    def checked(self,path,*args,**kwargs):
        assert not Path(path).is_relative_to(REPO), 'Historical proof must not pin active files as old source'
        return original(self,path,*args,**kwargs)
    monkeypatch.setattr(Verifier,'pin',checked)
    result=publish(case)
    assert result['historical_source']['commit']==OLD and result['verified_historical_completions']==1
    graph=read(result['manifest']);assert preview(graph)['remaining_stages']==0
    cache=read(case['destination']/'cache/recovery.json')
    assert cache['historical_git']['commit']==OLD
    assert cache['original_source']==source_inventory(historical)
    assert read(case['state'])['source_identity']==identity(read(case['original'])['source_manifest'])


@pytest.mark.parametrize('commit',['f'*40,'b40130e'])
def test_missing_or_incompatible_commit_never_publishes(case,historical,commit):
    case=git_case(case,historical)
    with pytest.raises(ValueError):
        prepare(case['target'],case['original'],case['project'],case['destination'],
                source_commit=commit,execute=True,approved_changes=case['approved'])
    assert not case['destination'].exists()


def test_corrupt_git_blob_is_rejected_before_publication(historical,monkeypatch):
    original=GitSource._git
    def corrupted(self,*args,**kwargs):
        data=original(self,*args,**kwargs)
        if args==('cat-file','--batch'):
            start=data.index(b'\n')+1
            data=data[:start]+bytes([data[start]^1])+data[start+1:]
        return data
    monkeypatch.setattr(GitSource,'_git',corrupted)
    with pytest.raises(ValueError,match='blob checksum'):GitSource(REPO,OLD)


def test_missing_git_object_after_publication_prevents_submission(case,historical,monkeypatch):
    case=git_case(case,historical);graph=read(publish(case)['manifest'])
    preview(graph)  # Cache the session first; submission must reverify objects.
    original=GitSource._git
    def missing(self,*args,**kwargs):
        if args==('cat-file','--batch'):raise ValueError('Historical Git object unavailable')
        return original(self,*args,**kwargs)
    monkeypatch.setattr(GitSource,'_git',missing)
    from omiclass_runtime.pool_slurm import submit
    with pytest.raises(ValueError,match='Git object unavailable'):
        submit(graph,execute=True,runner=lambda *a,**kw:pytest.fail('scheduler must not be called'))


def test_exact_legacy_cache_hit_uses_git_not_the_updated_tree(tmp_path,monkeypatch,historical):
    for key in ('OMICLASS_EXECUTION_COMPATIBILITY','OMICLASS_RECOVERY_MANIFEST','OMICLASS_RECOVERY_SHA256'):
        monkeypatch.delenv(key,raising=False)
    from omiclass_runtime.recovery import prepare as cache_prepare
    from omiclass.train.execution import Store
    value=([1,2,3],['a','b','c'])
    old_identity=legacy_functions(historical)['source_identity']()
    old_key=joblib.hash((old_identity,(value,)),hash_name='sha1')
    archive=tmp_path/'archive';run=archive/'project/run'
    entry=run/'cache'/'example'/old_key;entry.mkdir(parents=True)
    joblib.dump({'score':.75},entry/'value.joblib')
    atomic(entry/'complete.json',dict(source=old_identity,sha256=sha256(entry/'value.joblib')))
    destination=tmp_path/'provenance'
    cache_prepare(archive,destination,source_root=REPO,run_root=run,
        historical_git=historical.descriptor(),approved_changes=set(source_inventory(historical))|set(source_inventory(REPO)))
    manifest=destination/'recovery.json'
    monkeypatch.setenv('OMICLASS_RECOVERY_MANIFEST',str(manifest));monkeypatch.setenv('OMICLASS_RECOVERY_SHA256',sha256(manifest))
    monkeypatch.setenv('OMICLASS_CACHE_ROOT',str(tmp_path/'new-cache'))
    assert Store('example').compute(value,lambda:pytest.fail('verified old value must not be refitted'))=={'score':.75}
    assert not list((tmp_path/'new-cache').rglob('value.joblib'))

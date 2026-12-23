"""Terminal Slurm evidence may reconcile stale reports, never live owners."""
import fcntl
import os
import pwd
import resource
import subprocess
from types import SimpleNamespace

import pytest

from test_scheduler_scaling import producer,PRODUCER
from omiclass_runtime.io import atomic,identity,read,sha256
from omiclass_runtime.pool_queue import allocation_name,directory
from omiclass_runtime.pool_continuation import prepare


@pytest.fixture
def cancelled(producer):
    graph=producer['graph'];pool=directory(graph);user=pwd.getpwuid(os.getuid()).pw_name
    name=allocation_name(graph,'cpu');jobs=[str(i) for i in range(101,106)]
    submission=pool/'submissions/submission-old/submission.json'
    atomic(submission,dict(graph_identity=graph['identity'],jobs=[dict(job_id=j,pool='cpu') for j in jobs]))
    paths=[submission]
    (pool/'admission.lock').touch()
    for job in jobs[:2]:
        path=pool/'allocations'/job/'status.json'
        atomic(path,dict(status='running',allocation_id=job,pool='cpu',running=['unfinished']))
        paths.append(path)
    budget=pool/'budget-original.json';atomic(budget,{'101:0':dict(status='reserved',charged_seconds=172200)})
    paths.append(budget)
    lines=[f'{j}|{name}|{user}|CANCELLED by 123|0:9|900|2026-12-23T12:00:00|' for j in jobs]
    lines.append('101.batch|batch||CANCELLED|0:9|900|2026-12-23T12:00:00|')
    return dict(producer,lines=lines,name=name,user=user,jobs=jobs,
        before={str(p):sha256(p) for p in paths},pool=pool)


def runner(case,*,queue='',fail=False,second_queue=''):
    calls=[]
    def run(command,**kwargs):
        calls.append(command)
        if fail:raise subprocess.CalledProcessError(1,command)
        if command[0]=='squeue':
            count=sum(c[0]=='squeue' for c in calls)
            return SimpleNamespace(stdout=second_queue if count>1 else queue)
        assert command[0]=='sacct'
        return SimpleNamespace(stdout='\n'.join(case['lines'])+'\n')
    return run,calls


def test_cancelled_reports_reconciled_without_rewriting_history_or_accounting(cancelled):
    run,calls=runner(cancelled)
    result=prepare(cancelled['manifest'],cancelled['destination'],source_commit=PRODUCER,execute=True,runner=run)
    assert result['reconciled_allocations']==2 and result['verified_completed']==1
    assert all(sha256(p)==digest for p,digest in cancelled['before'].items())
    graph=read(result['manifest']);doc=read(graph['config']['continuation']['manifest'])
    evidence=doc['terminal_reconciliation']
    assert len(evidence['queue_checks'])==2 and len(evidence['accounting'])==6
    assert all(row['state']=='CANCELLED' for row in evidence['accounting'])
    assert [c[0] for c in calls]==['squeue','sacct','squeue']


@pytest.mark.parametrize('problem',['queue','late_queue','running','step_running','missing','owner','name','unavailable','requeued','ambiguous'])
def test_incomplete_or_active_scheduler_evidence_never_publishes(cancelled,problem):
    queue=late=''
    if problem=='queue':queue=f"101|{cancelled['name']}|{cancelled['user']}\n"
    if problem=='late_queue':late=f"999|{cancelled['name']}|{cancelled['user']}\n"
    if problem=='running':cancelled['lines'][0]=cancelled['lines'][0].replace('CANCELLED by 123','RUNNING')
    if problem=='step_running':cancelled['lines'][-1]=cancelled['lines'][-1].replace('CANCELLED','RUNNING')
    if problem=='missing':cancelled['lines'].pop(0)
    if problem=='owner':cancelled['lines'][0]=cancelled['lines'][0].replace('|'+cancelled['user']+'|','|another-user|')
    if problem=='name':cancelled['lines'][0]=cancelled['lines'][0].replace(cancelled['name'],'unrelated-job')
    if problem=='requeued':cancelled['lines'][0]=cancelled['lines'][0].replace('CANCELLED by 123','REQUEUED')
    if problem=='ambiguous':cancelled['lines'].append(cancelled['lines'][0].replace('CANCELLED by 123','RUNNING'))
    run,_=runner(cancelled,queue=queue,second_queue=late,fail=problem=='unavailable')
    with pytest.raises(ValueError):
        prepare(cancelled['manifest'],cancelled['destination'],source_commit=PRODUCER,execute=True,runner=run)
    assert not cancelled['destination'].exists()
    assert all(sha256(p)==digest for p,digest in cancelled['before'].items())


def test_live_worker_lock_vetoes_terminal_accounting(cancelled):
    path=cancelled['pool']/'claims'/('owner.lock');path.parent.mkdir()
    run,calls=runner(cancelled)
    with path.open('a+b') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with pytest.raises(ValueError,match='Active scheduler/worker'):
            prepare(cancelled['manifest'],cancelled['destination'],source_commit=PRODUCER,execute=True,runner=run)
    assert not calls and not cancelled['destination'].exists()


def test_many_claim_locks_need_no_high_descriptor_limit(producer):
    pool=directory(producer['graph']);claims=pool/'claims';claims.mkdir(parents=True)
    (pool/'admission.lock').touch()
    for number in range(300):(claims/(str(number)+'.lock')).touch()
    original=resource.getrlimit(resource.RLIMIT_NOFILE)
    limit=min(original[0],max(64,len(os.listdir('/proc/self/fd'))+24))
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE,(limit,original[1]))
        result=prepare(producer['manifest'],producer['destination'],source_commit=PRODUCER)
        assert result['valid'] and result['verified_completed']==1
    finally:resource.setrlimit(resource.RLIMIT_NOFILE,original)


def test_successor_reconciles_stale_reports_from_parent_submission(producer):
    from omiclass_runtime.pool_continuation import _terminal_reports
    result=prepare(producer['manifest'],producer['destination'],source_commit=PRODUCER,execute=True)
    graph=read(result['manifest']);pool=directory(graph)
    atomic(pool/'submissions/submission-parent/submission.json',dict(graph_identity=producer['graph']['identity'],
        manifest=str(producer['manifest']),jobs=[dict(job_id='101',pool='cpu')]))
    status=pool/'allocations/parent/status.json'
    atomic(status,dict(status='running',pool='cpu',allocation_id='101'))
    user=pwd.getpwuid(os.getuid()).pw_name;name=allocation_name(graph,'cpu')
    def query(command,**kwargs):
        return SimpleNamespace(stdout='' if command[0]=='squeue' else
            f'101|{name}|{user}|CANCELLED|0:9|900|2026-12-23T12:00:00|\n')
    proof,jobs,_=_terminal_reports(graph,[status],query)
    assert jobs=={'101':'cpu'} and proof['reports'][0]['job_id']=='101'

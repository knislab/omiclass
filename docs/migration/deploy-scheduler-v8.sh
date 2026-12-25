#!/usr/bin/env bash
# Login-node deployment; paid resubmission occurs only after verified continuation.
(
set -Eeuo pipefail
umask 077
ROOT=/private/knisbacher-lab/omiclass-benchmark
RELEASE=${OMICLASS_DEPLOY_COMMIT:?Set OMICLASS_DEPLOY_COMMIT to the approved full commit hash}
[[ "$RELEASE" =~ ^[0-9a-f]{40}$ ]] || { echo "ERROR: Expected a full commit hash."; exit 1; }
D="$ROOT/logs/deploy-scheduler-v8-${RELEASE:0:12}"
PY=/home/ls/katzm/omiclass_project/envs/omiclass-native/bin/python
[[ -z ${SLURM_JOB_ID:-} ]] || { echo 'ERROR: Run on a login node, outside Slurm.'; exit 1; }
[[ -x "$PY" && -d "$ROOT/intermediates/scheduler-v7" ]] || { echo 'ERROR: Interpreter or scheduler-v7 plan missing.'; exit 1; }
for c in tmux flock git squeue sacct scancel; do command -v "$c" >/dev/null || { echo "ERROR: Missing command: $c"; exit 1; }; done
mkdir -p "$D"
exec 9>"$D/launch.lock"
flock -n 9 || { echo "Another deployment launcher is active. Logs: $D/deploy.log"; exit 1; }
if flock -n -E 99 "$D/deploy.lock" true; then
  cat > "$D/deploy.py" <<'OMICLASS_DEPLOY_PY'
import collections, fcntl, hashlib, json, os, pathlib, pwd, shlex, shutil, signal, subprocess, sys, time, traceback, resource
P=pathlib.Path
ROOT=P('/private/knisbacher-lab/omiclass-benchmark')
REPO=P('/home/ls/katzm/omiclass_project/omiclass')
PY=REPO.parent/'envs/omiclass-native/bin/python'
TARGET=os.environ['OMICLASS_DEPLOY_COMMIT']
D=ROOT/('logs/deploy-scheduler-v8-'+TARGET[:12])
SOURCE='3c5b24df696091ce791343fe36cb4d2e91e650b6'
PREVIOUS=ROOT/('logs/deploy-scheduler-v7-'+SOURCE[:12])
OLD=ROOT/'intermediates/scheduler-v7/continued.plan.json'
if (PREVIOUS/'active-manifest.json').is_file():
    prior=json.loads((PREVIOUS/'active-manifest.json').read_text())
    if prior.get('commit')!=SOURCE:raise RuntimeError('Unexpected previous deployment commit')
    OLD=P(prior['manifest'])
if not OLD.resolve().is_relative_to((ROOT/'intermediates/scheduler-v7').resolve()):raise RuntimeError('Previous manifest escapes scheduler-v7')
SESSION='omiclass-benchmark'
USER=pwd.getpwuid(os.getuid()).pw_name
J=D/'journal.json'
def need(ok,msg):
    if not ok: raise RuntimeError(msg)
def load(p): return json.loads(P(p).read_text())
def digest(p): return hashlib.sha256(P(p).read_bytes()).hexdigest()
def ident(x): return hashlib.sha256(json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()
def save(p,x):
    p=P(p); q=p.with_name(p.name+'.pending');q.write_text(json.dumps(x,indent=2)+'\n');os.replace(q,p)
def say(s): print(time.strftime('%F %T')+' '+s,flush=True)
def run(a,timeout=120,env=None):
    a=list(map(str,a));end=time.monotonic()+timeout
    with subprocess.Popen(a,cwd=REPO,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True) as p:
        while True:
            try:out,err=p.communicate(timeout=min(60,max(.1,end-time.monotonic())));break
            except subprocess.TimeoutExpired:
                if time.monotonic()>=end:
                    os.killpg(p.pid,signal.SIGTERM)
                    try:p.communicate(timeout=15)
                    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.communicate()
                    raise RuntimeError('Bounded command timed out: '+shlex.join(a))
                say('Still working: '+shlex.join(a[:5]))
        if p.returncode:raise RuntimeError(f'Command failed ({p.returncode}): {shlex.join(a)}\n{err[-6000:]}\n{out[-2000:]}')
        return out

def execute_cleanup(arguments):
    # Retry the whole verified transaction with its identical immutable plan;
    # never retry an ambiguous unlink/publication without revalidation.
    deadline=time.monotonic()+10800
    for attempt in range(1,5):
        try:return json.loads(run(arguments,timeout=max(1,deadline-time.monotonic()),env=environment()))
        except RuntimeError as error:
            if 'Stale file handle' not in str(error) or attempt==4 or time.monotonic()+30*attempt>=deadline:raise
            say('NFS ESTALE during cleanup; revalidating the same saved plan before continuation')
            time.sleep(30*attempt)

def graph(p):
    g=load(p);need(g['identity']==ident({k:v for k,v in g.items() if k!='identity'}),'Plan identity mismatch: '+str(p));return g
G=graph(OLD);C=G['config'];POOLS=C['pool']['pools'];POOL=P(C['roots']['intermediates'])/C['run_tag']/'pool'
EXEC=load(C['continuation']['manifest'])['execution_identity']
NAMES={'omiclass-'+EXEC[:12]+'-'+n:n for n in POOLS}

def queue():
    rows=[]
    for line in run(['squeue','--noheader','--user='+USER,'--format=%A|%j|%T']).splitlines():
        a=line.strip().split('|');need(len(a)==3,'Unreadable squeue response')
        if a[1] in NAMES: rows.append(dict(job=a[0],name=a[1],state=a[2],pool=NAMES[a[1]]))
        elif a[1].startswith('omiclass-'): raise RuntimeError('Unrelated Omiclass allocation is active; shared-code refresh requires separate review: '+line)
    count=collections.Counter(r['pool'] for r in rows)
    need(all(n<=POOLS[p].get('allocations',1) for p,n in count.items()),'Duplicate benchmark allocations detected; refusing to proceed')
    return rows

def starttime(pid):
    try:return P(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]
    except (OSError,IndexError):return None

def watchers():
    found=[]
    for p in P('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            if p.stat().st_uid!=os.getuid():continue
            a=p.joinpath('cmdline').read_bytes().decode().split('\0')
            if 'pool-watch' not in a or 'omiclass_runtime' not in a:continue
            m=P(a[a.index('--manifest')+1]).resolve()
            if m==OLD.resolve() or (J.exists() and m==P(load(J).get('manifest',OLD)).resolve()):
                found.append((int(p.name),starttime(p.name),m))
            else: raise RuntimeError('Another Omiclass supervisor uses this account; refusing a shared-environment refresh: '+str(m))
        except (FileNotFoundError,ProcessLookupError):continue
    return found

def tmux_owned(pid):
    panes=run(['tmux','list-panes','-a','-F','#{session_name}|#{pane_pid}']).splitlines()
    ancestors=set()
    while pid>1:
        ancestors.add(pid);pid=int(P(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[1])
    return any(line.split('|')[0]==SESSION and int(line.split('|')[1]) in ancestors for line in panes)

def free_lock(p):
    if not P(p).exists():return True
    with P(p).open('rb') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);return True
        except BlockingIOError:return False

def completed(g):
    answer={};counts=collections.Counter();keys={ident(n['id']):n['id'] for n in g['nodes']}
    root=P(g['config']['roots']['results'])/'.execution'/g['config']['run_tag']
    for p in root.glob('*/state.json'):
        key=keys.get(p.parent.name)
        if key is None:continue
        r=load(p);counts[r.get('status','unknown')]+=1
        if r.get('status')=='complete':answer[key]=digest(p)
    return dict(completed=answer,counts=dict(counts))

def protected():
    paths=list(POOL.glob('budget-*.json'))+list((POOL/'claims').glob('*.json'))
    paths+=list((P(C['roots']['artifacts'])/'fsva-retirements-v1').rglob('*.json'))
    return {str(p):digest(p) for p in paths}

# Fresh isolated subprocesses see the installed package, never cached pre-refresh imports.
PROBE=r'''
import hashlib,json,os,pathlib,shutil,sys,sysconfig
from omiclass_runtime.cli import checked_graph
from omiclass_runtime.pool_continuation import certificate,guard,_guard
from omiclass_runtime.provenance import source_inventory,runtime_identity
from omiclass_runtime.recovery import GitSource
from omiclass_runtime.pool_index import scope
from omiclass_runtime.pool_supervisor import state
from omiclass_runtime.pool_slurm import preview
from omiclass_runtime.allocation_budget import Budget
from omiclass_runtime.io import read
from omiclass_runtime.pool_queue import cancel_path
p,mode,repo,work,source,live=sys.argv[1:];g=checked_graph(pathlib.Path(p));c=g['config'];doc=certificate(g)
assert sys.version_info[:2]==(3,10),'Wrong Python'
assert pathlib.Path(c['commands']['python']).resolve()==pathlib.Path(sys.executable).resolve(),'CPU interpreter differs'
assert pathlib.Path(c['bert_python']).resolve()==pathlib.Path(sys.executable).resolve(),'BERT interpreter differs'
assert runtime_identity(c)==doc['runtime'],'Dependency runtime changed'
assert shutil.which(c.get('rscript','Rscript'),path=str(pathlib.Path(sys.prefix)/'bin')+os.pathsep+os.environ.get('PATH','')),'Rscript missing'
assert pathlib.Path(c.get('r_library') or pathlib.Path(sys.prefix)/'lib/R/library').is_dir(),'R library missing'
installed=read(pathlib.Path(work)/'framework-sources.json');site=pathlib.Path(sysconfig.get_path('purelib'))
for name,sha in installed.items():
    assert hashlib.sha256((site/name).read_bytes()).hexdigest()==sha,'Installed framework file differs: '+name
if mode=='before':
    GitSource(repo,source).verify(g['source_manifest']);_guard(g,installed=False,verify_files=False)
    for name,sha in installed.items():
        if name in g['source_manifest']:assert sha==g['source_manifest'][name],'Installed source differs from scheduler-v7: '+name
    print(json.dumps(dict(runtime=doc['runtime'],installed_files=len(installed))))
else:
    from omiclass_runtime.benchmark_selection import restrict,EXCLUDED,is_fsva
    from omiclass_runtime.pool_supervisor import storage_admission
    doc=certificate(g)
    producer=checked_graph(pathlib.Path(doc['producer_plan']['path']))
    expected,selection=restrict(producer,exclude_fsva=True)
    assert len(g['nodes'])==21840,'Unexpected reduced stage count'
    assert len(selection['fsva_excluded_stage_ids'])==240 and not selection['replaced_comparisons'],'Unexpected benchmark exclusion counts'
    assert g['nodes']==expected['nodes'],'Unexpected retained scientific DAG changes'
    assert doc['benchmark_selection']==selection,'Benchmark selection certificate differs'
    assert not any(is_fsva(n) or n['stage']=='classify' and n['key'] in EXCLUDED or (n.get('source_job') or {}).get('id') in EXCLUDED for n in g['nodes']),'Excluded expression work remains scheduled'
    for name,sha in installed.items():assert hashlib.sha256((pathlib.Path(repo)/name).read_bytes()).hexdigest()==sha,'Refresh differs from checkout: '+name
    guard(g,full=False)
    assert not cancel_path(g).exists(),'Cancellation marker present; do not clear it with --resume'
    with scope(g):
        s=state(g);v=preview(g);admission=storage_admission(g,s['ready_pools'],s['terminal'])
    assert not v['uncovered'],'Uncovered stages in submission preview'
    budgets={}
    for name in c['pool']['pools']:
        b=Budget(g,name,'preview');r=read(b.path) if b.path.exists() else {}
        used=sum(x['charged_seconds'] for x in r.values())
        budgets[name]=dict(cycles_used=len(r),cycles_limit=b.cycles,charged_seconds=used,limit_seconds=b.maximum,next_allocation_seconds=b.wall,admissible=len(r)<b.cycles and used+b.wall<=b.maximum)
    assert s['useful']==0 or live=='1' or any(budgets[n]['admissible'] and admission.get(n,{}).get('admissible') for n in s['ready_pools']),'No ready work fits storage and existing allocation budgets: '+json.dumps(dict(storage=admission,budgets=budgets))
    print(json.dumps(dict(frontier=s,preview=v,budgets=budgets,storage_admission=admission)))
'''

def descriptor_limit():
    _,hard=resource.getrlimit(resource.RLIMIT_NOFILE)
    limit=524288 if hard==resource.RLIM_INFINITY else min(524288,hard)
    need(limit>=8192,'tmux server hard file-descriptor limit is too low')
    resource.setrlimit(resource.RLIMIT_NOFILE,(limit,hard));say('File-descriptor limit: '+str(limit))

def environment():
    e=dict(os.environ)
    if (D/'runtime-environment.json').exists():
        record=load(D/'runtime-environment.json')
        for k in list(e):
            if managed(k):e.pop(k,None)
        e.update(record)
    return e

def managed(k):
    return k.startswith(('LC_','OMP_','MKL_','OPENBLAS_','PYTHON')) or k in {
        'PATH','TZ','LANG','LANGUAGE','R_HOME','R_LIBS','R_LIBS_USER','R_LIBS_SITE','R_ENVIRON_USER','R_PROFILE_USER',
        'LD_LIBRARY_PATH','LD_PRELOAD','PYTHONHASHSEED','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS',
        'CUBLAS_WORKSPACE_CONFIG','TF_DETERMINISTIC_OPS','XLA_FLAGS','XLA_PYTHON_CLIENT_PREALLOCATE',
        'OMICLASS_NATIVE_CONFIG','OMICLASS_MEMORY_CACHE_MB','OMICLASS_MODELS_ROOT','OMICLASS_BULKRNABERT_BASE_PYTHON','OMICLASS_BULKRNABERT_PYTHON'}

def probe(plan,mode,work):
    return json.loads(run([PY,'-I','-B','-c',PROBE,plan,mode,REPO,work,SOURCE,'1' if mode=='after' and queue() else '0'],timeout=1800,env=environment()))

def watch():
    descriptor_limit()
    # Separate wrapper lock covers restart backoff; the framework holds its own supervisor lock.
    with (D/'watcher.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state=load(J);plan=state['manifest'];env=environment()
        for attempt in range(1,5):
            if (D/'STOP').exists():say('STOP marker present; no supervisor started');return
            out=D/f'watch-{time.time_ns()}.json';err=out.with_suffix('.stderr')
            with out.open('w') as o,err.open('w') as e:
                child=subprocess.Popen([str(PY),'-I','-B','-m','omiclass_runtime','pool-watch','--manifest',plan,'--execute','--interval','120','--timeout','2592000'],cwd=REPO,env=env,stdout=o,stderr=e)
                save(D/'watcher.json',dict(pid=child.pid,start=starttime(child.pid),manifest=plan,output=str(out),errors=str(err)))
                while child.poll() is None:
                    if (D/'STOP').exists():
                        child.send_signal(signal.SIGINT)
                        try:child.wait(timeout=180)
                        except subprocess.TimeoutExpired:child.terminate();child.wait(timeout=60)
                        return
                    time.sleep(2)
            text=err.read_text(errors='replace');say(f'Supervisor exit {child.returncode}; details {err}')
            if child.returncode==0:
                result=load(out);save(D/'supervisor-result.json',result)
                say('Supervisor stopped: '+result.get('status','unknown'));return
            # Only bounded control-plane ESTALE recovery. Integrity/configuration errors stop.
            if 'Stale file handle' not in text or attempt==4:raise RuntimeError(text[-6000:])
            time.sleep(30*attempt)

def stop_previous(ws):
    # Disable the supported wrapper before signalling its child; no retry can
    # restart an old supervisor while allocations are draining.
    if PREVIOUS.is_dir():
        prior=load(PREVIOUS/'journal.json')
        need(P(prior.get('manifest','/')).resolve()==OLD.resolve(),'Previous wrapper belongs to another manifest')
        (PREVIOUS/'STOP').touch(exist_ok=True)
    for pid,stamp,_ in ws:
        if starttime(pid)==stamp:os.kill(pid,signal.SIGINT)
    deadline=time.monotonic()+360
    while (watchers() or not free_lock(PREVIOUS/'watcher.lock')) and time.monotonic()<deadline:time.sleep(2)
    need(not watchers() and free_lock(PREVIOUS/'watcher.lock'),'Supervisor did not stop; no code changed and no force-kill performed')

def deploy():
    descriptor_limit()
    os.environ['GIT_TERMINAL_PROMPT']='0'
    need(not os.environ.get('SLURM_JOB_ID'),'Run this on a login node, outside Slurm')
    need(len(G['nodes'])==22080 and set(G['seeds'])=={11,61,73,80,89},'Unexpected benchmark graph/seeds')
    distribution=collections.Counter()
    for pool in POOLS.values():
        a=pool['allocation'];distribution[a['partition']]+=pool.get('allocations',1)
        need((pool['kind']=='gpu' and a.get('gpus')==1) or (pool['kind']=='cpu' and a.get('exclusive')),'Unexpected CPU exclusivity/GPU count')
    need(distribution=={'cpu512G-48h':2,'cpu192G-48h':3,'L4-12h':2},'Unexpected approved allocation distribution')
    for name in ('results','intermediates','artifacts','cache','checkpoints','logs'):
        need(P(C['roots'][name]).resolve().is_relative_to(ROOT.resolve()),'Durable output root lies outside this benchmark: '+name)
        need(P(C['roots'][name]).stat().st_dev==ROOT.stat().st_dev,'Durable roots span multiple filesystems; storage accounting needs review: '+name)
    need(not any(n['task'] in {'cll/internal','cll/dkfz'} or n.get('key')=='expression__none__omiclass' or (n.get('job') or {}).get('id')=='expression__none__omiclass' or (n.get('source_job') or {}).get('id')=='expression__none__omiclass' for n in G['nodes']),'Unexpected CLL/full-expression Omiclass stage')
    need(P(C['source_root']).resolve()==REPO.resolve() and C.get('runtime','local')=='local','Unexpected checkout/runtime')
    need(C['pool']['storage'].get('admission')=='filesystem' and C['pool']['storage'].get('minimum_free_gib',0)>=100,'Filesystem storage safety margin is not configured')
    need(shutil.disk_usage(ROOT).free>1024**3,'Need at least 1 GiB of metadata headroom for verified cleanup; job admission retains 100 GiB')
    need(not (POOL/('cancel-'+EXEC+'.json')).exists(),'Cancellation marker exists; refusing to reset failures')
    need(not run(['git','status','--porcelain','--untracked-files=no']).strip(),'Tracked checkout changes; preserve and review them first')
    head=run(['git','rev-parse','HEAD']).strip();source=run(['git','rev-parse',SOURCE+'^{commit}']).strip()
    need(head in {source,TARGET},'Unexpected current Git commit: '+head)
    work=REPO.parent/'envs/.omiclass-native-install';install=load(work/'installation.json')
    need({'conda','pip'}<=set(install['completed']),'Original dependency installation is incomplete; refusing environment rebuild')
    prefix=install['prefix'];need(P(prefix).resolve()==PY.parent.parent.resolve(),'Installer prefix mismatch')
    for name,sha in install['specification'].items():need(digest(REPO/name)==sha,'Installer dependency specification changed: '+name)
    if head!=TARGET:
        say('Fetching and verifying the release before interrupting paid allocations')
        run(['git','fetch','--no-tags','origin','public-release'],timeout=300)
        run(['git','merge-base','--is-ancestor',TARGET,'FETCH_HEAD'])
    s=load(J) if J.exists() else {}
    if not s.get('verified'):
        if not s.get('drained'):
            need(head==source,'Target checkout already present without a recorded completed drain; review before changing a live environment')
            ws=watchers();need(len(ws)<=1,'More than one supervisor found')
            need(all(p==OLD.resolve() for _,_,p in ws),'An unexpected successor supervisor is active before verification')
            need(ws or free_lock(POOL/('supervisor-'+EXEC+'.lock')),'Supervisor is owned by an unidentified process')
            need(ws or (D/'runtime-environment.json').exists() or (PREVIOUS/'runtime-environment.json').exists(),'Old supervisor environment unavailable; cannot safely reconstruct locale/R environment')
            if ws:
                # Confirm ownership by the named tmux session, not by a broad process-name match.
                need(tmux_owned(ws[0][0]),'Supervisor is not owned by the expected tmux session')
                raw=P(f'/proc/{ws[0][0]}/environ').read_bytes().split(b'\0')
                env={k:v for x in raw if b'=' in x for k,v in [x.decode().split('=',1)] if managed(k)}
                save(D/'runtime-environment.json',env)
            elif (PREVIOUS/'runtime-environment.json').exists():
                save(D/'runtime-environment.json',load(PREVIOUS/'runtime-environment.json'))
            save(D/'installation-before.json',probe(OLD,'before',work))
            save(D/'supervisor-before.json',[dict(pid=pid,start=stamp,manifest=str(path)) for pid,stamp,path in ws])
            initial=completed(G);save(D/'before-drain.json',initial);save(D/'before-slurm.json',queue())
            say(f"Captured {len(initial['completed'])} completed stages; draining only this benchmark")
            # Read accounting/log evidence before the controlled interruption.
            ids=set()
            for p in (POOL/'submissions').glob('submission-*/submission.json'):
                for row in load(p).get('jobs',[]):ids.add(str(row['job_id']))
            if ids:
                (D/'allocation-accounting-before.txt').write_text(run(['sacct','--duplicates','--jobs='+','.join(sorted(ids)),'--format=JobIDRaw,JobName%55,NodeList,State%30,ExitCode,Elapsed,TotalCPU,MaxRSS,Reason%80'],timeout=120))
            recent=sorted((POOL/'allocations').glob('*/status.json'),key=lambda p:p.stat().st_mtime)[-70:]
            save(D/'recent-allocation-status.json',{str(p):load(p) for p in recent})
            for p in recent[-15:]:
                row=load(p)
                if row.get('status')=='failed':say('Recent allocation failure '+str(row.get('allocation_id'))+': '+str(row.get('reason','see accounting/log evidence')))
            logs=sorted((POOL/'submissions').glob('submission-*/*.log'),key=lambda p:p.stat().st_mtime)[-50:]
            with (D/'recent-allocation-log-tails.txt').open('w') as f:
                for p in logs:
                    with p.open('rb') as src:src.seek(max(0,p.stat().st_size-16000));tail=src.read().decode(errors='replace')
                    f.write('\nFILE '+str(p)+'\n'+tail+'\n')
            stop_previous(ws)
            signalled=set();deadline=time.monotonic()+2700
            while True:
                live=queue()
                if not live:break
                for row in live:
                    key=(row['job'],row['state'])
                    if key in signalled:continue
                    command=None
                    if row['state']=='RUNNING':command=['scancel','--signal=USR1','--batch',row['job']]
                    elif row['state'] in {'PENDING','CONFIGURING','REQUEUED'}:command=['scancel',row['job']]
                    elif row['state'] not in {'COMPLETING','SIGNALING'}:raise RuntimeError('Unexpected allocation state; inspect before continuing: '+str(row))
                    if command:
                        try:run(command)
                        except RuntimeError:
                            if any(r['job']==row['job'] for r in queue()):raise
                    signalled.add(key)
                need(time.monotonic()<deadline,'Drain exceeded 45 minutes; allocations preserved, no source update performed')
                say('Waiting for benchmark allocations to exit: '+','.join(r['job']+':'+r['state'] for r in live));time.sleep(15)
            time.sleep(5);need(not queue() and not watchers(),'Late allocation or supervisor detected')
            need(free_lock(POOL/('supervisor-'+EXEC+'.lock')) and free_lock(P(C['roots']['results'])/'.lifecycle.lock') and free_lock(POOL/'admission.lock'),'An execution lock is still owned; no update performed')
            quiet=completed(G)
            need(all(quiet['completed'].get(k)==v for k,v in initial['completed'].items()),'A previously completed stage changed during drain')
            say('Drained progress: '+json.dumps(quiet['counts']))
            save(D/'after-drain.json',quiet);save(D/'protected-before.json',protected())
            s['drained']=True;save(J,s)
        need(not queue() and not watchers(),'Allocations/supervisor restarted during deployment; refusing code update')
        say('Updating to the verified pinned release after the completed drain')
        run(['git','merge','--ff-only',TARGET],timeout=120)
        need(run(['git','rev-parse','HEAD']).strip()==TARGET,'Git pin mismatch')
        say('Refreshing framework only; completed Conda/pip dependency steps are retained')
        flags=['--from-lock'] if install.get('from_lock') else ['--resolve']
        (D/'framework-refresh.log').write_text(run([PY,'-I','-B',REPO/'tools/install_native.py','--prefix',prefix,'--resume','--refresh-framework',*flags],timeout=1800))
        if not s.get('manifest'):
            dest=P(s.get('destination',ROOT/'intermediates/scheduler-v8'))
            # Preserve partial publications from earlier interruptions; never overwrite them.
            if (dest/'continued.plan.json').is_file():s['manifest']=str(dest/'continued.plan.json')
            else:
                while dest.exists():dest=ROOT/'intermediates/scheduler-v8'/('retry-'+str(time.time_ns()))
                s['destination']=str(dest);save(J,s)
                say('Verifying scientific continuation once, while all allocations are stopped')
                report=json.loads(run([PY,'-I','-B','-m','omiclass_runtime','pool-continue','--manifest',OLD,'--source-commit',SOURCE,'--destination',dest,'--exclude-expression-omiclass','--exclude-fsva','--execute'],timeout=10800,env=environment()))
                save(D/'continuation-report.json',report);s['manifest']=report['manifest']
            save(J,s)
        new=graph(s['manifest']);binding=new['config']['continuation'];cert=load(binding['manifest'])
        need(digest(binding['manifest'])==binding['sha256'],'New continuation certificate checksum differs')
        need(cert['producer_plan']==dict(path=str(OLD.resolve()),sha256=digest(OLD)),'Continuation has an unexpected parent plan')
        need({k:v for k,v in new['config'].items() if k not in {'continuation','_config_path'}}=={k:v for k,v in C.items() if k not in {'continuation','_config_path'}},'Runtime/resource configuration changed')
        need(cert['completed']==dict(load(C['continuation']['manifest'])['completed'],**load(D/'after-drain.json')['completed']),'Continuation does not preserve the exact completed-stage frontier')
        need(cert['retry_credits']==load(C['continuation']['manifest']).get('retry_credits',{}),'Historical retry credits changed')
        need(cert['report']['valid'] and cert['report']['checkpoints_unchanged'] and not cert['report']['scientific_work_executed'],'Continuation compatibility checks failed')
        need(protected()==load(D/'protected-before.json'),'Failure histories, allocation budgets or retirement certificates changed')
        need(not queue() and not watchers(),'Unexpected execution during continuation verification')
        s['manifest_sha256']=digest(s['manifest']);save(J,s)
    need(run(['git','rev-parse','HEAD']).strip()==TARGET and digest(s['manifest'])==s['manifest_sha256'],'Verified deployment changed')
    if not s.get('cleaned'):
        need(not queue() and not watchers() and free_lock(PREVIOUS/'watcher.lock'),'Cleanup requires a fully paused benchmark')
        cleanup_plan=D/'excluded-fsva-cleanup.plan.json'
        preview=json.loads(run([PY,'-I','-B','-m','omiclass_runtime','storage','--manifest',s['manifest'],
            '--retire-excluded-fsva','--cleanup-plan',cleanup_plan],timeout=10800,env=environment()))
        save(D/'cleanup-preview.json',preview)
        need(preview['dry_run'] and preview['plan_sha256']==digest(cleanup_plan),'Cleanup preview failed identity verification')
        say('Verified excluded-fSVA cleanup preview: '+json.dumps(preview))
        reclaimed=execute_cleanup([PY,'-I','-B','-m','omiclass_runtime','storage','--manifest',s['manifest'],
            '--retire-excluded-fsva','--cleanup-plan',cleanup_plan,'--execute'])
        save(D/'cleanup-result.json',reclaimed)
        need(not reclaimed['dry_run'] and reclaimed['plan_sha256']==preview['plan_sha256'],'Cleanup execution differs from its preview')
        after=protected();before=load(D/'protected-before.json')
        for path,sha in before.items():
            mutable_index=path==str(P(C['roots']['artifacts'])/'fsva-retirements-v1/index.json')
            if not mutable_index:need(after.get(path)==sha,'Historical record changed during cleanup: '+path)
        need(completed(G)['completed']==load(D/'after-drain.json')['completed'],'Scientific completion records changed during cleanup')
        s['cleaned']=True;save(J,s)
        say('Observed filesystem space change: '+str(reclaimed['filesystem_available_delta_bytes'])+' bytes; details '+str(D/'cleanup-result.json'))
    need(shutil.disk_usage(ROOT).free>=100*1024**3,'Cleanup finished but less than 100 GiB is available; no new paid allocations will be submitted')
    checks=probe(s['manifest'],'after',work);save(D/'latest-preview.json',checks)
    if not s.get('verified'):
        need(checks['frontier']['unfinished']==load(graph(s['manifest'])['config']['continuation']['manifest'])['report']['remaining_stages'],'Completed retained work unexpectedly appears unfinished')
    s['verified']=True;save(J,s)
    say('Verified frontier: '+json.dumps({k:v for k,v in checks['frontier'].items() if k!='terminal'}))
    reuse=load(graph(s['manifest'])['config']['continuation']['manifest'])['report']
    say('Historical reuse: '+json.dumps({k:reuse[k] for k in ('verified_completed','retained_verified_completed','archived_verified_completed','total_stages','remaining_stages')}))
    say('Budgets (unchanged): '+json.dumps(checks['budgets']))
    say('Scientific checkpoint implementation/library identity verified; payload checks remain enforced on reuse. Completed cleanup is not repeated.')
    save(D/'active-manifest.json',dict(manifest=s['manifest'],commit=TARGET))
    if not checks['frontier']['useful']:
        say('No useful work remains; genuine failed/blocked stages retained. No paid allocations submitted.');return dict(running=False,status='no_useful_work')
    need(not (D/'STOP').exists(),'Deployment STOP marker exists; inspect before removing it')
    ws=watchers();need(len(ws)<=1 and all(p==P(s['manifest']).resolve() for _,_,p in ws),'An old or duplicate supervisor is still active')
    if not ws and free_lock(D/'watcher.lock'):
        cmd='exec '+shlex.join(['env','OMICLASS_DEPLOY_COMMIT='+TARGET,str(PY),'-I','-B',str(P(__file__).resolve()),'watch'])+' >>'+shlex.quote(str(D/'supervisor-wrapper.log'))+' 2>&1'
        session=subprocess.run(['tmux','has-session','-t','='+SESSION],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0
        run(['tmux','new-window' if session else 'new-session','-d','-t' if session else '-s',SESSION,'-n','scheduler-v8',cmd])
    began=time.monotonic();epoch=time.time();deadline=began+900
    while time.monotonic()<deadline:
        ws=watchers();live=queue()
        if ws and live and not free_lock(POOL/('supervisor-'+EXEC+'.lock')):
            need(tmux_owned(ws[0][0]),'New supervisor is not protected by the expected persistent tmux session')
            save(D/'started.json',dict(manifest=s['manifest'],commit=TARGET,supervisor_pid=ws[0][0],jobs=live));say('SUCCESS: supervisor alive; Slurm accepted/running: '+json.dumps(live));return dict(running=True,jobs=live,supervisor_pid=ws[0][0])
        result=D/'supervisor-result.json'
        if not ws and not live and result.exists() and result.stat().st_mtime>=epoch:
            final=load(result)
            if final.get('status')=='complete':say('All useful work completed before the submission observation');return dict(running=False,status='complete')
        if time.monotonic()-began>30:need(not free_lock(D/'watcher.lock'),'Supervisor wrapper stopped; inspect supervisor-wrapper.log and watch-*.stderr')
        say('Waiting for verified supervisor startup and an accepted Slurm allocation');time.sleep(15)
    raise RuntimeError('No confirmed supervisor/submission within 15 minutes; inspect logs. No duplicate submission attempted.')

if __name__=='__main__':
    if sys.argv[1:] == ['watch']:
        try:watch()
        except BaseException:traceback.print_exc();sys.exit(1)
    else:
        with (D/'deploy.lock').open('a+b') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:
                final=deploy();save(D/'result.json',dict(ok=True,manifest=load(J).get('manifest'),**final))
            except BaseException as e:
                traceback.print_exc();save(D/'result.json',dict(ok=False,error=str(e)));sys.exit(1)
OMICLASS_DEPLOY_PY
  if [[ -f "$D/result.json" ]]; then mv "$D/result.json" "$D/result-$(date +%s)-$$.json"; fi
  DS="omiclass-deploy-v8-$(date +%s)-$$"
  tmux new-session -d -s "$DS" -n deploy "exec env OMICLASS_DEPLOY_COMMIT='$RELEASE' '$PY' -I -B '$D/deploy.py' >>'$D/deploy.log' 2>&1"
  echo "Deployment running in tmux: $DS"
  # Wait for the driver to acquire its lock before allowing another launcher.
  for ((i=0;i<30;i++)); do
    [[ -f "$D/result.json" ]] && break
    if flock -n -E 99 "$D/deploy.lock" true; then sleep 1; else
      rc=$?; [[ $rc == 99 ]] || { echo 'ERROR: Deployment lock inaccessible.'; exit 1; }; break
    fi
  done
else
  rc=$?; [[ $rc == 99 ]] || { echo 'ERROR: Deployment lock inaccessible.'; exit 1; }
  echo "An existing deployment is active; monitoring it: $D/deploy.log"
fi
flock -u 9
[[ -f "$D/deploy.log" ]] || touch "$D/deploy.log"
tail -n 12 -F "$D/deploy.log" & TAIL_PID=$!
trap 'kill "$TAIL_PID" 2>/dev/null || true' EXIT
trap 'echo "Deployment continues in tmux. See '$D'/deploy.log"; exit 130' INT TERM
deadline=$((SECONDS+43200))
while [[ ! -f "$D/result.json" ]]; do
  (( SECONDS < deadline )) || { echo "ERROR: Monitoring reached twelve hours; deployment was not cancelled. Inspect $D/deploy.log"; exit 1; }
  sleep 5
  if flock -n -E 99 "$D/deploy.lock" true; then
    [[ -f "$D/result.json" ]] || { echo "ERROR: Driver exited without a final result. Inspect $D/deploy.log; rerun this block after reviewing the error."; exit 1; }
  else
    rc=$?; [[ $rc == 99 ]] || { echo 'ERROR: Deployment lock inaccessible.'; exit 1; }
  fi
done
"$PY" -I -B - "$D" <<'OMICLASS_FINAL_PY'
import json,pathlib,shlex,sys
p=pathlib.Path(sys.argv[1]);r=json.loads((p/'result.json').read_text())
if not r['ok']:raise SystemExit('DEPLOYMENT STOPPED SAFELY: '+r['error']+'\nEvidence: '+str(p/'deploy.log'))
py='/home/ls/katzm/omiclass_project/envs/omiclass-native/bin/python';m=shlex.quote(r['manifest'])
print('\nCommit: '+json.loads((p/'active-manifest.json').read_text())['commit']+'\nManifest: '+r['manifest'])
print('Supervisor: '+('alive, PID '+str(r['supervisor_pid']) if r.get('running') else r.get('status','stopped')))
for x in r.get('jobs',[]):print('Slurm: '+x['job']+' '+x['pool']+' '+x['state'])
print('Evidence and unchanged-budget preview: '+str(p))
cleanup=json.loads((p/'cleanup-result.json').read_text())
print('Observed filesystem space change: '+str(cleanup['filesystem_available_delta_bytes'])+' bytes ('+format(cleanup['filesystem_available_delta_bytes']/1024**3,'.2f')+' GiB)')
reuse=json.loads((p/'continuation-report.json').read_text()) if (p/'continuation-report.json').exists() else json.loads(pathlib.Path(json.loads(pathlib.Path(r['manifest']).read_text())['config']['continuation']['manifest']).read_text())['report']
print('Historical completions: '+str(reuse['verified_completed'])+'; retained: '+str(reuse['retained_verified_completed'])+'; archived: '+str(reuse['archived_verified_completed']))
print('Retained stages: '+str(reuse['total_stages'])+'; newly excluded fSVA stages: '+str(len(reuse['benchmark_selection']['fsva_excluded_stage_ids']))+'; remaining at verification: '+str(reuse['remaining_stages']))
print('\nTomorrow:')
print(f'{py} -B -m omiclass_runtime pool-report --manifest {m} --live')
print(f'{py} -B -m omiclass_runtime status --manifest {m} --json')
print('squeue -u "$USER" -o "%.18i %.38j %.10T %.10M %.35R"')
print('df -h /private/knisbacher-lab/omiclass-benchmark')
print('tail -n 60 '+shlex.quote(str(p/'supervisor-wrapper.log')))
print('tmux list-windows -t omiclass-benchmark')
OMICLASS_FINAL_PY
)

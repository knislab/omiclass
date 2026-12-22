"""Bounded synthetic search-recovery and allocation-throughput measurements.

Runs one chosen revision in a fresh process. No patient inputs, Slurm or GPU.
The serial-kernel pool case measures scheduling, not article model throughput.
"""
import argparse
import json
import os
from pathlib import Path
import resource
import sys
import time
import tempfile


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--case',choices=['recovery','pool'],required=True)
    args=p.parse_args();sys.path.insert(0,str(args.source.resolve()))
    args.output.mkdir(parents=True,exist_ok=False)
    if hasattr(os,'sched_setaffinity'):os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
    begin=time.monotonic()
    extra_paths=[]
    if args.case=='recovery':
        import numpy as np
        import pandas as pd
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import StratifiedKFold
        from skopt import BayesSearchCV
        from skopt.space import Integer
        from omiclass.train.execution import fit_search
        os.environ.update(OMICLASS_MEMORY_CACHE_MB='0',OMICLASS_CHECKPOINT_ROOT=str(args.output/'checkpoints'))
        X=pd.DataFrame(np.random.RandomState(11).normal(size=(60,10)))
        y=pd.Series([0,1]*30)
        def search():
            return BayesSearchCV(RandomForestClassifier(random_state=11,n_jobs=1),
                dict(n_estimators=Integer(4,12),max_depth=Integer(1,7)),n_iter=12,
                cv=StratifiedKFold(3,shuffle=True,random_state=11),n_jobs=1,
                scoring='f1_macro',random_state=11,refit=False,error_score='raise')
        fits=[0];original=RandomForestClassifier.fit
        try:
            from omiclass.train.search_journal import Journal
        except ImportError:Journal=None
        def counted(self,*a,**kw):
            value=original(self,*a,**kw);fits[0]+=1
            if Journal is None and fits[0]==31:raise KeyboardInterrupt('bounded failure')
            return value
        RandomForestClassifier.fit=counted
        appended=[0]
        if Journal:
            append=Journal.append
            def interrupted(self,*a,**kw):
                append(self,*a,**kw);appended[0]+=1
                if appended[0]==31:raise KeyboardInterrupt('bounded failure')
            Journal.append=interrupted
        try:fit_search(search(),X,y)
        except KeyboardInterrupt:pass
        partial=[p for p in args.output.rglob('*') if p.is_file()]
        partial_stats=dict(files=len(partial),bytes=sum(p.stat().st_size for p in partial))
        if Journal:Journal.append=append
        before=fits[0];resume=time.monotonic();model=fit_search(search(),X,y)
        result=dict(estimator_fits=fits[0],fits_before_interruption=before,
            resume_fits=fits[0]-before,resume_seconds=time.monotonic()-resume,
            proposals=model.cv_results_['params'],fold_scores=[model.cv_results_[f'split{i}_test_score'].tolist() for i in range(3)],
            best_params=model.best_params_,partial_checkpoint=partial_stats,
            description='12 adaptive trials, 3 folds, interruption after fit/fold 31')
    else:
        from omiclass_runtime.config import load,ROOTS
        from omiclass_runtime.pool_dispatch import Dispatcher
        from omiclass_runtime.io import atomic,identity
        import subprocess
        worker='''
import sys
sys.path.insert(0,SOURCE)
from omiclass_runtime import stages
from omiclass_runtime.io import atomic,sha256
from omiclass_runtime.pool_worker import main
def execute(config,node,directory,cpus):
    import numpy as np
    rng=np.random.RandomState(node['seed'])
    a=rng.normal(size=(650,650));value=None
    for _ in range(50):value=a@a.T
    path=directory/'values.json';atomic(path,dict(sum=float(value.sum())))
    context=directory/'context.json';atomic(context,dict(prepared_hashes={str(path):sha256(path)}))
    return dict(context=str(context),sha256=sha256(context))
stages.execute=execute
main()
'''.replace('SOURCE',repr(str(args.source.resolve())))
        def launch(argv,**kwargs):return subprocess.Popen([argv[0],'-B','-c',worker,*argv[4:]],**kwargs)
        work=Path(tempfile.mkdtemp(prefix='omiclass-p2-bench-'));extra_paths=[work]
        config=load(overrides=dict(source_root=str(args.source.resolve()),
            roots={k:str(work/k) for k in ROOTS},
            run_tag='bounded',commands={'python':sys.executable},
            resources={'default':dict(cpus=2,memory='512M',scratch_gib=.01,persistent_gib=.001)},
            pool=dict(poll_seconds=.02,sample_seconds=.2,storage_sample_seconds=30,drain_seconds=1,
                pools={'cpu':dict(kind='cpu',allocation=dict(time='00:05:00'),
                    limits=dict(cpus=4,memory='3G',scratch_gib=.2,max_concurrent=4,ram_safety_fraction=.1))})),environ={})
        nodes=[dict(id='serial-'+str(i),task='synthetic/internal',seed=i,stage='fixture',key=str(i),
                    backend='cpu',availability='eligible',reasons=[],dependencies=[]) for i in range(12)]
        g=dict(version=1,config=config,nodes=nodes);g['identity']=identity(g)
        manifest=args.output/'graph.json';atomic(manifest,g)
        result=Dispatcher(g,manifest,'cpu',popen=launch).run()
        result['work_root']=str(work)
        result['description']='12 independent serial NumPy kernels, 50 products of 650x650 matrices; identical 2-CPU maximum profiles on a 4-CPU affinity'
        from omiclass_runtime.stages import node_directory
        result['outputs']={n['id']:json.loads((node_directory(config,n)/'values.json').read_text()) for n in nodes}
    files=[p for root in [args.output,*extra_paths] for p in root.rglob('*') if p.is_file()]
    result.update(seconds=time.monotonic()-begin,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  logical_bytes=sum(p.stat().st_size for p in files),allocated_bytes=sum(p.stat().st_blocks*512 for p in files),files=len(files))
    (args.output/'measurements.json').write_text(json.dumps(result,indent=2,default=str)+'\n')
    print(json.dumps(result,default=str))


if __name__=='__main__':main()

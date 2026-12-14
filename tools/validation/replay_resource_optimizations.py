"""Small, isolated measured replays. Never a benchmark launcher.

Run baseline and revision in fresh processes with explicit --source/--output.
Only that output directory is writable by this script's cache settings.
"""
import argparse
import json
import os
from pathlib import Path
import resource
import sys
import threading
import time

parser=argparse.ArgumentParser()
parser.add_argument('case',choices=['fsva','de'])
parser.add_argument('--source',type=Path,required=True)
parser.add_argument('--original',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--optimized',action='store_true')
args=parser.parse_args()
sys.path.insert(0,str(args.source.resolve()))
args.output.mkdir(parents=True,exist_ok=False)
os.environ['OMICLASS_CACHE_ROOT']=str(args.output/'cache')
os.environ['OMICLASS_CHECKPOINT_ROOT']=str(args.output/'checkpoints')
os.environ['OMICLASS_SCRATCH_ROOT']=str(args.output/'scratch')
os.environ['TMPDIR']=str(args.output/'scratch')
Path(os.environ['TMPDIR']).mkdir()
os.environ.pop('OMICLASS_EXECUTION_COMPATIBILITY',None)
if args.optimized:os.environ['OMICLASS_ARTIFACT_ROOT']=str(args.output/'artifacts')
else:os.environ.pop('OMICLASS_ARTIFACT_ROOT',None)
import numpy as np
import pandas as pd
import joblib
import psutil

done=threading.Event();peak={'tree_rss_bytes':0,'tree_pss_bytes':0,'r_rss_bytes':0}
def sample():
    while not done.wait(.1):
        processes=[psutil.Process()]+psutil.Process().children(recursive=True)
        rss=pss=r_rss=0
        for p in processes:
            try:
                rss+=p.memory_info().rss
                pss+=p.memory_full_info().pss
                if p.name().lower() in {'r','rscript'}:r_rss+=p.memory_info().rss
            except (psutil.Error,ProcessLookupError):pass
        peak['tree_rss_bytes']=max(peak['tree_rss_bytes'],rss)
        peak['tree_pss_bytes']=max(peak['tree_pss_bytes'],pss)
        peak['r_rss_bytes']=max(peak['r_rss_bytes'],r_rss)
thread=threading.Thread(target=sample,daemon=True);thread.start()
started=time.perf_counter();result={}
try:
    if args.case=='fsva':
        from omiclass.batch.fsva import FrozenSVA
        from omiclass.batch.reference import ExpressionReference
        from sklearn.linear_model import LogisticRegression
        rng=np.random.default_rng(61);target=np.tile([0,1],30)
        unwanted=rng.normal(size=60)+.3*target;loadings=rng.normal(size=240)
        Y=12+loadings[:,None]*unwanted+np.r_[np.ones(60),np.zeros(180)][:,None]*target
        Y+=rng.normal(scale=.1,size=Y.shape)
        X=pd.DataFrame(np.row_stack([Y,np.ones(60)*2]),index=[f'g{i}' for i in range(241)],columns=[f'p{i}' for i in range(60)])
        meta=pd.DataFrame({'target':np.where(target,'B','A')},index=X.columns)
        settings=dict(design_columns=['target'],input_scale='log1p_tpm',random_state=11,
            rscript_path='/home/ls/katzm/.conda/envs/viz_env/bin/Rscript',
            r_library_path='/data01/private/projects/omiclass/experiments/reference_preprocessing/outputs/runtime_r_library')
        calls=[];original=FrozenSVA._run
        def audited(self,op,*a,**k):calls.append(op);return original(self,op,*a,**k)
        FrozenSVA._run=audited
        ref=FrozenSVA(**settings);t=time.perf_counter()
        train=ref.fit_transform(X.iloc[:,:56],meta.iloc[:56]);fit_seconds=time.perf_counter()-t
        t=time.perf_counter();first=ref.transform(X.iloc[:,56:]);cold=time.perf_counter()-t
        t=time.perf_counter();warm=ref.transform(X.iloc[:,[59,56,58,57]]).loc[:,first.columns];hot=time.perf_counter()-t
        pd.testing.assert_frame_equal(first,warm)
        model=LogisticRegression(random_state=11).fit(train.T,target[:56])
        probability=model.predict_proba(first.T)
        for i in range(3):joblib.dump(ref,args.output/f'reference{i}.joblib')
        reloaded=joblib.load(args.output/'reference0.joblib')
        pd.testing.assert_frame_equal(first,reloaded.transform(X.iloc[:,56:]))
        np.savez(args.output/'outputs.npz',train=train.to_numpy(),corrected=first.to_numpy(),probabilities=probability)
        result=dict(fit_seconds=fit_seconds,cold_transform_seconds=cold,warm_transform_seconds=hot,
                    native_operations=calls,genes=241,train=56,validation=4,reference_fits=1,logistic_fits=1,
                    scope='small synthetic exact native replay; not production resource extrapolation')
    else:
        from sklearn.base import clone
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import StratifiedKFold
        from sklearn.metrics import f1_score
        from omiclass.config.schema import Config
        from omiclass.data.processor import DataProcessor
        from omiclass.utils.io import load_matrix,load_labels
        from omiclass.train.preprocessing import TrainingPreprocessor
        from omiclass.train.scoped import PartitionClassifier
        import omiclass.train.cv_engine as cv
        run=args.original/'full_runs/als/internal/results/seed_11/cpu/de__none__omiclass/attempt_0001'
        request=json.loads((run/'request.json').read_text());kwargs=request['job']['kwargs']
        cfg=Config(**{k:v for k,v in kwargs.items() if k not in {'raw_count','run_de','run_batch','reuse_split','split_json'}})
        raw=DataProcessor(cfg).load_expression_and_genes(Path(request['job']['expression'])).X
        normalized=DataProcessor(cfg).normalize_raw_counts(raw)
        split=json.loads((args.original/'full_runs/als/internal/results/seed_11/shared/split.json').read_text())
        labels=load_labels(cfg.project.meta_path,cfg.project.cluster_column,cfg=cfg)
        ids=split['train_index'];X=normalized.loc[:,ids].T;y=labels.loc[ids]
        mapping={v:i for i,v in enumerate(sorted(y.unique()))};y=y.map(mapping).astype(int)
        tr,va=next(StratifiedKFold(5,shuffle=True,random_state=11).split(X,y))
        Xtr,ytr=X.iloc[tr],y.iloc[tr];Xva=X.iloc[va]
        meta=pd.read_csv(cfg.project.meta_path,index_col=0)
        prep=TrainingPreprocessor(cfg,raw_expression=raw,metadata=meta,de=True,
                                  covariates=cfg.de.covariates,already_logged=True)
        cfg.runtime.n_jobs=2
        base=PartitionClassifier(RandomForestClassifier(n_estimators=5,max_depth=4,random_state=11,n_jobs=1),
                                 prep,cfg.runtime.feature_selection,seed=11,inner_cv=3)
        splits=list(StratifiedKFold(3,shuffle=True,random_state=11).split(Xtr,ytr))
        fractions=list(cfg.runtime.feature_selection.subset_fracs)
        counts={'ranking_calls':0,'model_fits':0};original_rank=cv._feature_rank_by_importance
        def rank(*a,**k):counts['ranking_calls']+=1;return original_rank(*a,**k)
        cv._feature_rank_by_importance=rank
        original_fit=RandomForestClassifier.fit
        def fit(self,*a,**k):counts['model_fits']+=1;return original_fit(self,*a,**k)
        RandomForestClassifier.fit=fit
        if args.optimized:fractions=cv.equivalent_fractions(base,fractions,Xtr,ytr,splits,cfg.runtime.feature_selection)
        best=-np.inf;models=[];scores=[]
        # Real production outer fold and DE, reduced trees and no HPO. Exercise
        # rankings, exact fraction equivalence and first-fraction tie behavior.
        for fraction in fractions:
            per=[]
            for inner,(itr,iva) in enumerate(splits):
                model=clone(base).set_params(subset_fraction=fraction).fit(Xtr.iloc[itr],ytr.iloc[itr])
                per.append(f1_score(ytr.iloc[iva],model.predict(Xtr.iloc[iva]),average='macro'))
            score=float(np.mean(per));scores.append(dict(fraction=fraction,score=score))
            if score>best:best=score;winning=fraction
        model=clone(base).set_params(subset_fraction=winning).fit(Xtr,ytr)
        pred=model.predict(Xva);probability=model.predict_proba(Xva)
        np.savez(args.output/'outputs.npz',predictions=pred,probabilities=probability,
                 selected_features=np.asarray(model.selected_features_,dtype=str))
        joblib.dump(model,args.output/'model.joblib')
        result=dict(training_ids=Xtr.index.tolist(),validation_ids=Xva.index.tolist(),
                    input_genes=X.shape[1],fractions=fractions,scores=scores,selected_fraction=winning,
                    counts=counts,scope='actual ALS DE outer fold1; 5 trees, no Bayesian search; stacking unchanged')
finally:
    result.update(elapsed_seconds=time.perf_counter()-started,peaks=peak,
                  disk_bytes=sum(p.stat().st_size for p in args.output.rglob('*') if p.is_file()))
    (args.output/'metrics.json').write_text(json.dumps(result,indent=2))
    done.set();thread.join()
print(json.dumps(result))

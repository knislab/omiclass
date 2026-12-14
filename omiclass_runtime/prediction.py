"""Prediction-only stage boundaries and recoverable new-run prediction attempts."""
from contextlib import contextmanager
import os
from pathlib import Path
from uuid import uuid4

from .io import read


class PreparedPrediction(BaseException):
    def __init__(self,product):
        self.product=product


def extraction_phase(config,node,job,directory):
    from _shared.third_cohort import verified_source,target_inputs,foundation_values
    import model_worker
    from .products import adapter,normalize
    run,cfg,spec,paths=verified_source(job)
    values,metadata,ids=target_inputs(job['target'])
    work=directory/('preparation-'+uuid4().hex);work.mkdir()
    previous=model_worker.cached_extraction
    products=[]
    def capture(original,root,group_key=None,**unused):
        if node['stage']=='predict-normalize':
            def prepare(counts,local,out,meta=None,**options):
                raise PreparedPrediction(normalize(counts,local,meta,**options))
            return prepare
        return adapter(original,producer_id=config['producer_ids'].get(node['backend']),index=products)
    model_worker.cached_extraction=capture
    try:
        foundation_values(job,run,cfg,spec,values,metadata,ids,work)
    except PreparedPrediction as result:
        products.append(result.product)
    finally:
        model_worker.cached_extraction=previous
    return dict(products=products,training=False,searches=0)


def prepare_attempt(job):
    """Preserve unpublished outputs and retry in the same stable job namespace."""
    from .config import owned
    out=owned(job['output'])
    if out.exists() and not (out/'prediction_receipt.json').is_file():
        # Called only by a portable worker holding this configuration's lock.
        out.rename(out.with_name(out.name+'.interrupted-'+uuid4().hex))


@contextmanager
def recoverable_predictions(directory):
    import joblib
    import model_worker
    from omiclass.eval import prediction
    from omiclass.foundation import runner as foundation_runner
    from omiclass.train.execution import Store,scope
    original=prediction.predict_estimator
    original_foundation=foundation_runner._probabilities
    old_cache=model_worker.cached_extraction
    def predict(model,X):
        # Hash the actual fitted estimator, with its reference handles. No target
        # outcome is available at this boundary; every saved candidate is retained.
        key=(joblib.hash(model,hash_name='sha1'),X)
        with scope(stage='external_prediction',samples=len(X)):
            return Store('external-predictions',checkpoint=True).compute(key,lambda:original(model,X))
    prediction.predict_estimator=predict
    def foundation_predict(model,X,cache,ids,n_classes):
        from .io import sha256
        token_identity=None
        if cache is not None and isinstance(model,foundation_runner.heads.TokenModel):
            base=Path(cache)
            token_identity={str(p.relative_to(base)):sha256(p) for p in sorted(base.rglob('*')) if p.is_file()}
        key=(joblib.hash(model,hash_name='sha1'),X.loc[ids],token_identity,n_classes)
        with scope(stage='external_foundation_prediction',samples=len(ids)):
            return Store('external-foundation-predictions',checkpoint=True).compute(key,
                lambda:original_foundation(model,X,cache,ids,n_classes))
    foundation_runner._probabilities=foundation_predict
    # The caller installs a certified product adapter. Do not wrap it in the
    # legacy embedding-joblib cache and duplicate the same matrices again.
    model_worker.cached_extraction=lambda original,*args,**kwargs:original
    try:
        yield
    finally:
        prediction.predict_estimator=original
        foundation_runner._probabilities=original_foundation
        model_worker.cached_extraction=old_cache

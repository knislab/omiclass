"""Conservative canonical identity for fully overwritten preliminary parameters.

The prototype below is used only for hashing. The actual estimator, spaces,
optimizer and ordered fitting calls are never modified by canonicalization.
Unknown estimators and structural/conditional searches retain their full key.
"""
from numbers import Integral


def preliminary_identity(search):
    from sklearn.base import clone
    from sklearn.ensemble import RandomForestClassifier
    from lightgbm import LGBMClassifier
    from omiclass.models.xgboost import XGBNoEarlyStop, FitLocalWeightedXGB
    from omiclass.train.scoped import PartitionClassifier
    from omiclass.train.preprocessing import TrainingPreprocessor
    from omiclass.train.cv_engine import _seeded_ranking
    from imblearn.pipeline import Pipeline
    from omiclass.sampling.smote import SafeSMOTE
    from omiclass.sampling.adasyn import SafeADASYN
    from omiclass.sampling.svmsmote import SafeSVMSMOTE
    from omiclass.sampling.blsmote import SafeBorderlineSMOTE

    wrapper = search.estimator
    if (type(wrapper) is not PartitionClassifier or search.refit is not False
            or wrapper.feature_cfg is not None or wrapper.subset_fraction is not None
            or wrapper.selector is not None or wrapper.rank_space is not None
            or (wrapper.preprocessor is not None and type(wrapper.preprocessor) is not TrainingPreprocessor)
            or wrapper.rank_iterations != 0 or not isinstance(search.search_spaces, dict)
            or not isinstance(search.random_state, Integral) or not _seeded_ranking(wrapper)):
        return None
    estimator = wrapper.estimator
    prefix = 'estimator__'
    if type(estimator) is Pipeline:
        # These are the framework's seeded resampling RF families. Sampler
        # settings remain fixed; only scalar classifier leaves can be omitted.
        if (len(estimator.steps) != 2
                or type(estimator.steps[0][1]) not in {SafeSMOTE, SafeADASYN, SafeSVMSMOTE, SafeBorderlineSMOTE}
                or type(estimator.steps[1][1]) is not RandomForestClassifier):
            return None
        prefix += estimator.steps[1][0] + '__'
    elif type(estimator) not in {RandomForestClassifier, LGBMClassifier, XGBNoEarlyStop, FitLocalWeightedXGB}:
        return None
    params = wrapper.get_params(deep=True)
    settings = {}
    for name in search.search_spaces:
        leaf = name.removeprefix(prefix)
        if (not name.startswith(prefix) or '__' in leaf or name not in params
                or leaf in {'random_state', 'random_seed', 'seed', 'warm_start', 'callbacks',
                            'early_stopping', 'early_stopping_rounds'}
                or not (params[name] is None or isinstance(params[name], (str, int, float, bool)))):
            return None
        settings[name] = None
    canonical = clone(wrapper)
    canonical.set_params(**settings)
    return canonical

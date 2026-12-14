"""External evaluation of all saved native candidates; no fitting or selection."""
import pandas as pd
import joblib

from .common import atomic, read
from .verification import require, safe_file


def evaluate_external(trained, X, truth, destination):
    from omiclass.eval.prediction import predict_estimator, match_features
    from omiclass.eval.holdout import evaluate_holdout, write_holdout_csvs
    from .worker import serializable
    manifest=read(trained/'classification.json')
    require(manifest['status']=='complete','External evaluation requires a completed comparison')
    selected=manifest['selected_model']
    known=truth.notna()
    predictions,rows,all_metrics=[],[],{}
    destination.mkdir(parents=True,exist_ok=False)
    for name,relative in manifest['models'].items():
        model=joblib.load(safe_file(trained,relative))
        values=match_features(X,model)
        pred,probabilities=predict_estimator(model,values)
        score=evaluate_holdout(model,values.loc[known],truth.loc[known].astype(int))
        all_metrics[name]=serializable(score)
        table=pd.DataFrame(dict(sample_id=X.index,model=name,y_pred=pred,y_true=truth.to_numpy()))
        for i in range(probabilities.shape[1]):table[f'probability_{i}']=probabilities[:,i]
        predictions.append(table)
        rows.append(dict(model=name,classifier=manifest['model_classifiers'][name],
            n_test=score['n_test'],accuracy=score['accuracy'],f1_macro=score['f1_macro'],
            precision_macro=score['report']['macro avg']['precision'],
            recall_macro=score['report']['macro avg']['recall']))
        if name==selected:
            table.drop(columns='model').to_csv(destination/'predictions.csv',index=False)
            write_holdout_csvs(destination,name,metrics=score)
            atomic(destination/'metrics.json',serializable(score))
    pd.concat(predictions,ignore_index=True).to_csv(destination/'all_model_predictions.csv',index=False)
    pd.DataFrame(rows).to_csv(destination/'all_model_metrics.csv',index=False)
    atomic(destination/'all_model_metrics.json',dict(selected_model=selected,
        selection_source='saved_training_outer_cv',refitted=False,models=all_metrics))
    return dict(predicted=len(X),scored=int(known.sum()),selected_model=selected,fit=False,
        evaluated_models=list(manifest['models']),reference_refitted=False,
        metric_implementation='omiclass.eval.holdout.evaluate_holdout')

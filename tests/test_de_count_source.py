"""Separate measured DE counts from normalized external-expression evaluation."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from omiclass.config.schema import Config
from omiclass.cli.runtime import create_runtime_options_from_path_conf_kwargs
from omiclass.pipeline.steps.split_step import SplitStep
from omiclass.pipeline.steps.raw_count_norm_step import RawCountNormalizationStep
from omiclass.train.preprocessing import TrainingPreprocessor, load_training_counts


def config(tmp_path, batch=False):
    return Config(project=dict(meta_path=tmp_path/'meta.csv', cluster_column='label',
        classes_names=['A','B'], out_dir=tmp_path/'run'),
        de=dict(training_counts_path=tmp_path/'counts.csv'),
        runtime=dict(log_transform=False),
        batch_correction=dict(algorithm='limma' if batch else 'none',
            batch_column='cohort' if batch else None, design_columns=[]))


@pytest.mark.parametrize('batch',[False,True])
def test_normalized_expression_with_separate_de_counts_is_never_count_normalized(tmp_path,batch):
    cfg=config(tmp_path,batch)
    opts=create_runtime_options_from_path_conf_kwargs(cfg,tmp_path/'log1p_tpm.csv',
        dict(raw_count=False,run_de=True,run_batch=batch))
    assert opts.run_de and opts.mode==('full' if batch else 'de-train')
    assert opts.expression_path==tmp_path/'log1p_tpm.csv' and opts.counts_path is None
    assert not RawCountNormalizationStep().should_run(SimpleNamespace(cfg=cfg,opts=opts,cache={}))
    with pytest.raises(ValueError,match='Separate DE training counts'):
        create_runtime_options_from_path_conf_kwargs(cfg,tmp_path/'counts.csv',dict(raw_count=True,run_de=True))


@pytest.mark.parametrize('bad',[0.5,-1,np.nan,np.inf])
def test_invalid_training_count_values_are_rejected_without_rounding(tmp_path,bad):
    pd.DataFrame({'train':[bad,10]},index=['g1','g2']).to_csv(tmp_path/'counts.csv')
    with pytest.raises(ValueError,match='integer counts'):
        load_training_counts(tmp_path/'counts.csv',['g1','g2'],['train'])


def test_count_source_alignment_requires_every_training_feature_and_sample(tmp_path):
    pd.DataFrame({'train':[2,10],'unused_test':[np.nan,-9]},index=['g2','g1']).to_csv(tmp_path/'counts.csv')
    counts=load_training_counts(tmp_path/'counts.csv',['g1','g2'],['train'])
    assert counts.index.tolist()==['g1','g2'] and counts.columns.tolist()==['train']
    assert counts.train.tolist()==[10,2]
    with pytest.raises(ValueError,match='lacks required'):
        load_training_counts(tmp_path/'counts.csv',['missing'],['train'])
    with pytest.raises(ValueError,match='lacks required'):
        load_training_counts(tmp_path/'counts.csv',['g1'],['missing'])


def test_reporting_and_cv_de_receive_only_raw_fit_partition_counts(tmp_path,monkeypatch):
    from omiclass.pipeline.steps.de_step import DEStep
    from omiclass.de.limma_voom_runner import LimmaVoomRunner
    genes=['g1','g2']; ids=['a','b','c','external']
    normalized=pd.DataFrame([[.1,.9,.2,1000.],[2.,3.,4.,0.]],index=genes,columns=ids)
    raw=pd.DataFrame([[10,90,20],[200,300,400]],index=genes,columns=ids[:3])
    raw.to_csv(tmp_path/'counts.csv')  # There are deliberately no external counts.
    pd.DataFrame({'label':[0,1,0,1]},index=ids).to_csv(tmp_path/'meta.csv')
    split=dict(train_index=ids[:3],test_index=ids[3:])
    (tmp_path/'split.json').write_text(json.dumps(split))
    cfg=config(tmp_path)
    opts=create_runtime_options_from_path_conf_kwargs(cfg,tmp_path/'normalized.csv',
        dict(raw_count=False,run_de=True,run_batch=False,split_json=tmp_path/'split.json'))
    ctx=SimpleNamespace(cfg=cfg,opts=opts,split_out=tmp_path/'run',out_dir=tmp_path/'run',
        cache={'full_expr':normalized,'gene_list':genes})
    SplitStep().run(ctx)
    pd.testing.assert_frame_equal(ctx.cache['raw_expression'],raw)
    calls=[]
    def spy(self,raw_counts_df,meta_df,**kwargs):
        calls.append((raw_counts_df.copy(),meta_df.copy(),kwargs.get('report',True)))
        return dict(selected_features=['g1'])
    monkeypatch.setattr(LimmaVoomRunner,'run_limma_voom',spy)
    DEStep().run(ctx)
    pd.testing.assert_frame_equal(calls[0][0],raw)
    assert calls[0][1].index.tolist()==ids[:3]
    prep=TrainingPreprocessor(cfg,raw_expression=ctx.cache['raw_expression'],
        metadata=ctx.cache['de_metadata'],de=True,covariates=[],already_logged=True)
    prep.fit(normalized.loc[:,['a','b']].T,np.array([0,1]))
    pd.testing.assert_frame_equal(calls[1][0],raw.loc[:,['a','b']])
    assert calls[1][1].index.tolist()==['a','b'] and calls[1][2] is False
    assert prep.de_fit_ids_==['a','b'] and prep.selected_features_==['g1']
    # Reporting markers do not restrict the classifier matrix or fit scopes.
    assert ctx.cache['gene_list']==genes

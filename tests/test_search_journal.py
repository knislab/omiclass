"""Real seeded Bayesian fits: complete, partial-fold and adaptive recovery."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from skopt import BayesSearchCV
from skopt.space import Integer

from omiclass.train.execution import fit_search
from omiclass.train.search_journal import Journal
from omiclass.utils.memory_cache import memory_cache


def data():
    X = pd.DataFrame(np.random.RandomState(11).normal(size=(42, 8)), columns=[f'g{i}' for i in range(8)])
    return X, pd.Series([0, 1] * 21, index=X.index)


def search(iterations=12):
    return BayesSearchCV(RandomForestClassifier(random_state=11, n_estimators=3, n_jobs=1),
        {'max_depth': Integer(1, 7), 'n_estimators': Integer(3, 8)}, n_iter=iterations,
        cv=StratifiedKFold(3, shuffle=True, random_state=11), n_jobs=1,
        scoring='f1_macro', random_state=11, error_score='raise', refit=False)


@pytest.mark.parametrize('interrupt_fold', [1, 5, 31, 35])
def test_interrupt_resume_preserves_adaptive_proposals_and_scores(tmp_path, monkeypatch, interrupt_fold):
    X, y = data()
    monkeypatch.setenv('OMICLASS_MEMORY_CACHE_MB', '0')
    monkeypatch.delenv('OMICLASS_CHECKPOINT_ROOT', raising=False)
    baseline = fit_search(search(), X, y)
    monkeypatch.setenv('OMICLASS_CHECKPOINT_ROOT', str(tmp_path / 'cp'))
    original = Journal.append
    count = [0]
    def interrupted(self, *a, **kw):
        original(self, *a, **kw)
        count[0] += 1
        if count[0] == interrupt_fold:
            raise KeyboardInterrupt('bounded test interruption')
    monkeypatch.setattr(Journal, 'append', interrupted)
    with pytest.raises(KeyboardInterrupt):
        fit_search(search(), X, y)
    assert not list((tmp_path / 'cp').rglob('complete.json'))
    monkeypatch.setattr(Journal, 'append', original)
    fit_count = [0]
    original_fit = RandomForestClassifier.fit
    def counted(self, *a, **kw):
        fit_count[0] += 1
        return original_fit(self, *a, **kw)
    monkeypatch.setattr(RandomForestClassifier, 'fit', counted)
    restored = fit_search(search(), X, y)
    assert fit_count[0] == 36 - interrupt_fold
    assert baseline.best_params_ == restored.best_params_
    for name in ['params', 'mean_test_score', 'std_test_score', 'rank_test_score',
                 'split0_test_score', 'split1_test_score', 'split2_test_score']:
        np.testing.assert_equal(baseline.cv_results_[name], restored.cv_results_[name])
    assert not list((tmp_path / 'cp').rglob('optimizer-*'))


def test_journal_two_slots_rejects_corruption_and_recovers_prior(tmp_path):
    journal = Journal(tmp_path, 'scientific-key')
    journal.save({'step': 1})
    journal.save({'step': 2})
    marker = json.loads((tmp_path / 'optimizer-progress.json').read_text())
    (tmp_path / marker['file']).write_bytes(b'corrupt')
    assert Journal(tmp_path, 'scientific-key').load()['step'] == 1
    with pytest.raises(ValueError, match='No valid'):
        Journal(tmp_path, 'different-key').load()


def test_torn_fold_append_is_truncated_before_resume(tmp_path):
    journal = Journal(tmp_path, 'key')
    journal.append('one', 0, {'test_scores': .5})
    with (tmp_path / 'optimizer-folds.log').open('ab') as stream:
        stream.write(b'torn record')
    assert journal.folds('one') == {0: {'test_scores': .5}}
    journal.append('one', 1, {'test_scores': .6})
    assert len(journal.folds('one')) == 2


def test_unseeded_search_never_uses_unlocked_optimizer_journal(tmp_path,monkeypatch):
    X,y=data()
    monkeypatch.setenv('OMICLASS_CHECKPOINT_ROOT',str(tmp_path/'cp'))
    def forbidden(*a,**kw):pytest.fail('unseeded/nonreusable search must not journal')
    monkeypatch.setattr(Journal,'save',forbidden)
    candidate=search(iterations=2)
    candidate.random_state=None
    fit_search(candidate,X,y)
    assert not list(tmp_path.rglob('optimizer-*'))


@pytest.mark.parametrize('spaces,points,parallel',[(False,2,2),(True,1,1)])
def test_parallel_batches_and_multiple_spaces_recover_exactly(tmp_path,monkeypatch,spaces,points,parallel):
    X,y=data()
    monkeypatch.setenv('OMICLASS_MEMORY_CACHE_MB','0')
    monkeypatch.delenv('OMICLASS_CHECKPOINT_ROOT',raising=False)
    def candidate():
        value=search()
        value.n_points=points;value.n_jobs=parallel;value.return_train_score=True
        if spaces:
            value.search_spaces=[({'max_depth':Integer(1,7)},3),({'n_estimators':Integer(3,8)},12)]
        return value
    expected=fit_search(candidate(),X,y)
    monkeypatch.setenv('OMICLASS_CHECKPOINT_ROOT',str(tmp_path/'cp'))
    original=Journal.append;count=[0]
    def interrupted(self,*a,**kw):
        original(self,*a,**kw);count[0]+=1
        if count[0]==34:raise KeyboardInterrupt('bounded interruption')
    monkeypatch.setattr(Journal,'append',interrupted)
    with pytest.raises(KeyboardInterrupt):fit_search(candidate(),X,y)
    monkeypatch.setattr(Journal,'append',original)
    actual=fit_search(candidate(),X,y)
    assert actual.best_params_==expected.best_params_
    for name in ('params','mean_test_score','std_test_score','rank_test_score','mean_train_score',
                 'split0_test_score','split1_test_score','split2_test_score'):
        np.testing.assert_equal(actual.cv_results_[name],expected.cv_results_[name])

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedGroupKFold

from src.features import CLASS_ORDER, LEAKAGE_COLS, MODEL_FEATURES, TARGET, add_accident_id, model_input
from src.model_utils import WeightedProbClassifier

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def bundle():
    return joblib.load(ROOT / 'models/best_model.joblib')


@pytest.fixture(scope='module')
def raw():
    return pd.read_csv(ROOT / 'data/train.csv')


def test_outcome_and_id_columns_cannot_change_features(raw):
    sample = raw.head(8).copy()
    changed = sample.copy()
    changed[TARGET] = 'Fatal injury'
    changed['Num'] = -9999
    for c in LEAKAGE_COLS:
        changed[c] = 'changed outcome'
    pd.testing.assert_frame_equal(model_input(sample), model_input(changed))


def test_loaded_model_has_valid_scores_and_consistent_batched_predictions(bundle, raw):
    X = model_input(raw.head(8))
    assert list(X.columns) == MODEL_FEATURES == bundle['features']
    assert set(bundle['model'].classes_) == set(CLASS_ORDER)
    p = bundle['model'].predict_proba(X)
    assert p.shape == (8, 3)
    assert np.isfinite(p).all()
    np.testing.assert_allclose(p.sum(axis=1), 1)
    for weights in bundle['modes'].values():
        est = WeightedProbClassifier(bundle['model'].estimator, weights)
        batched = est.predict(X)
        single = np.concatenate([est.predict(X.iloc[[i]]) for i in range(len(X))])
        np.testing.assert_array_equal(batched, single)


def test_previously_unseen_input_category_does_not_crash(bundle, raw):
    sample = raw.head(1).copy()
    sample['Weather_conditions'] = 'unseen weather category'
    p = bundle['model'].predict_proba(model_input(sample))
    assert np.isfinite(p).all()
    np.testing.assert_allclose(p.sum(axis=1), 1)


def test_accident_groups_are_disjoint_in_outer_and_inner_splits(raw):
    groups = add_accident_id(raw)
    for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(raw, raw[TARGET], groups):
        assert set(groups.iloc[tr]).isdisjoint(groups.iloc[va])
        for inner_tr, inner_va in StratifiedGroupKFold(3, shuffle=True, random_state=123).split(raw.iloc[tr], raw[TARGET].iloc[tr], groups.iloc[tr]):
            assert set(groups.iloc[tr[inner_tr]]).isdisjoint(groups.iloc[tr[inner_va]])


def test_promoted_bundle_matches_measured_report(bundle):
    import json
    result = json.loads((ROOT / 'outputs/model_improvement_report.json').read_text(encoding='utf-8'))
    assert result['promoted']
    assert all(result['promotion_checks'].values())
    assert bundle['model_version'] == 'rf-sqrt-weights-accuracy-constrained-v1'
    assert bundle['default_mode'] == 'Balanced'
    for mode in ['Balanced', 'Safety-first']:
        for metric, value in result['cv_mean']['improved'][mode].items():
            assert bundle['report']['cv'].loc[metric, (mode, 'mean')] == pytest.approx(value)

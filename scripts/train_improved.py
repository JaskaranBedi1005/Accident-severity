"""Reproduce the accuracy improvement without tuning on the held-out partition.

Run from the repository root: python scripts/train_improved.py --promote
Without --promote, the deployable bundle stays under ignored .training/.
The two RF configurations were chosen on the development partition; outer-CV
results are an internal estimate, not a fully nested model-selection estimate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedGroupKFold

from src.features import CLASS_ORDER, TARGET, add_accident_id, model_input
from src.model_utils import WeightedProbClassifier, search_class_weights

WORK = ROOT / '.training'
WORK.mkdir(exist_ok=True)
CLASSES = np.array(sorted(CLASS_ORDER))
CONFIG = {'n_estimators': 300, 'max_depth': 25, 'min_samples_leaf': 3,
          'max_features': 0.5, 'class_weight_rule': 'sqrt_inverse_frequency',
          'random_state': 42, 'n_jobs': 4}
POLICY = {'accuracy_target_on_training_oof': 0.82,
          'minimum_training_oof_recall': {'Serious Injury': 0.10, 'Fatal injury': 0.10},
          'serious_grid': [0.25, 6, 0.125], 'fatal_grid': [0.25, 12, 0.25]}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def new_estimator(original, labels, kind='improved'):
    estimator = clone(original)
    estimator.set_params(clf__n_jobs=4)
    if kind == 'improved':
        counts = pd.Series(labels).value_counts()
        weights = {c: float(np.sqrt(counts.max() / n)) for c, n in counts.items()}
        estimator.set_params(clf__class_weight=weights, clf__min_samples_leaf=3,
                             clf__max_features=0.5)
    return estimator


def probabilities(estimator, X):
    return estimator.predict_proba(X)[:, [list(estimator.classes_).index(c) for c in CLASSES]]


def assert_disjoint(groups, train_idx, valid_idx):
    if set(groups.iloc[train_idx]) & set(groups.iloc[valid_idx]):
        raise ValueError('An accident group crosses the evaluation split')


def oof(original, X, y, groups, kind, splits=3, seed=123):
    proba = np.zeros((len(y), len(CLASSES)))
    seen = np.zeros(len(y), dtype=int)
    for tr, va in StratifiedGroupKFold(n_splits=splits, shuffle=True, random_state=seed).split(X, y, groups):
        assert_disjoint(groups, tr, va)
        est = new_estimator(original, y.iloc[tr], kind).fit(X.iloc[tr], y.iloc[tr])
        proba[va] = probabilities(est, X.iloc[va])
        seen[va] += 1
    assert np.all(seen == 1)
    return proba


def rules(proba, y, kind='improved'):
    if kind == 'original':
        return {m: search_class_weights(proba, y, CLASSES, objective=obj)[0]
                for m, obj in [('Balanced', 'f1_macro'), ('Safety-first', 'balanced_accuracy')]}
    grids = {'Serious Injury': np.arange(0.25, 6.01, 0.125),
             'Fatal injury': np.arange(0.25, 12.01, 0.25)}
    balanced, _ = search_class_weights(
        proba, y, CLASSES, grids=grids,
        accuracy_floor=POLICY['accuracy_target_on_training_oof'],
        min_class_recall=POLICY['minimum_training_oof_recall'])
    safety, _ = search_class_weights(proba, y, CLASSES,
                                      objective='balanced_accuracy', grids=grids)
    return {'Balanced': balanced, 'Safety-first': safety}


def predictions(proba, weights):
    return CLASSES[np.argmax(proba * [weights[c] for c in CLASSES], axis=1)]


def measure(y, pred):
    rec = recall_score(y, pred, labels=CLASS_ORDER, average=None, zero_division=0)
    return {'accuracy': float(accuracy_score(y, pred)),
            'macro F1': float(f1_score(y, pred, average='macro', zero_division=0)),
            'balanced accuracy': float(balanced_accuracy_score(y, pred)),
            'recall Slight': float(rec[0]), 'recall Serious': float(rec[1]),
            'recall Fatal': float(rec[2])}


def validation_row(y, pred):
    m = measure(y, pred)
    return {'accuracy': m['accuracy'],
            'precision (macro)': precision_score(y, pred, average='macro', zero_division=0),
            'recall (macro)': m['balanced accuracy'], 'F1 (macro)': m['macro F1'],
            'recall Serious': m['recall Serious'], 'recall Fatal': m['recall Fatal'],
            'balanced accuracy': m['balanced accuracy'],
            'Fatal predicted': int(np.sum(pred == 'Fatal injury'))}


def main(promote=False):
    start = time.monotonic()
    original_path = ROOT / 'models/original_model.joblib'
    if not original_path.exists():
        original_path = ROOT / 'models/best_model.joblib'
    original_bundle = joblib.load(original_path)
    original = original_bundle['model'].estimator
    raw = pd.read_csv(ROOT / 'data/train.csv')
    X, y, groups = model_input(raw), raw[TARGET], add_accident_id(raw)
    protocol = {'model': CONFIG, 'decision_rules': POLICY,
                'data_sha256': digest(ROOT / 'data/train.csv'),
                'original_model_sha256': digest(original_path),
                'selection': 'Three-fold grouped development OOF; no holdout scores used for selection',
                'outer_split': 'StratifiedGroupKFold(5, shuffle=True, random_state=42)',
                'inner_split': 'StratifiedGroupKFold(3, shuffle=True, random_state=123)',
                'caveat': 'RF settings selected on development rows. CV is an internal estimate with nested threshold fitting, not fully nested hyperparameter selection. The fixed 20% holdout was excluded from model/rule selection.'}
    # Freeze and persist the choice BEFORE evaluating the holdout.
    (WORK / 'frozen_protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    run_key = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()[:16]
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(X, y, groups))
    cv_rows = {k: {m: [] for m in ['Balanced', 'Safety-first']} for k in ['original', 'improved']}
    holdout_rows, holdout_predictions, first_fit = {}, {}, {}
    first_rules = {}
    for fold, (tr, va) in enumerate(folds):
        assert_disjoint(groups, tr, va)
        for kind in ['original', 'improved']:
            cache = WORK / f'{run_key}-{kind}-fold{fold}.joblib'
            if cache.exists():
                fitted_rules, proba = joblib.load(cache)
            else:
                inner_p = oof(original, X.iloc[tr], y.iloc[tr], groups.iloc[tr], kind)
                fitted_rules = rules(inner_p, y.iloc[tr], kind)
                estimator = new_estimator(original, y.iloc[tr], kind).fit(X.iloc[tr], y.iloc[tr])
                proba = probabilities(estimator, X.iloc[va])
                joblib.dump((fitted_rules, proba), cache)
                if fold == 0:
                    first_fit[kind] = estimator
            for mode, weights in fitted_rules.items():
                pred = predictions(proba, weights)
                m = measure(y.iloc[va], pred)
                cv_rows[kind][mode].append(m)
                if fold == 0:
                    holdout_rows[f'{kind} / {mode}'] = m
                    holdout_predictions[f'{kind} / {mode}'] = pred
            if fold == 0:
                first_rules[kind] = fitted_rules
            print(f'Fold {fold+1}/5 {kind}: {json.dumps(cv_rows[kind]["Balanced"][-1])}', flush=True)
    summaries = {kind: pd.concat({m: pd.DataFrame(rows).agg(['mean', 'std']).T
                                 for m, rows in modes.items()}, axis=1)
                 for kind, modes in cv_rows.items()}
    # Compare with exactly the published original validation decision weights too.
    tr, va = folds[0]
    if 'original' not in first_fit:
        first_fit['original'] = new_estimator(original, y.iloc[tr], 'original').fit(X.iloc[tr], y.iloc[tr])
    published = {'Slight Injury': 1., 'Serious Injury': 1.5, 'Fatal injury': 1.}
    old_holdout = predictions(probabilities(first_fit['original'], X.iloc[va]), published)
    holdout_rows['published original / Balanced'] = measure(y.iloc[va], old_holdout)
    result = {**protocol, 'holdout_rows': len(va), 'holdout_class_counts': y.iloc[va].value_counts().to_dict(),
              'holdout': holdout_rows, 'cv_per_fold': cv_rows,
              'cv_mean': {kind: {m: frame[m]['mean'].to_dict() for m in ['Balanced', 'Safety-first']}
                          for kind, frame in summaries.items()},
              'cv_std': {kind: {m: frame[m]['std'].to_dict() for m in ['Balanced', 'Safety-first']}
                         for kind, frame in summaries.items()}}
    old, new = holdout_rows['published original / Balanced'], holdout_rows['improved / Balanced']
    cv_old = result['cv_mean']['original']['Balanced']
    cv_new = result['cv_mean']['improved']['Balanced']
    result['promotion_checks'] = {'holdout_accuracy_improves': new['accuracy'] > old['accuracy'],
                                  'holdout_macro_f1_not_worse': new['macro F1'] >= old['macro F1'],
                                  'both_minority_classes_detected': new['recall Serious'] > 0 and new['recall Fatal'] > 0,
                                  'cv_accuracy_improves': cv_new['accuracy'] > cv_old['accuracy'],
                                  'cv_macro_f1_not_worse': cv_new['macro F1'] >= cv_old['macro F1']}
    report_path = ROOT / 'outputs/model_improvement_report.json'
    report_path.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('PROMOTION CHECKS', result['promotion_checks'], flush=True)
    print('HOLDOUT', json.dumps(holdout_rows, indent=2), flush=True)
    print('CV', json.dumps(result['cv_mean'], indent=2), flush=True)
    if not all(result['promotion_checks'].values()):
        print('Saved model retained: candidate did not satisfy all promotion checks.', flush=True)
        return
    # Deployment rules use OOF predictions of ALL labelled data; evaluation above
    # never applies these globally fitted rules to the evaluation folds.
    all_oof = oof(original, X, y, groups, 'improved', splits=5, seed=42)
    deployed_modes = rules(all_oof, y)
    final_estimator = new_estimator(original, y).fit(X, y)
    final = WeightedProbClassifier(final_estimator, deployed_modes['Balanced'])
    if 'improved' not in first_fit:
        first_fit['improved'] = new_estimator(original, y.iloc[tr]).fit(X.iloc[tr], y.iloc[tr])
    validation_est = WeightedProbClassifier(first_fit['improved'], first_rules['improved']['Balanced'])
    importance = permutation_importance(validation_est, X.iloc[va], y.iloc[va],
                                       scoring='f1_macro', n_repeats=5, random_state=42, n_jobs=1)
    report = dict(original_bundle['report'])
    validation = report['validation'].copy()
    for mode in ['Balanced', 'Safety-first']:
        pred = holdout_predictions[f'improved / {mode}']
        row = validation_row(y.iloc[va], pred)
        validation.loc[f'Improved RF - {mode}', list(row)] = list(row.values())
    report.update({'validation': validation, 'cv': summaries['improved'],
                   'comparison_cv': summaries, 'evaluation_protocol': protocol,
                   'importance': pd.Series(importance.importances_mean, index=X.columns).sort_values(ascending=False),
                   'confusion': {m: confusion_matrix(y.iloc[va], holdout_predictions[f'improved / {m}'], labels=CLASS_ORDER)
                                 for m in ['Balanced', 'Safety-first']},
                   'best_params': final_estimator.get_params()['clf'].get_params(),
                   'n_train': len(y), 'n_val': len(va),
                   'val_counts': y.iloc[va].value_counts().reindex(CLASS_ORDER).to_dict()})
    bundle = {**original_bundle, 'model': final, 'modes': deployed_modes,
              'default_mode': 'Balanced', 'report': report,
              'model_version': 'rf-sqrt-weights-accuracy-constrained-v1'}
    staged = WORK / 'improved_model.joblib'
    joblib.dump(bundle, staged, compress=3)
    X_test = model_input(pd.read_csv(ROOT / 'data/test.csv'))
    proba = probabilities(final_estimator, X_test)
    output = pd.DataFrame({'Num': pd.read_csv(ROOT / 'data/test.csv')['Num']})
    for m, weights in deployed_modes.items():
        output[f'Predicted ({m})'] = predictions(proba, weights)
    for j, c in enumerate(CLASSES):
        output[f'P({c})'] = proba[:, j].round(3)
    output.to_csv(WORK / 'test_predictions.csv', index=False)
    if promote:
        backup = ROOT / 'models/original_model.joblib'
        if not backup.exists():
            shutil.copy2(ROOT / 'models/best_model.joblib', backup)
        shutil.copy2(staged, ROOT / 'models/best_model.joblib')
        shutil.copy2(WORK / 'test_predictions.csv', ROOT / 'outputs/test_predictions.csv')
    result['promoted'] = promote
    result['deployed_modes'] = deployed_modes
    result['elapsed_seconds'] = round(time.monotonic()-start, 1)
    report_path.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(f'Finished in {result["elapsed_seconds"]} seconds. Promoted: {promote}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--promote', action='store_true', help='Replace saved model only if all comparison checks pass')
    main(parser.parse_args().promote)

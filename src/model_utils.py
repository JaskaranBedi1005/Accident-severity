"""Decision-threshold tuning for imbalanced multi-class problems.

A classifier normally predicts the class with the highest probability (argmax).
With 86% "Slight" accidents, "Slight" almost always wins, even when the model
has noticed elevated risk. We multiply each class probability by a weight
(learned on cross-validation data) before taking the argmax, so rare classes
are predicted when their probability is *unusually high*, not only when it is
above 50%.
"""
import itertools

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class WeightedProbClassifier(ClassifierMixin, BaseEstimator):
    """Wraps a fitted probabilistic classifier and re-weights its probabilities."""

    def __init__(self, estimator, class_weights):
        self.estimator = estimator
        self.class_weights = class_weights          # e.g. {"Slight Injury": 1, "Serious Injury": 1.25, ...}
        if hasattr(estimator, "classes_"):        # already-fitted estimator
            self.classes_ = estimator.classes_

    def _w(self):
        return np.array([self.class_weights.get(c, 1.0) for c in self.classes_])

    def fit(self, X, y):
        self.estimator.fit(X, y)
        self.classes_ = self.estimator.classes_
        return self

    def predict_proba(self, X):
        return self.estimator.predict_proba(X)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X) * self._w(), axis=1)]


def search_class_weights(proba, y_true, classes, objective="f1_macro",
                         base_class="Slight Injury", grids=None,
                         accuracy_floor=None, min_class_recall=None):
    """Grid-search probability multipliers that maximise an objective.

    proba     : out-of-fold predicted probabilities (n_samples, n_classes)
    classes   : column order of `proba` (estimator.classes_)
    objective : "f1_macro"          -> best overall balance of precision and recall ("Balanced" mode)
                "balanced_accuracy" -> average recall of the 3 classes, i.e. every class counts
                                       equally, so missing a Fatal accident costs as much as
                                       missing 86x more Slight ones ("Safety-first" mode)

    accuracy_floor is an optional TRAINING-OOF constraint, not a guarantee on
    unseen data. min_class_recall maps class labels to minimum training-OOF
    recalls. All rule selection must happen inside the training partition.
    Raises ValueError when no rule meets the constraints.
    """
    if objective not in {"f1_macro", "balanced_accuracy", "accuracy"}:
        raise ValueError(f"Unsupported objective: {objective}")
    classes = list(classes)
    if len(set(classes)) != len(classes) or base_class not in classes:
        raise ValueError("classes must be unique and include base_class")
    proba = np.asarray(proba, dtype=float)
    y_true = np.asarray(y_true)
    if proba.shape != (len(y_true), len(classes)) or not len(y_true):
        raise ValueError("proba must have one row per label and one column per class")
    if not np.isfinite(proba).all() or (proba < 0).any():
        raise ValueError("proba must contain finite nonnegative scores")
    index = {c: i for i, c in enumerate(classes)}
    if any(c not in index for c in y_true):
        raise ValueError("y_true contains an unknown class")
    encoded = np.array([index[c] for c in y_true])
    n_classes = len(classes)
    min_class_recall = min_class_recall or {}
    if any(c not in index for c in min_class_recall):
        raise ValueError("min_class_recall contains an unknown class")
    others = [c for c in classes if c != base_class]
    grids = grids or {c: np.round(np.arange(0.5, 6.01, 0.25), 2) for c in others}
    best_score, best_w = -1.0, None
    for combo in itertools.product(*(grids[c] for c in others)):
        w = {base_class: 1.0, **{c: float(v) for c, v in zip(others, combo)}}
        if any(not np.isfinite(v) or v <= 0 for v in w.values()):
            raise ValueError("Class weights must be finite and positive")
        pred = np.argmax(proba * np.array([w[c] for c in classes]), axis=1)
        cm = np.bincount(n_classes * encoded + pred,
                         minlength=n_classes ** 2).reshape(n_classes, n_classes)
        hits = cm.diagonal()
        recall = hits / np.maximum(cm.sum(axis=1), 1)
        accuracy = hits.sum() / len(encoded)
        if accuracy_floor is not None and accuracy < accuracy_floor:
            continue
        if any(recall[index[c]] < floor for c, floor in min_class_recall.items()):
            continue
        s = {"accuracy": accuracy,
             "balanced_accuracy": recall.mean(),
             "f1_macro": np.mean(2 * hits / np.maximum(cm.sum(axis=1) + cm.sum(axis=0), 1))}[objective]
        if s > best_score:
            best_score, best_w = s, w
    if best_w is None:
        raise ValueError("No class weights satisfy the requested OOF constraints")
    return best_w, best_score

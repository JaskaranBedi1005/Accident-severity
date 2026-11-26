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
from sklearn.metrics import balanced_accuracy_score, f1_score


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
                         base_class="Slight Injury", grids=None):
    """Grid-search probability multipliers that maximise an objective.

    proba     : out-of-fold predicted probabilities (n_samples, n_classes)
    classes   : column order of `proba` (estimator.classes_)
    objective : "f1_macro"          -> best overall balance of precision and recall ("Balanced" mode)
                "balanced_accuracy" -> average recall of the 3 classes, i.e. every class counts
                                       equally, so missing a Fatal accident costs as much as
                                       missing 86x more Slight ones ("Safety-first" mode)
    """
    score_fn = {"f1_macro": lambda t, p: f1_score(t, p, average="macro"),
                "balanced_accuracy": balanced_accuracy_score}[objective]
    classes = list(classes)
    others = [c for c in classes if c != base_class]
    grids = grids or {c: np.round(np.arange(0.5, 6.01, 0.25), 2) for c in others}
    best_score, best_w = -1.0, None
    for combo in itertools.product(*(grids[c] for c in others)):
        w = {base_class: 1.0, **{c: float(v) for c, v in zip(others, combo)}}
        pred = np.array(classes)[np.argmax(proba * np.array([w[c] for c in classes]), axis=1)]
        s = score_fn(y_true, pred)
        if s > best_score:
            best_score, best_w = s, w
    return best_w, best_score

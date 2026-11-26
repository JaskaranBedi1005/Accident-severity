import itertools

import numpy as np
import pytest
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from src.model_utils import search_class_weights


@pytest.mark.parametrize("objective,scorer", [
    ("f1_macro", lambda y, p: f1_score(y, p, average="macro")),
    ("balanced_accuracy", balanced_accuracy_score),
    ("accuracy", accuracy_score),
])
def test_weight_search_matches_reference_with_non_alphabetical_classes(objective, scorer):
    classes = np.array(["Serious Injury", "Slight Injury", "Fatal injury"])
    rng = np.random.default_rng(51)
    p = rng.dirichlet([2, 7, 1], size=80)
    y = np.resize(classes, 80)
    grids = {"Serious Injury": [0.5, 1, 2], "Fatal injury": [1, 3, 6]}
    best_score, best_weights = -1, None
    for serious, fatal in itertools.product(*grids.values()):
        w = {"Slight Injury": 1, "Serious Injury": serious, "Fatal injury": fatal}
        predicted = classes[(p * [w[c] for c in classes]).argmax(axis=1)]
        score = scorer(y, predicted)
        if score > best_score:
            best_score, best_weights = score, w
    weights, score = search_class_weights(p, y, classes, objective, grids=grids)
    assert weights == best_weights
    assert score == pytest.approx(best_score)


def test_constraints_cannot_silently_return_an_infeasible_rule():
    classes = ["Slight Injury", "Serious Injury", "Fatal injury"]
    p = np.array([[1, 0, 0]] * 3)
    with pytest.raises(ValueError, match="No class weights satisfy"):
        search_class_weights(p, classes, classes, accuracy_floor=0.82,
                             min_class_recall={"Fatal injury": 0.1})


def test_constraints_preserve_minority_class_detection():
    classes = ["Slight Injury", "Serious Injury", "Fatal injury"]
    weights, score = search_class_weights(np.eye(3), classes, classes,
                                         accuracy_floor=0.82,
                                         min_class_recall={"Fatal injury": 0.1, "Serious Injury": 0.1})
    predicted = np.array(classes)[(np.eye(3) * [weights[c] for c in classes]).argmax(axis=1)]
    assert list(predicted) == classes
    assert score == 1


@pytest.mark.parametrize("p,y", [
    ([[0.5, float('nan'), 0.5]], ["Slight Injury"]),
    ([[1, 0, 0]], ["unrecognised"]),
    ([[1, 0]], ["Slight Injury"]),
])
def test_invalid_scores_are_rejected(p, y):
    with pytest.raises(ValueError):
        search_class_weights(p, y, ["Slight Injury", "Serious Injury", "Fatal injury"])

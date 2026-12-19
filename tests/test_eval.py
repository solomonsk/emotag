import numpy as np
import pytest
from src.evaluate import per_label_pr_auc, macro_pr_auc, per_label_f1, macro_f1

Y_TRUE = np.array([[1, 0], [0, 1], [1, 1], [0, 0]])

def test_perfect_scores():
    y_score = np.array([[0.9, 0.1], [0.2, 0.8], [0.7, 0.6], [0.1, 0.2]])
    assert macro_pr_auc(Y_TRUE, y_score, label_ids=[0, 1]) == pytest.approx(1.0)

def test_misranked_positive_lowers_score():
    y_score = np.array([[0.9, 0.1], [0.2, 0.05], [0.7, 0.6], [0.1, 0.2]])
    assert per_label_pr_auc(Y_TRUE, y_score)[1] == pytest.approx(0.75)

def test_label_without_positives_is_nan():
    y_true = np.array([[1, 0], [0, 0]])
    y_score = np.array([[0.9, 0.3], [0.1, 0.2]])
    assert np.isnan(per_label_pr_auc(y_true, y_score)[1])

if __name__ == "__main__":
    test_perfect_scores()
    test_misranked_positive_lowers_score()
    test_label_without_positives_is_nan()
    print("all tests passed")
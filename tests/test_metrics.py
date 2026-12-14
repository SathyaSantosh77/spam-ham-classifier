import numpy as np
import pytest

from spam_classifier.metrics import classification_metrics, compute_metrics


def test_known_counts():
    # 2 true spam found, 1 spam missed, 1 ham wrongly flagged, 4 ham correct
    m = classification_metrics([1, 1, 1, 0, 0, 0, 0, 0], [1, 1, 0, 1, 0, 0, 0, 0])
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)
    assert m["accuracy"] == pytest.approx(6 / 8)


def test_no_spam_predicted_gives_zero_not_an_error():
    assert classification_metrics([1, 0], [0, 0])["precision"] == 0.0


def test_trainer_hook_takes_logits():
    logits = np.array([[2.0, -1.0], [-1.0, 3.0]])
    assert compute_metrics((logits, np.array([0, 1])))["accuracy"] == 1.0

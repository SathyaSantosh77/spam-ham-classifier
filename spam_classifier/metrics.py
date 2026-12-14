"""Accuracy, precision, recall and F1 for the spam class, from labels and predictions (no extra libraries)."""
import numpy as np


def classification_metrics(labels, predictions, positive: int = 1) -> dict:
    labels, predictions = np.asarray(labels), np.asarray(predictions)
    tp = int(((predictions == positive) & (labels == positive)).sum())
    fp = int(((predictions == positive) & (labels != positive)).sum())
    fn = int(((predictions != positive) & (labels == positive)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"accuracy": float((labels == predictions).mean()), "precision": precision, "recall": recall, "f1": f1}


def compute_metrics(eval_preds) -> dict:
    """For transformers.Trainer: logits → class ids → metrics."""
    logits, labels = eval_preds
    return classification_metrics(labels, np.argmax(logits, axis=-1))

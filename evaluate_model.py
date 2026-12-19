"""Score a trained model on the held-out test messages and show the ones it gets wrong.

Usage:
    python evaluate_model.py spam-ham-classifier        # a folder written by train.py

The test messages are the ones train.py kept aside with the same seed. The published model on the Hub was trained on
a different, unseeded split, so its training data overlaps this test set and its score here would be too high.
"""
import argparse

from predict import classify
from spam_classifier.data import LABELS, train_val_test
from spam_classifier.metrics import classification_metrics


def mistakes(rows, predictions):
    """[(true label, predicted label, text)] for every wrong prediction."""
    return [(LABELS[y], label, text) for (text, y), (label, _) in zip(rows, predictions) if LABELS[y] != label]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", help="folder of a model trained with train.py")
    parser.add_argument("--data", default="SMS_Spam.csv")
    parser.add_argument("--seed", type=int, default=42, help="the seed given to train.py")
    args = parser.parse_args()

    from transformers import pipeline

    _, _, rows = train_val_test(args.data, seed=args.seed)
    predictions = classify(pipeline("text-classification", model=args.model), [text for text, _ in rows])
    metrics = classification_metrics([y for _, y in rows], [LABELS.index(label) for label, _ in predictions])
    print(f"{len(rows)} test messages: " + ", ".join(f"{name} {value:.1%}" for name, value in metrics.items()))
    for true, predicted, text in mistakes(rows, predictions):
        print(f"{true} read as {predicted}: {text}")


if __name__ == "__main__":
    main()

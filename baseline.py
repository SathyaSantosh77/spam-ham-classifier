"""A simple baseline on the same test messages as the BERT model: TF-IDF features and logistic regression.

Usage:
    python baseline.py

Runs in a second on a CPU. It shows how much of the score comes from BERT and how much from the task being easy.
"""
import argparse

from spam_classifier.data import train_val_test
from spam_classifier.metrics import classification_metrics


def build_baseline():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    # words and word pairs; balanced weights because only 1 message in 8 is spam
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                         LogisticRegression(class_weight="balanced", max_iter=1000))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="SMS_Spam.csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train, _, test = train_val_test(args.data, seed=args.seed)
    model = build_baseline().fit(*zip(*train))
    metrics = classification_metrics([y for _, y in test], model.predict([text for text, _ in test]))
    print(f"{len(test)} test messages: " + ", ".join(f"{name} {value:.1%}" for name, value in metrics.items()))


if __name__ == "__main__":
    main()

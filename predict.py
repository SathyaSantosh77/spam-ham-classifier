"""Classify one or more messages as spam or ham with the fine-tuned model from the Hugging Face Hub.

Usage:
    python predict.py "Congratulations! You won a free gift card!" "See you at 6?"
"""
import sys

from transformers import pipeline

MODEL = "Sathya77/spam-ham-classifier"


def main(messages):
    if not messages:
        print(__doc__)
        return 1
    classifier = pipeline("text-classification", model=MODEL)
    for message, result in zip(messages, classifier(messages)):
        print(f"{result['label']:>4}  {result['score']:.3f}  {message}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

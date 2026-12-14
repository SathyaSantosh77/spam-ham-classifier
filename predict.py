"""Classify one or more messages as spam or ham with the fine-tuned model from the Hugging Face Hub.

Usage:
    python predict.py "Congratulations! You won a free gift card!" "See you at 6?"
    python predict.py --file messages.txt      # one message per line
"""
import sys

from transformers import pipeline

MODEL = "Sathya77/spam-ham-classifier"


def read_messages(args):
    """Messages from the command line, or one per non-empty line of --file."""
    if len(args) == 2 and args[0] == "--file":
        with open(args[1], encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]
    return args


def main(messages):
    messages = read_messages(messages)
    if not messages:
        print(__doc__)
        return 1
    classifier = pipeline("text-classification", model=MODEL)
    for message, result in zip(messages, classifier(messages)):
        print(f"{result['label']:>4}  {result['score']:.3f}  {message}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""Classify one or more messages as spam or ham with the fine-tuned model from the Hugging Face Hub.

Usage:
    python predict.py "Congratulations! You won a free gift card!" "See you at 6?"
    python predict.py --file messages.txt      # one message per line
"""
import sys

MODEL = "Sathya77/spam-ham-classifier"
# the published model's config has no label names, so the pipeline returns LABEL_0 / LABEL_1
NAMES = {"LABEL_0": "ham", "LABEL_1": "spam"}


def label_name(label: str) -> str:
    return NAMES.get(label, label)


def read_messages(args):
    """Messages from the command line, or one per non-empty line of --file."""
    if len(args) == 2 and args[0] == "--file":
        with open(args[1], encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]
    return args


def classify(classifier, messages):
    """[(ham/spam, score)] for each message. Messages over BERT's 512-token limit are cut instead of crashing."""
    return [(label_name(r["label"]), r["score"]) for r in classifier(list(messages), truncation=True)]


def main(messages):
    messages = read_messages(messages)
    if not messages:
        print(__doc__)
        return 1
    from transformers import pipeline  # imported here so the helpers above work without transformers

    classifier = pipeline("text-classification", model=MODEL)
    for message, (label, score) in zip(messages, classify(classifier, messages)):
        print(f"{label:>4}  {score:.3f}  {message}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

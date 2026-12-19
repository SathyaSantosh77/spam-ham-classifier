"""Classify one or more messages as spam or ham with the fine-tuned model from the Hugging Face Hub.

Usage:
    python predict.py "Congratulations! You won a free gift card!" "See you at 6?"
    python predict.py --file messages.txt                 # one message per line
    python predict.py --model spam-ham-classifier "..."   # a folder written by train.py
"""
import argparse
from pathlib import Path

MODEL = "Sathya77/spam-ham-classifier"
# the published model's config has no label names, so the pipeline returns LABEL_0 / LABEL_1
NAMES = {"LABEL_0": "ham", "LABEL_1": "spam"}


def label_name(label: str) -> str:
    return NAMES.get(label, label)


def read_messages(messages, file=None) -> list[str]:
    """The messages from the command line, then one per non-empty line of `file`."""
    messages = list(messages)
    if file is not None:
        lines = Path(file).read_text(encoding="utf-8").splitlines()
        messages += [line.strip() for line in lines if line.strip()]
    return messages


def classify(classifier, messages):
    """[(ham/spam, score)] for each message. Messages over BERT's 512-token limit are cut instead of crashing."""
    return [(label_name(r["label"]), r["score"]) for r in classifier(list(messages), truncation=True)]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("messages", nargs="*")
    parser.add_argument("--file", help="text file with one message per line")
    parser.add_argument("--model", default=MODEL, help="a Hub repo or a local folder (default: %(default)s)")
    args = parser.parse_args(argv)
    if args.file and not Path(args.file).is_file():
        parser.error(f"no such file: {args.file}")
    messages = read_messages(args.messages, args.file)
    if not messages:
        parser.error("give at least one message, or --file")
    from transformers import pipeline  # imported here so the helpers above work without transformers

    classifier = pipeline("text-classification", model=args.model)
    for message, (label, score) in zip(messages, classify(classifier, messages)):
        print(f"{label:>4}  {score:.3f}  {message}")


if __name__ == "__main__":
    main()

"""Loading and cleaning the SMS Spam Collection CSV, and a reproducible stratified split."""
import csv
import html
import random

LABELS = ["ham", "spam"]          # index = class id used by the model


def load_messages(path: str = "SMS_Spam.csv"):
    """[(text, label_id)] from a CSV with columns Label, Sentence (an optional UTF-8 BOM is handled)."""
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            rows.append((clean_text(row["Sentence"]), LABELS.index(row["Label"].strip().lower())))
    return rows


def clean_text(text: str) -> str:
    """Undo HTML escaping (the raw data has &lt; and &amp;) and trim spaces. Case is kept: the model is cased."""
    return html.unescape(text).strip()


def stratified_split(rows, test_size: float = 0.2, seed: int = 42):
    """Split into (train, test) keeping the ham/spam ratio the same in both, reproducibly."""
    rng = random.Random(seed)
    train, test = [], []
    for label in range(len(LABELS)):
        group = [r for r in rows if r[1] == label]
        rng.shuffle(group)
        cut = round(len(group) * test_size)
        test += group[:cut]
        train += group[cut:]
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test

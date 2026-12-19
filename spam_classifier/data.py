"""Loading and cleaning the SMS Spam Collection CSV, and a reproducible stratified split."""
import csv
import html
import random

LABELS = ["ham", "spam"]          # index = class id used by the model


def load_messages(path: str = "SMS_Spam.csv"):
    """[(text, label_id)] from a CSV with columns Label, Sentence (an optional UTF-8 BOM is handled)."""
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = {"Label", "Sentence"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing column(s) {', '.join(sorted(missing))}")
        for row in reader:
            label = (row["Label"] or "").strip().lower()
            if label not in LABELS:
                raise ValueError(f"{path}, line {reader.line_num}: label must be ham or spam, not {row['Label']!r}")
            rows.append((clean_text(row["Sentence"] or ""), LABELS.index(label)))
    return rows


def clean_text(text: str) -> str:
    """Undo HTML escaping (the raw data has &lt; and &amp;) and trim spaces. Case is kept: the model is cased."""
    return html.unescape(text).strip()


def drop_duplicates(rows):
    """Keep the first copy of each message. 414 of the 5,574 messages are repeats, and without this the same text
    lands in both the training and the test set, which makes the test score look better than it is."""
    return list(dict.fromkeys(rows))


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


def train_val_test(path: str = "SMS_Spam.csv", seed: int = 42):
    """The split used everywhere: repeats removed, 20% test, then 20% of the rest for validation."""
    train, test = stratified_split(drop_duplicates(load_messages(path)), seed=seed)
    train, validation = stratified_split(train, seed=seed)
    return train, validation, test

from pathlib import Path

import pytest

from spam_classifier.data import LABELS, clean_text, drop_duplicates, load_messages, stratified_split, train_val_test

CSV = Path(__file__).resolve().parents[1] / "SMS_Spam.csv"


def test_the_real_csv_loads_with_the_bom_header():
    rows = load_messages(CSV)
    assert len(rows) == 5574
    assert sum(1 for _, label in rows if label == LABELS.index("spam")) == 747


def test_html_entities_are_unescaped_and_case_is_kept():
    assert clean_text("  Hi &lt;3 &amp; BYE ") == "Hi <3 & BYE"


def test_split_keeps_the_class_ratio_and_is_reproducible():
    rows = [(f"m{i}", 1 if i % 10 == 0 else 0) for i in range(1000)]
    train, test = stratified_split(rows, test_size=0.2, seed=1)
    assert len(test) == 200 and sum(label for _, label in test) == 20
    assert stratified_split(rows, seed=1) == stratified_split(rows, seed=1)
    assert not set(train) & set(test)


def test_no_message_is_in_both_the_training_and_the_test_set():
    rows = load_messages(CSV)
    assert set.intersection(*map(set, stratified_split(rows)))            # the raw data leaks
    unique = drop_duplicates(rows)
    assert len(unique) == 5160
    assert not set.intersection(*map(set, stratified_split(unique)))


@pytest.mark.parametrize("text, message", [
    ("Label,Text\nham,hi\n", "missing column.*Sentence"),
    ("Label,Sentence\nham,hi\njunk,hello\n", "line 3: label must be ham or spam, not 'junk'"),
])
def test_a_bad_csv_is_explained(tmp_path, text, message):
    path = tmp_path / "data.csv"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_messages(path)


def test_the_three_parts_are_separate_and_cover_every_message():
    parts = [set(part) for part in train_val_test(CSV)]
    assert [len(part) for part in parts] == [3302, 826, 1032]
    assert len(set.union(*parts)) == 5160

import pytest

import predict


def test_messages_come_from_the_arguments():
    assert predict.read_messages(["hi", "free prize"]) == ["hi", "free prize"]


def test_messages_come_from_a_file_one_per_line(tmp_path):
    f = tmp_path / "m.txt"
    f.write_text("hello\n\nWIN NOW\n", encoding="utf-8")
    assert predict.read_messages(["first"], f) == ["first", "hello", "WIN NOW"]


def test_raw_labels_are_shown_as_ham_and_spam():
    assert predict.label_name("LABEL_0") == "ham" and predict.label_name("LABEL_1") == "spam"
    assert predict.label_name("spam") == "spam"


def test_long_messages_are_truncated_and_labels_are_readable():
    def classifier(messages, truncation=False):
        assert truncation, "a message over 512 tokens would crash the model"
        return [{"label": "LABEL_1", "score": 0.9} for _ in messages]

    assert predict.classify(classifier, ["free " * 600]) == [("spam", 0.9)]


@pytest.mark.parametrize("argv, message", [([], "at least one message"), (["--file", "nowhere.txt"], "no such file")])
def test_bad_arguments_are_explained(argv, message, capsys):
    with pytest.raises(SystemExit):
        predict.main(argv)
    assert message in capsys.readouterr().err

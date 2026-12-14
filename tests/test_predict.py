import predict


def test_messages_come_from_the_arguments():
    assert predict.read_messages(["hi", "free prize"]) == ["hi", "free prize"]


def test_messages_come_from_a_file_one_per_line(tmp_path):
    f = tmp_path / "m.txt"
    f.write_text("hello\n\nWIN NOW\n", encoding="utf-8")
    assert predict.read_messages(["--file", str(f)]) == ["hello", "WIN NOW"]

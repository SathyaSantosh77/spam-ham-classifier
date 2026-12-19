from evaluate_model import mistakes


def test_only_wrong_predictions_are_listed():
    rows = [("hi", 0), ("WIN", 1), ("free?", 0)]
    predictions = [("ham", 0.9), ("ham", 0.6), ("spam", 0.7)]
    assert mistakes(rows, predictions) == [("spam", "ham", "WIN"), ("ham", "spam", "free?")]

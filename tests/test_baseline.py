import pytest

pytest.importorskip("sklearn")


def test_the_baseline_learns_an_obvious_pattern():
    from baseline import build_baseline

    texts = ["win a free prize now", "free cash prize", "see you at lunch", "call me later tonight"] * 5
    model = build_baseline().fit(texts, [1, 1, 0, 0] * 5)
    assert model.predict(["free prize", "see you later"]).tolist() == [1, 0]

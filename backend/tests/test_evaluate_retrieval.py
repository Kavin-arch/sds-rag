from evaluate_retrieval import evaluate_cases


def test_evaluation_reports_hit_rate_and_reciprocal_rank(monkeypatch):
    rows = [
        {"metadata": {"document": "a.pdf", "section": 1}},
        {"metadata": {"document": "a.pdf", "section": 8}},
    ]
    monkeypatch.setattr("evaluate_retrieval.retrieve", lambda *args: rows)

    report = evaluate_cases([{"question": "PPE?", "expected_sections": [8]}], k=2)

    assert report["hit_rate"] == 1
    assert report["mrr"] == 0.5
    assert report["cases"][0]["retrieved"][1]["section"] == 8


def test_evaluation_rejects_empty_dataset():
    import pytest

    with pytest.raises(ValueError, match="at least one"):
        evaluate_cases([])

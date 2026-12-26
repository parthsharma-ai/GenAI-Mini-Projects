
import pytest
import torch

import src.bertscore_evaluator as module
from src.bertscore_evaluator import BERTScoreEvaluator


@pytest.fixture
def evaluator():
    return BERTScoreEvaluator(device="cpu")


def test_initialization(evaluator):
    assert evaluator.model_type == "distilbert-base-uncased"
    assert evaluator.device == "cpu"


def test_invalid_model_type():
    with pytest.raises(ValueError):
        BERTScoreEvaluator(model_type="")


def test_invalid_device():
    with pytest.raises(ValueError):
        BERTScoreEvaluator(device="tpu")


def test_cuda_unavailable(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError):
        BERTScoreEvaluator(device="cuda")


def test_invalid_batch_size():
    with pytest.raises(ValueError):
        BERTScoreEvaluator(batch_size=0)


def test_evaluate_batch(monkeypatch, evaluator):
    def fake_score(cands, refs, **kwargs):
        return (
            torch.tensor([0.9, 0.8]),
            torch.tensor([0.85, 0.75]),
            torch.tensor([0.87, 0.77])
        )

    monkeypatch.setattr(module, "score", fake_score)

    results = evaluator.evaluate_batch(
        ["Reference one", "Reference two"],
        ["Response one", "Response two"]
    )

    assert len(results) == 2
    assert results[0]["precision"] == pytest.approx(0.9)
    assert results[0]["recall"] == pytest.approx(0.85)
    assert results[0]["f1"] == pytest.approx(0.87)


def test_evaluate_single(monkeypatch, evaluator):
    def fake_score(cands, refs, **kwargs):
        return (
            torch.tensor([0.9]),
            torch.tensor([0.8]),
            torch.tensor([0.85])
        )

    monkeypatch.setattr(module, "score", fake_score)

    result = evaluator.evaluate("Reference", "Response")

    assert result["f1"] == pytest.approx(0.85)


def test_batch_length_mismatch(evaluator):
    with pytest.raises(ValueError):
        evaluator.evaluate_batch(["A"], ["A", "B"])


def test_empty_batch(evaluator):
    with pytest.raises(ValueError):
        evaluator.evaluate_batch([], [])


def test_invalid_reference(evaluator):
    with pytest.raises(ValueError):
        evaluator.evaluate_batch([""], ["Response"])


def test_invalid_response(evaluator):
    with pytest.raises(ValueError):
        evaluator.evaluate_batch(["Reference"], [""])


def test_multiple_references(monkeypatch, evaluator):
    def fake_score(cands, refs, **kwargs):
        assert refs == ["Reference one"]
        return (
            torch.tensor([0.9]),
            torch.tensor([0.8]),
            torch.tensor([0.85])
        )

    monkeypatch.setattr(module, "score", fake_score)

    result = evaluator.evaluate_multiple_references(
        ["Reference one", "Reference two"],
        "Generated response"
    )

    assert result["f1"] == pytest.approx(0.85)


def test_empty_multiple_references(evaluator):
    with pytest.raises(ValueError):
        evaluator.evaluate_multiple_references([], "Response")


def test_invalid_multiple_reference(evaluator):
    with pytest.raises(ValueError):
        evaluator.evaluate_multiple_references(
            ["Reference", ""],
            "Response"
        )


def test_invalid_multiple_response(evaluator):
    with pytest.raises(ValueError):
        evaluator.evaluate_multiple_references(
            ["Reference"],
            ""
        )

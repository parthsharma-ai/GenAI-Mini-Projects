
import numpy as np
import pytest
import torch

import src.semantic_similarity as module
from src.semantic_similarity import SemanticSimilarityEvaluator


class FakeSentenceTransformer:
    def __init__(self, model_name, device):
        self.model_name = model_name
        self.device = device

    def encode(
        self,
        texts,
        batch_size,
        convert_to_numpy,
        normalize_embeddings,
        show_progress_bar
    ):
        vectors = {
            "reference": [1.0, 0.0],
            "response": [1.0, 0.0],
            "different": [0.0, 1.0],
            "another": [0.5, 0.5]
        }

        return np.array([
            vectors.get(text, [0.5, 0.5])
            for text in texts
        ])


@pytest.fixture
def evaluator(monkeypatch):
    monkeypatch.setattr(
        module,
        "SentenceTransformer",
        FakeSentenceTransformer
    )

    return SemanticSimilarityEvaluator(device="cpu")


def test_initialization(evaluator):
    assert evaluator.model_name == "all-MiniLM-L6-v2"
    assert evaluator.device == "cpu"


def test_invalid_model_name():
    with pytest.raises(ValueError):
        SemanticSimilarityEvaluator(model_name="")


def test_invalid_device():
    with pytest.raises(ValueError):
        SemanticSimilarityEvaluator(device="tpu")


def test_cuda_unavailable(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError):
        SemanticSimilarityEvaluator(device="cuda")


def test_invalid_batch_size():
    with pytest.raises(ValueError):
        SemanticSimilarityEvaluator(batch_size=0)


def test_load_model(evaluator):
    model = evaluator.load_model()

    assert isinstance(model, FakeSentenceTransformer)


def test_encode(evaluator):
    embeddings = evaluator.encode(["reference", "response"])

    assert embeddings.shape == (2, 2)


def test_encode_empty(evaluator):
    with pytest.raises(ValueError):
        evaluator.encode([])


def test_encode_invalid_text(evaluator):
    with pytest.raises(ValueError):
        evaluator.encode(["reference", ""])


def test_identical_semantic_similarity(evaluator):
    result = evaluator.evaluate("reference", "response")

    assert result["semantic_similarity"] == pytest.approx(1.0)


def test_different_semantic_similarity(evaluator):
    result = evaluator.evaluate("reference", "different")

    assert result["semantic_similarity"] == pytest.approx(0.0)


def test_invalid_reference(evaluator):
    with pytest.raises(ValueError):
        evaluator.evaluate("", "response")


def test_invalid_response(evaluator):
    with pytest.raises(ValueError):
        evaluator.evaluate("reference", "")


def test_batch_evaluation(evaluator):
    results = evaluator.evaluate_batch(
        ["reference", "reference"],
        ["response", "different"]
    )

    assert len(results) == 2
    assert results[0]["semantic_similarity"] == pytest.approx(1.0)


def test_batch_length_mismatch(evaluator):
    with pytest.raises(ValueError):
        evaluator.evaluate_batch(
            ["reference"],
            ["response", "different"]
        )


def test_empty_batch(evaluator):
    with pytest.raises(ValueError):
        evaluator.evaluate_batch([], [])


def test_multiple_references(evaluator):
    result = evaluator.evaluate_multiple_references(
        ["reference", "different"],
        "response"
    )

    assert result["maximum_similarity"] == pytest.approx(1.0)
    assert result["average_similarity"] == pytest.approx(0.5)


def test_multiple_references_empty(evaluator):
    with pytest.raises(ValueError):
        evaluator.evaluate_multiple_references([], "response")


def test_multiple_references_invalid_response(evaluator):
    with pytest.raises(ValueError):
        evaluator.evaluate_multiple_references(
            ["reference"],
            ""
        )

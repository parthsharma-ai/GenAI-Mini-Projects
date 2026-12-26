
import pytest

from src.bleu_rouge_evaluator import BleuRougeEvaluator


@pytest.fixture
def evaluator():
    return BleuRougeEvaluator()


def test_tokenize(evaluator):
    assert evaluator.tokenize("Hello, World!") == ["hello", "world"]


def test_invalid_tokenize(evaluator):
    with pytest.raises(ValueError):
        evaluator.tokenize(123)


def test_bleu_identical(evaluator):
    score = evaluator.bleu_score(
        "Machine learning is useful",
        "Machine learning is useful"
    )
    assert score == pytest.approx(1.0)


def test_bleu_empty(evaluator):
    assert evaluator.bleu_score("", "AI is useful") == 0.0


def test_bleu_scores(evaluator):
    result = evaluator.bleu_scores(
        "Machine learning is useful",
        "Machine learning is useful"
    )

    assert set(result.keys()) == {
        "bleu", "bleu_1", "bleu_2", "bleu_3", "bleu_4"
    }


def test_bleu_scores_range(evaluator):
    result = evaluator.bleu_scores(
        "AI is useful for everyone",
        "AI is helpful for people"
    )

    for score in result.values():
        assert 0 <= score <= 1


def test_rouge_identical(evaluator):
    result = evaluator.rouge_scores(
        "Artificial intelligence is useful",
        "Artificial intelligence is useful"
    )

    assert result["rouge1"]["f1"] == pytest.approx(1.0)
    assert result["rouge2"]["f1"] == pytest.approx(1.0)
    assert result["rougeL"]["f1"] == pytest.approx(1.0)


def test_rouge_empty(evaluator):
    result = evaluator.rouge_scores("", "AI")

    assert result["rouge1"]["f1"] == 0.0


def test_rouge_structure(evaluator):
    result = evaluator.rouge_scores(
        "AI helps people",
        "AI supports people"
    )

    for metric in ("rouge1", "rouge2", "rougeL"):
        assert set(result[metric]) == {
            "precision", "recall", "f1"
        }


def test_evaluate(evaluator):
    result = evaluator.evaluate(
        "Python is a programming language",
        "Python is a programming language"
    )

    assert "bleu" in result
    assert "rouge" in result


def test_evaluate_batch(evaluator):
    results = evaluator.evaluate_batch(
        ["AI is useful", "Python is popular"],
        ["AI is helpful", "Python is popular"]
    )

    assert len(results) == 2


def test_batch_mismatch(evaluator):
    with pytest.raises(ValueError):
        evaluator.evaluate_batch(["AI"], ["AI", "ML"])


def test_multiple_references(evaluator):
    score = evaluator.evaluate_multiple_references(
        [
            "AI helps machines learn",
            "Artificial intelligence enables machine learning"
        ],
        "AI helps machines learn"
    )

    assert score == pytest.approx(1.0)


def test_multiple_references_empty(evaluator):
    with pytest.raises(ValueError):
        evaluator.evaluate_multiple_references([], "AI")


def test_multiple_references_invalid(evaluator):
    score = evaluator.evaluate_multiple_references(
        ["", None],
        "AI is useful"
    )

    assert score == 0.0

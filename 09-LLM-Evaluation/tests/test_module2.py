
import pytest

from src.text_similarity import TextSimilarity


@pytest.fixture
def evaluator():
    return TextSimilarity()


def test_clean_text(evaluator):
    assert evaluator.clean_text(" Hello, WORLD! ") == "hello world"


def test_invalid_text(evaluator):
    with pytest.raises(ValueError):
        evaluator.clean_text(123)


def test_exact_match(evaluator):
    assert evaluator.exact_match("Hello World", "hello world!") == 1


def test_exact_match_different(evaluator):
    assert evaluator.exact_match("Hello", "World") == 0


def test_jaccard_identical(evaluator):
    assert evaluator.jaccard_similarity("AI is useful", "AI is useful") == 1.0


def test_jaccard_different(evaluator):
    assert evaluator.jaccard_similarity("apple", "banana") == 0.0


def test_jaccard_partial(evaluator):
    score = evaluator.jaccard_similarity("AI is useful", "AI is powerful")
    assert 0 < score < 1


def test_word_overlap(evaluator):
    score = evaluator.word_overlap("AI helps humans", "AI helps everyone")
    assert score == pytest.approx(2 / 3)


def test_cosine_similarity_identical(evaluator):
    score = evaluator.cosine_similarity_score("machine learning", "machine learning")
    assert score == pytest.approx(1.0)


def test_cosine_similarity_empty(evaluator):
    assert evaluator.cosine_similarity_score("", "AI") == 0.0


def test_character_similarity(evaluator):
    score = evaluator.character_similarity("hello world", "hello worlds")
    assert 0 < score < 1


def test_evaluate(evaluator):
    result = evaluator.evaluate("AI is useful", "AI is helpful")

    assert "exact_match" in result
    assert "jaccard_similarity" in result
    assert "word_overlap" in result
    assert "cosine_similarity" in result
    assert "character_similarity" in result


def test_evaluate_batch(evaluator):
    results = evaluator.evaluate_batch(
        ["AI is useful", "Python is popular"],
        ["AI is helpful", "Python is popular"]
    )

    assert len(results) == 2


def test_batch_length_mismatch(evaluator):
    with pytest.raises(ValueError):
        evaluator.evaluate_batch(["AI"], ["AI", "ML"])


def test_similarity_scores_in_range(evaluator):
    result = evaluator.evaluate("AI is powerful", "AI is useful")

    for score in result.values():
        assert 0 <= score <= 1


import pytest

from src.faithfulness_evaluator import FaithfulnessEvaluator


@pytest.fixture
def evaluator():
    return FaithfulnessEvaluator()


@pytest.fixture
def sample_context():
    return (
        "The Eiffel Tower is located in Paris. "
        "It was completed in 1889 and is made of iron."
    )


def test_initialization(evaluator):
    assert evaluator.threshold == 0.5


def test_custom_threshold():
    evaluator = FaithfulnessEvaluator(threshold=0.7)
    assert evaluator.threshold == 0.7


@pytest.mark.parametrize("threshold", [0, -0.1, 1.1, "0.5", True])
def test_invalid_threshold(threshold):
    with pytest.raises(ValueError):
        FaithfulnessEvaluator(threshold=threshold)


def test_evaluate_supported_response(evaluator, sample_context):
    response = "The Eiffel Tower is located in Paris."

    result = evaluator.evaluate(sample_context, response)

    assert result["total_sentences"] == 1
    assert result["faithfulness_score"] == 1.0
    assert result["hallucination_score"] == 0.0
    assert result["hallucination_detected"] is False


def test_evaluate_unsupported_response(evaluator, sample_context):
    response = "The Eiffel Tower is located in Tokyo."

    result = evaluator.evaluate(sample_context, response)

    assert result["hallucination_detected"] is True
    assert len(result["unsupported_sentences"]) == 1


def test_mixed_supported_and_unsupported(evaluator, sample_context):
    response = (
        "The Eiffel Tower is located in Paris. "
        "The Eiffel Tower is located in Tokyo."
    )

    result = evaluator.evaluate(sample_context, response)

    assert result["total_sentences"] == 2
    assert len(result["supported_sentences"]) == 1
    assert len(result["unsupported_sentences"]) == 1
    assert result["faithfulness_score"] == 0.5
    assert result["hallucination_score"] == 0.5


def test_sentence_results_structure(evaluator, sample_context):
    result = evaluator.evaluate(
        sample_context,
        "The Eiffel Tower is located in Paris."
    )

    sentence_result = result["sentence_results"][0]

    assert "sentence" in sentence_result
    assert "support_score" in sentence_result
    assert "supported" in sentence_result


def test_scores_are_between_zero_and_one(evaluator, sample_context):
    result = evaluator.evaluate(
        sample_context,
        "The Eiffel Tower is in Paris. It is on Mars."
    )

    assert 0 <= result["faithfulness_score"] <= 1
    assert 0 <= result["hallucination_score"] <= 1


def test_scores_sum_to_one(evaluator, sample_context):
    result = evaluator.evaluate(
        sample_context,
        "The Eiffel Tower is in Paris. It is on Mars."
    )

    assert (
        result["faithfulness_score"]
        + result["hallucination_score"]
    ) == 1.0


def test_multiple_sentences(evaluator, sample_context):
    response = (
        "The Eiffel Tower is located in Paris. "
        "It was completed in 1889."
    )

    result = evaluator.evaluate(sample_context, response)

    assert result["total_sentences"] == 2


def test_custom_threshold_changes_support_decision():
    context = "Python is a programming language."

    response = "Python is a popular programming language."

    strict = FaithfulnessEvaluator(threshold=0.9)
    relaxed = FaithfulnessEvaluator(threshold=0.5)

    strict_result = strict.evaluate(context, response)
    relaxed_result = relaxed.evaluate(context, response)

    assert strict_result["sentence_results"][0]["supported"] is False
    assert relaxed_result["sentence_results"][0]["supported"] is True


@pytest.mark.parametrize(
    "context,response",
    [
        ("", "A response."),
        ("Some context.", ""),
        ("   ", "A response."),
        ("Some context.", "   ")
    ]
)
def test_empty_input_validation(evaluator, context, response):
    with pytest.raises(ValueError):
        evaluator.evaluate(context, response)


def test_context_without_meaningful_words(evaluator):
    with pytest.raises(ValueError):
        evaluator.evaluate("the is a and", "A response.")


def test_batch_evaluation(evaluator):
    contexts = [
        "Python is a programming language.",
        "The Earth revolves around the Sun."
    ]

    responses = [
        "Python is a programming language.",
        "The Earth revolves around the Sun."
    ]

    results = evaluator.evaluate_batch(contexts, responses)

    assert len(results) == 2
    assert all(item["faithfulness_score"] == 1.0 for item in results)


def test_batch_length_mismatch(evaluator):
    with pytest.raises(ValueError):
        evaluator.evaluate_batch(
            ["Context one.", "Context two."],
            ["Response one."]
        )


def test_batch_empty_input(evaluator):
    with pytest.raises(ValueError):
        evaluator.evaluate_batch([], [])


def test_batch_invalid_type(evaluator):
    with pytest.raises(ValueError):
        evaluator.evaluate_batch("context", ["response"])


def test_unsupported_sentences_are_returned(evaluator, sample_context):
    response = "The Eiffel Tower is located in Tokyo."

    result = evaluator.evaluate(sample_context, response)

    assert response in result["unsupported_sentences"]


def test_sentence_splitting(evaluator, sample_context):
    response = "The Eiffel Tower is in Paris.\nIt was completed in 1889."

    result = evaluator.evaluate(sample_context, response)

    assert result["total_sentences"] == 2


import json
import pytest

from unittest.mock import MagicMock

from src.llm_judge import LLMJudge


@pytest.fixture
def judge(monkeypatch):
    import src.llm_judge as module

    mock_client = MagicMock()
    mock_client.models.generate_content.return_value.text = json.dumps({
        "accuracy": 9,
        "relevance": 8,
        "completeness": 9,
        "clarity": 8,
        "overall_score": 8.5,
        "reasoning": "The response is accurate and relevant."
    })

    monkeypatch.setattr(
        module.genai,
        "Client",
        lambda api_key: mock_client
    )

    instance = LLMJudge(api_key="test-key")
    return instance


def test_initialization(judge):
    assert judge.model_name == "gemini-2.5-flash"


def test_missing_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(ValueError):
        LLMJudge(api_key=None)


def test_build_prompt(judge):
    prompt = judge.build_prompt(
        "What is AI?",
        "AI enables intelligent machines.",
        "AI allows machines to perform intelligent tasks."
    )

    assert "What is AI?" in prompt
    assert "Reference Answer" in prompt
    assert "Generated Response" in prompt


def test_parse_valid_response(judge):
    data = {
        "accuracy": 9,
        "relevance": 8,
        "completeness": 9,
        "clarity": 8,
        "overall_score": 8.5,
        "reasoning": "Good response."
    }

    result = judge.parse_response(json.dumps(data))

    assert result["overall_score"] == 8.5


def test_parse_markdown_json(judge):
    data = {
        "accuracy": 9,
        "relevance": 8,
        "completeness": 9,
        "clarity": 8,
        "overall_score": 8.5,
        "reasoning": "Good response."
    }

    text = "```json\n" + json.dumps(data) + "\n```"

    assert judge.parse_response(text)["accuracy"] == 9


def test_invalid_json(judge):
    with pytest.raises(ValueError):
        judge.parse_response("not json")


def test_missing_field(judge):
    with pytest.raises(ValueError):
        judge.parse_response(json.dumps({"accuracy": 9}))


def test_score_out_of_range(judge):
    data = {
        "accuracy": 11,
        "relevance": 8,
        "completeness": 9,
        "clarity": 8,
        "overall_score": 8.5,
        "reasoning": "Good."
    }

    with pytest.raises(ValueError):
        judge.parse_response(json.dumps(data))


def test_boolean_score_rejected(judge):
    data = {
        "accuracy": True,
        "relevance": 8,
        "completeness": 9,
        "clarity": 8,
        "overall_score": 8.5,
        "reasoning": "Good."
    }

    with pytest.raises(ValueError):
        judge.parse_response(json.dumps(data))


def test_evaluate(judge):
    result = judge.evaluate(
        "What is AI?",
        "AI enables intelligent machines.",
        "AI helps machines perform intelligent tasks."
    )

    assert result["accuracy"] == 9
    assert result["overall_score"] == 8.5


def test_invalid_question(judge):
    with pytest.raises(ValueError):
        judge.evaluate("", "Reference", "Response")


def test_invalid_reference(judge):
    with pytest.raises(ValueError):
        judge.evaluate("Question", "", "Response")


def test_invalid_response(judge):
    with pytest.raises(ValueError):
        judge.evaluate("Question", "Reference", "")


def test_batch_evaluation(judge):
    results = judge.evaluate_batch(
        ["Question 1", "Question 2"],
        ["Reference 1", "Reference 2"],
        ["Response 1", "Response 2"]
    )

    assert len(results) == 2


def test_batch_length_mismatch(judge):
    with pytest.raises(ValueError):
        judge.evaluate_batch(
            ["Question"],
            ["Reference", "Another reference"],
            ["Response"]
        )


def test_empty_batch(judge):
    with pytest.raises(ValueError):
        judge.evaluate_batch([], [], [])

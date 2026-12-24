
import pytest

from src.query_rewriter import QueryRewriter


class FakeResponse:
    def __init__(self, text):
        self.text = text


class FakeModel:
    def __init__(self, response="What are the advantages of RAG?"):
        self.response = response
        self.last_prompt = None
        self.call_count = 0

    def generate_content(self, prompt):
        self.last_prompt = prompt
        self.call_count += 1
        return FakeResponse(self.response)


@pytest.fixture
def history():
    return [
        {"role": "user", "content": "What is RAG?"},
        {
            "role": "assistant",
            "content": "RAG stands for Retrieval-Augmented Generation.",
        },
    ]


@pytest.fixture
def model():
    return FakeModel()


@pytest.fixture
def rewriter(model):
    return QueryRewriter(model=model)


def test_initialization():
    rewriter = QueryRewriter()
    assert rewriter.model is None
    assert rewriter.max_history_messages == 10


def test_custom_history_limit():
    rewriter = QueryRewriter(max_history_messages=5)
    assert rewriter.max_history_messages == 5


def test_invalid_history_limit():
    with pytest.raises(ValueError):
        QueryRewriter(max_history_messages=0)


def test_invalid_query_type():
    rewriter = QueryRewriter()
    with pytest.raises(TypeError):
        rewriter.rewrite_query(123)


def test_empty_query():
    rewriter = QueryRewriter()
    with pytest.raises(ValueError):
        rewriter.rewrite_query("  ")


def test_query_without_history():
    rewriter = QueryRewriter(model=FakeModel())
    result = rewriter.rewrite_query("What is RAG?")
    assert result == "What is RAG?"


def test_query_without_model(history):
    rewriter = QueryRewriter()
    result = rewriter.rewrite_query(
        "What are its advantages?", history
    )
    assert result == "What are its advantages?"


def test_rewrite_follow_up_query(rewriter, history):
    result = rewriter.rewrite_query(
        "What are its advantages?", history
    )
    assert result == "What are the advantages of RAG?"


def test_model_is_called_once(rewriter, history, model):
    rewriter.rewrite_query("What are its advantages?", history)
    assert model.call_count == 1


def test_prompt_contains_latest_query(rewriter, history):
    prompt = rewriter.build_prompt(
        "What are its advantages?", history
    )
    assert "What are its advantages?" in prompt


def test_prompt_contains_conversation_history(rewriter, history):
    prompt = rewriter.build_prompt(
        "What are its advantages?", history
    )
    assert "What is RAG?" in prompt
    assert "Retrieval-Augmented Generation" in prompt


def test_prompt_contains_instruction(rewriter, history):
    prompt = rewriter.build_prompt("Explain it.", history)
    assert "Do not answer the question" in prompt


def test_prompt_without_history(rewriter):
    prompt = rewriter.build_prompt("What is AI?", [])
    assert "No previous conversation." in prompt


def test_invalid_history_type(rewriter):
    with pytest.raises(TypeError):
        rewriter.rewrite_query("Explain it.", "invalid")


def test_invalid_history_message_type(rewriter):
    with pytest.raises(TypeError):
        rewriter.rewrite_query("Explain it.", ["invalid"])


def test_missing_history_fields(rewriter):
    with pytest.raises(ValueError):
        rewriter.rewrite_query(
            "Explain it.", [{"role": "user"}]
        )


def test_invalid_history_role(rewriter):
    with pytest.raises(ValueError):
        rewriter.rewrite_query(
            "Explain it.",
            [{"role": "admin", "content": "Hello"}],
        )


def test_invalid_history_content_type(rewriter):
    with pytest.raises(TypeError):
        rewriter.rewrite_query(
            "Explain it.",
            [{"role": "user", "content": 123}],
        )


def test_string_model_response():
    class StringModel:
        def generate_content(self, prompt):
            return "What is the meaning of artificial intelligence?"

    rewriter = QueryRewriter(model=StringModel())
    result = rewriter.rewrite_query(
        "What does it mean?",
        [{"role": "user", "content": "Tell me about AI."}],
    )
    assert result == "What is the meaning of artificial intelligence?"


def test_empty_model_response():
    model = FakeModel(response="   ")
    rewriter = QueryRewriter(model=model)

    with pytest.raises(ValueError):
        rewriter.rewrite_query(
            "Explain it.",
            [{"role": "user", "content": "What is AI?"}],
        )


def test_invalid_model_response():
    class InvalidModel:
        def generate_content(self, prompt):
            return None

    rewriter = QueryRewriter(model=InvalidModel())

    with pytest.raises(ValueError):
        rewriter.rewrite_query(
            "Explain it.",
            [{"role": "user", "content": "What is AI?"}],
        )


def test_response_is_trimmed(history):
    model = FakeModel(response="  Rewritten question?  ")
    rewriter = QueryRewriter(model=model)

    result = rewriter.rewrite_query("Explain it.", history)
    assert result == "Rewritten question?"


def test_history_limit_is_respected(model):
    rewriter = QueryRewriter(
        model=model,
        max_history_messages=2,
    )

    history = [
        {"role": "user", "content": "Old message"},
        {"role": "assistant", "content": "Old response"},
        {"role": "user", "content": "Recent message"},
        {"role": "assistant", "content": "Recent response"},
    ]

    prompt = rewriter.build_prompt("Explain it.", history)

    assert "Old message" not in prompt
    assert "Recent message" in prompt


def test_empty_history_content_is_ignored(rewriter):
    history = [
        {"role": "user", "content": "   "},
        {"role": "assistant", "content": "Hello"},
    ]

    prompt = rewriter.build_prompt("What next?", history)

    assert "Assistant: Hello" in prompt
    assert "User: " not in prompt


def test_query_whitespace_is_trimmed_without_model():
    rewriter = QueryRewriter()
    assert rewriter.rewrite_query("  What is AI?  ") == "What is AI?"


def test_rewrite_multiple_queries(model, history):
    model.response = "Rewritten question?"
    rewriter = QueryRewriter(model=model)

    results = rewriter.rewrite_queries(
        ["What is it?", "How does it work?"],
        history,
    )

    assert results == [
        "Rewritten question?",
        "Rewritten question?",
    ]
    assert model.call_count == 2


def test_rewrite_empty_query_list(rewriter):
    assert rewriter.rewrite_queries([]) == []


def test_rewrite_queries_invalid_type(rewriter):
    with pytest.raises(TypeError):
        rewriter.rewrite_queries("not a list")


def test_rewrite_queries_invalid_history(rewriter):
    with pytest.raises(TypeError):
        rewriter.rewrite_queries(
            ["What is AI?"], history="invalid"
        )


def test_model_not_called_without_history(model):
    rewriter = QueryRewriter(model=model)

    result = rewriter.rewrite_query("What is AI?")

    assert result == "What is AI?"
    assert model.call_count == 0

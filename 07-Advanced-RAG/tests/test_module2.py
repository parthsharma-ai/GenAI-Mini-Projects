
import pytest

from src.query_expander import QueryExpander


class FakeModel:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def generate_content(self, prompt):
        self.calls.append(prompt)
        return self.response


def test_initialization():
    model = FakeModel("Alternative query")
    expander = QueryExpander(model)

    assert expander.num_queries == 3
    assert expander.include_original is True


def test_custom_initialization():
    model = FakeModel("Alternative query")
    expander = QueryExpander(
        model,
        num_queries=5,
        include_original=False
    )

    assert expander.num_queries == 5
    assert expander.include_original is False


def test_invalid_model():
    with pytest.raises(ValueError):
        QueryExpander(object())


@pytest.mark.parametrize("value", [0, -1, 2.5, True, "3", None])
def test_invalid_num_queries(value):
    with pytest.raises(ValueError):
        QueryExpander(FakeModel("test"), num_queries=value)


@pytest.mark.parametrize("value", ["yes", 1, None])
def test_invalid_include_original(value):
    with pytest.raises(ValueError):
        QueryExpander(
            FakeModel("test"),
            include_original=value
        )


def test_expand_query_includes_original():
    model = FakeModel(
        "How does retrieval improve language models?\n"
        "What are the benefits of external knowledge?"
    )

    expander = QueryExpander(model)
    results = expander.expand_query("What is RAG?")

    assert results[0] == "What is RAG?"
    assert len(results) == 3


def test_expand_query_without_original():
    model = FakeModel(
        "Alternative query one\nAlternative query two"
    )

    expander = QueryExpander(
        model,
        num_queries=2,
        include_original=False
    )

    results = expander.expand_query("Original question")

    assert "Original question" not in results
    assert len(results) == 2


def test_duplicate_queries_are_removed():
    model = FakeModel(
        "What is RAG?\n"
        "what is rag?\n"
        "How does RAG work?"
    )

    expander = QueryExpander(model, num_queries=3)
    results = expander.expand_query("What is RAG?")

    assert len(results) == 2
    assert results[0] == "What is RAG?"


def test_numbered_response():
    model = FakeModel(
        "1. First alternative\n"
        "2. Second alternative\n"
        "3. Third alternative"
    )

    expander = QueryExpander(model)
    results = expander.expand_query("Original question")

    assert results[1] == "First alternative"
    assert results[2] == "Second alternative"
    assert results[3] == "Third alternative"


def test_bullet_response():
    model = FakeModel(
        "- First alternative\n"
        "- Second alternative"
    )

    expander = QueryExpander(
        model,
        num_queries=2,
        include_original=False
    )

    results = expander.expand_query("Original question")

    assert results == [
        "First alternative",
        "Second alternative"
    ]


def test_invalid_query_type():
    expander = QueryExpander(FakeModel("Alternative"))

    with pytest.raises(ValueError):
        expander.expand_query(123)


def test_empty_query():
    expander = QueryExpander(FakeModel("Alternative"))

    with pytest.raises(ValueError):
        expander.expand_query("   ")


def test_empty_model_response():
    expander = QueryExpander(FakeModel(""))

    with pytest.raises(ValueError):
        expander.expand_query("What is RAG?")


def test_invalid_model_response_type():
    expander = QueryExpander(FakeModel(None))

    with pytest.raises(ValueError):
        expander.expand_query("What is RAG?")


def test_model_receives_prompt():
    model = FakeModel("Alternative query")
    expander = QueryExpander(model)

    expander.expand_query("What is RAG?")

    assert len(model.calls) == 1
    assert "What is RAG?" in model.calls[0]
    assert "alternative search queries" in model.calls[0]


def test_expansion_limit_is_respected():
    model = FakeModel(
        "Alternative one\n"
        "Alternative two\n"
        "Alternative three\n"
        "Alternative four\n"
        "Alternative five"
    )

    expander = QueryExpander(model, num_queries=2)
    results = expander.expand_query("Original question")

    assert len(results) == 3


def test_fewer_generated_queries():
    model = FakeModel("Only one alternative")

    expander = QueryExpander(model, num_queries=3)
    results = expander.expand_query("Original question")

    assert results == [
        "Original question",
        "Only one alternative"
    ]


def test_expand_multiple_queries():
    model = FakeModel("Alternative query")

    expander = QueryExpander(model)
    results = expander.expand_queries([
        "What is RAG?",
        "What is an embedding?"
    ])

    assert len(results) == 2
    assert results[0][0] == "What is RAG?"
    assert results[1][0] == "What is an embedding?"
    assert len(model.calls) == 2


def test_invalid_queries_list():
    expander = QueryExpander(FakeModel("Alternative"))

    with pytest.raises(ValueError):
        expander.expand_queries("What is RAG?")


def test_empty_queries_list():
    expander = QueryExpander(FakeModel("Alternative"))

    assert expander.expand_queries([]) == []


def test_all_duplicate_responses_with_original_disabled():
    model = FakeModel(
        "Original question\n"
        "original question\n"
        "ORIGINAL QUESTION"
    )

    expander = QueryExpander(
        model,
        num_queries=3,
        include_original=False
    )

    results = expander.expand_query("Original question")

    assert results == ["Original question"]


def test_response_with_blank_lines():
    model = FakeModel(
        "\nFirst alternative\n\nSecond alternative\n"
    )

    expander = QueryExpander(
        model,
        num_queries=2,
        include_original=False
    )

    results = expander.expand_query("Original question")

    assert results == [
        "First alternative",
        "Second alternative"
    ]


def test_whitespace_is_trimmed():
    model = FakeModel(
        "  First alternative  \n"
        "  Second alternative  "
    )

    expander = QueryExpander(
        model,
        num_queries=2,
        include_original=False
    )

    results = expander.expand_query("  Original question  ")

    assert results == [
        "First alternative",
        "Second alternative"
    ]


def test_model_failure_is_propagated():
    class FailingModel:
        def generate_content(self, prompt):
            raise RuntimeError("Model request failed")

    expander = QueryExpander(FailingModel())

    with pytest.raises(RuntimeError):
        expander.expand_query("What is RAG?")

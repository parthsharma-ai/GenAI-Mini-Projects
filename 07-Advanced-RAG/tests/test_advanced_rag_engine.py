
import pytest

from src.advanced_rag_engine import AdvancedRAGEngine


class FakePipeline:
    def __init__(self, results=None):
        self.results = results or []
        self.last_query = None

    def retrieve(
        self,
        query,
        top_k=5,
        filters=None,
        condition="AND",
        rerank_top_k=None
    ):
        self.last_query = query

        return {
            "query": query,
            "results": self.results,
            "retrieved_count": len(self.results),
            "filtered_count": len(self.results),
            "final_count": len(self.results)
        }


class FakeResponse:
    def __init__(self, text):
        self.text = text


class FakeGenerationModel:
    def __init__(self, response="Generated answer"):
        self.response = response
        self.last_prompt = None

    def generate_content(self, prompt):
        self.last_prompt = prompt
        return FakeResponse(self.response)


@pytest.fixture
def documents():
    return [
        {
            "content": "Python is a programming language.",
            "metadata": {
                "source": "python.pdf",
                "page": 2
            }
        },
        {
            "content": "Python supports object-oriented programming.",
            "metadata": {
                "source": "python_notes.txt"
            }
        }
    ]


@pytest.fixture
def engine(documents):
    pipeline = FakePipeline(documents)
    model = FakeGenerationModel()

    return AdvancedRAGEngine(
        retrieval_pipeline=pipeline,
        generation_model=model
    )


def test_valid_initialization(engine):
    assert engine is not None


def test_invalid_pipeline():
    with pytest.raises(ValueError):
        AdvancedRAGEngine(
            retrieval_pipeline=object(),
            generation_model=FakeGenerationModel()
        )


def test_invalid_generation_model():
    with pytest.raises(ValueError):
        AdvancedRAGEngine(
            retrieval_pipeline=FakePipeline(),
            generation_model=object()
        )


def test_invalid_context_limit():
    with pytest.raises(ValueError):
        AdvancedRAGEngine(
            FakePipeline(),
            FakeGenerationModel(),
            max_context_chars=0
        )


def test_invalid_query(engine):
    with pytest.raises(ValueError):
        engine.ask("")


def test_query_is_trimmed(engine):
    result = engine.ask("  What is Python?  ")

    assert result["query"] == "What is Python?"


def test_answer_generation(engine):
    result = engine.ask("What is Python?")

    assert result["answer"] == "Generated answer"


def test_sources_are_returned(engine):
    result = engine.ask("What is Python?")

    assert len(result["sources"]) == 2
    assert result["sources"][0]["source"] == "python.pdf (page: 2)"


def test_prompt_contains_query(engine):
    engine.ask("Explain Python")

    assert "Explain Python" in engine.generation_model.last_prompt


def test_prompt_contains_context(engine):
    engine.ask("Explain Python")

    assert "Python is a programming language." in (
        engine.generation_model.last_prompt
    )


def test_empty_retrieval():
    pipeline = FakePipeline([])
    model = FakeGenerationModel()

    engine = AdvancedRAGEngine(pipeline, model)
    result = engine.ask("What is Python?")

    assert result["sources"] == []
    assert "could not find relevant information" in (
        result["answer"].lower()
    )
    assert model.last_prompt is None


def test_invalid_retrieval_response():
    class InvalidPipeline:
        def retrieve(self, *args, **kwargs):
            return []

    engine = AdvancedRAGEngine(
        InvalidPipeline(),
        FakeGenerationModel()
    )

    with pytest.raises(ValueError):
        engine.ask("What is Python?")


def test_invalid_results_response():
    class InvalidPipeline:
        def retrieve(self, *args, **kwargs):
            return {"results": "invalid"}

    engine = AdvancedRAGEngine(
        InvalidPipeline(),
        FakeGenerationModel()
    )

    with pytest.raises(ValueError):
        engine.ask("What is Python?")


def test_empty_generation_response():
    engine = AdvancedRAGEngine(
        FakePipeline([
            {"content": "Python is a programming language."}
        ]),
        FakeGenerationModel(" ")
    )

    with pytest.raises(ValueError):
        engine.ask("What is Python?")


def test_string_generation_response():
    class StringModel:
        def generate_content(self, prompt):
            return "Python is a programming language."

    engine = AdvancedRAGEngine(
        FakePipeline([
            {"content": "Python is a programming language."}
        ]),
        StringModel()
    )

    result = engine.ask("What is Python?")

    assert result["answer"] == "Python is a programming language."


def test_context_limit():
    pipeline = FakePipeline([
        {"content": "Python is a programming language."}
    ])

    model = FakeGenerationModel()

    engine = AdvancedRAGEngine(
        pipeline,
        model,
        max_context_chars=30
    )

    result = engine.ask("What is Python?")

    assert len(result["sources"]) <= 1


def test_retrieval_metadata_is_returned(engine):
    result = engine.ask("What is Python?")

    assert result["retrieval"]["retrieved_count"] == 2


def test_invalid_document_is_skipped():
    pipeline = FakePipeline([
        "invalid document",
        {"content": "Python is a programming language."}
    ])

    engine = AdvancedRAGEngine(
        pipeline,
        FakeGenerationModel()
    )

    result = engine.ask("What is Python?")

    assert len(result["sources"]) == 1

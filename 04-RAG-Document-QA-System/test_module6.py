
import pytest

from src.rag_pipeline import RAGPipeline


class FakeRetriever:

    def __init__(self, results=None):
        self.results = results or []
        self.last_query = None
        self.last_top_k = None
        self.last_filter = None

    def retrieve(self, query, top_k=None, metadata_filter=None):
        self.last_query = query
        self.last_top_k = top_k
        self.last_filter = metadata_filter
        return self.results


class FakeLLMClient:

    def __init__(self):
        self.last_prompt = None
        self.called = False

    def generate_answer(self, prompt):
        self.called = True
        self.last_prompt = prompt
        return "Machine learning is a branch of AI."


@pytest.fixture
def sample_results():
    return [
        {
            "id": "chunk_1",
            "content": "Machine learning is a branch of artificial intelligence.",
            "metadata": {
                "source": "ai.txt",
                "page_number": 2,
                "chunk_id": "chunk_1"
            },
            "similarity_score": 0.95
        },
        {
            "id": "chunk_2",
            "content": "Machine learning uses data to learn patterns.",
            "metadata": {
                "source": "ml.pdf",
                "page_number": 3,
                "chunk_id": "chunk_2"
            },
            "similarity_score": 0.88
        }
    ]


@pytest.fixture
def pipeline(sample_results):
    retriever = FakeRetriever(sample_results)
    llm = FakeLLMClient()

    return RAGPipeline(
        retriever=retriever,
        llm_client=llm,
        top_k=3
    )


def test_successful_question_answering(pipeline):
    result = pipeline.ask("What is machine learning?")

    assert result["answer"] == "Machine learning is a branch of AI."
    assert result["question"] == "What is machine learning?"
    assert len(result["sources"]) == 2


def test_retriever_receives_question(pipeline):
    pipeline.ask("Explain AI")

    assert pipeline.retriever.last_query == "Explain AI"


def test_top_k_is_passed_to_retriever(pipeline):
    pipeline.ask("Explain AI")

    assert pipeline.retriever.last_top_k == 3


def test_metadata_filter_is_passed(pipeline):
    pipeline.ask(
        "Explain AI",
        metadata_filter={"source": "ai.txt"}
    )

    assert pipeline.retriever.last_filter == {"source": "ai.txt"}


def test_prompt_contains_question_and_context(pipeline):
    pipeline.ask("What is machine learning?")

    prompt = pipeline.llm_client.last_prompt

    assert "What is machine learning?" in prompt
    assert "Machine learning is a branch of artificial intelligence." in prompt
    assert "ai.txt" in prompt
    assert "Page: 2" in prompt


def test_empty_retrieval_does_not_call_llm(pipeline):
    pipeline.retriever.results = []

    result = pipeline.ask("What is AI?")

    assert pipeline.llm_client.called is False
    assert result["sources"] == []
    assert result["retrieved_documents"] == []
    assert "could not find relevant information" in result["answer"]


def test_empty_question(pipeline):
    with pytest.raises(ValueError):
        pipeline.ask("   ")


def test_invalid_question_type(pipeline):
    with pytest.raises(TypeError):
        pipeline.ask(123)


def test_invalid_top_k(sample_results):
    with pytest.raises(ValueError):
        RAGPipeline(
            retriever=FakeRetriever(sample_results),
            llm_client=FakeLLMClient(),
            top_k=0
        )


def test_duplicate_sources_are_removed(sample_results):
    sample_results[1]["metadata"]["source"] = "ai.txt"
    sample_results[1]["metadata"]["page_number"] = 2

    pipeline = RAGPipeline(
        retriever=FakeRetriever(sample_results),
        llm_client=FakeLLMClient()
    )

    result = pipeline.ask("Explain machine learning")

    assert len(result["sources"]) == 1


def test_sources_contain_similarity_scores(pipeline):
    result = pipeline.ask("Explain machine learning")

    assert result["sources"][0]["similarity_score"] == 0.95

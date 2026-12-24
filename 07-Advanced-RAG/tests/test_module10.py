
import numpy as np
import pytest

from src.semantic_retriever import SemanticRetriever


class FakeEmbeddingModel:
    """Deterministic embedding model for unit tests."""

    def encode(
        self,
        texts,
        convert_to_numpy=True,
        show_progress_bar=False
    ):
        vectors = []

        for text in texts:
            text = text.lower()

            vectors.append([
                float("ai" in text or "artificial intelligence" in text),
                float("python" in text),
                float("database" in text),
                1.0
            ])

        return np.array(vectors, dtype=np.float32)


@pytest.fixture
def retriever():
    documents = [
        {
            "content": "Artificial intelligence and machine learning",
            "metadata": {"source": "ai.txt"}
        },
        {
            "content": "Python programming and development",
            "metadata": {"source": "python.txt"}
        },
        {
            "content": "Database management systems",
            "metadata": {"source": "database.txt"}
        }
    ]

    instance = SemanticRetriever(model=FakeEmbeddingModel())
    instance.fit(documents)
    return instance


def test_initialization():
    instance = SemanticRetriever(model=FakeEmbeddingModel())
    assert instance.get_document_count() == 0


def test_invalid_model():
    with pytest.raises(ValueError):
        SemanticRetriever(model=object())


def test_fit_documents(retriever):
    assert retriever.get_document_count() == 3


def test_fit_empty_documents():
    instance = SemanticRetriever(model=FakeEmbeddingModel())
    instance.fit([])
    assert instance.get_document_count() == 0


def test_fit_invalid_input():
    instance = SemanticRetriever(model=FakeEmbeddingModel())

    with pytest.raises(ValueError):
        instance.fit("invalid")


def test_fit_invalid_document():
    instance = SemanticRetriever(model=FakeEmbeddingModel())

    with pytest.raises(ValueError):
        instance.fit(["invalid"])


def test_fit_invalid_content():
    instance = SemanticRetriever(model=FakeEmbeddingModel())

    with pytest.raises(ValueError):
        instance.fit([{"content": 123}])


def test_empty_content_is_skipped():
    instance = SemanticRetriever(model=FakeEmbeddingModel())
    instance.fit([
        {"content": ""},
        {"content": "Python programming"}
    ])

    assert instance.get_document_count() == 1


def test_generate_query_embedding(retriever):
    embedding = retriever.generate_query_embedding("Python")

    assert isinstance(embedding, np.ndarray)
    assert embedding.ndim == 1


def test_invalid_query_embedding(retriever):
    with pytest.raises(ValueError):
        retriever.generate_query_embedding("")


def test_retrieve_results(retriever):
    results = retriever.retrieve("Python programming", top_k=2)

    assert len(results) == 2
    assert results[0]["metadata"]["source"] == "python.txt"


def test_retrieve_returns_scores(retriever):
    results = retriever.retrieve("Python", top_k=2)

    assert "score" in results[0]
    assert isinstance(results[0]["score"], float)


def test_retrieve_empty_index():
    instance = SemanticRetriever(model=FakeEmbeddingModel())

    assert instance.retrieve("Python") == []


def test_invalid_top_k(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve("Python", top_k=0)


def test_top_k_boolean_rejected(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve("Python", top_k=True)


def test_search_by_embedding(retriever):
    embedding = retriever.generate_query_embedding("Python")

    results = retriever.search_by_embedding(
        embedding,
        top_k=1
    )

    assert len(results) == 1
    assert results[0]["metadata"]["source"] == "python.txt"


def test_invalid_embedding_dimension(retriever):
    with pytest.raises(ValueError):
        retriever.search_by_embedding(np.array([1.0, 2.0]))


def test_zero_embedding_rejected(retriever):
    with pytest.raises(ValueError):
        retriever.search_by_embedding(
            np.zeros(4, dtype=np.float32)
        )


def test_add_documents(retriever):
    retriever.add_documents([
        {"content": "Advanced Python programming"}
    ])

    assert retriever.get_document_count() == 4


def test_clear(retriever):
    retriever.clear()

    assert retriever.get_document_count() == 0
    assert retriever.embeddings is None


def test_search_results_are_copies(retriever):
    results = retriever.retrieve("Python")

    results[0]["content"] = "Modified"

    assert retriever.documents[0]["content"] != "Modified"


def test_invalid_search_top_k(retriever):
    embedding = retriever.generate_query_embedding("Python")

    with pytest.raises(ValueError):
        retriever.search_by_embedding(embedding, top_k=-1)


def test_invalid_query_type(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve(123)


def test_add_invalid_documents(retriever):
    with pytest.raises(ValueError):
        retriever.add_documents("invalid")

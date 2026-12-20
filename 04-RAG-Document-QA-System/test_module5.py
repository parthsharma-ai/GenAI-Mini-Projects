
import pytest

from src.retriever import SemanticRetriever
from src.vector_store import VectorStore


class FakeEmbeddingGenerator:

    def generate_embeddings(self, texts):
        # Query vector points towards the first document
        return [[1.0, 0.0, 0.0] for _ in texts]


@pytest.fixture
def retriever(tmp_path):
    store = VectorStore(
        persist_directory=str(tmp_path / "retrieval_db"),
        collection_name="retrieval_test"
    )

    documents = [
        {
            "content": "Artificial Intelligence and machine learning.",
            "metadata": {
                "chunk_id": "chunk_1",
                "source": "ai.txt",
                "file_type": "txt"
            },
            "embedding": [1.0, 0.0, 0.0]
        },
        {
            "content": "Deep learning uses neural networks.",
            "metadata": {
                "chunk_id": "chunk_2",
                "source": "ml.txt",
                "file_type": "txt"
            },
            "embedding": [0.8, 0.6, 0.0]
        },
        {
            "content": "Computer networks connect devices.",
            "metadata": {
                "chunk_id": "chunk_3",
                "source": "network.pdf",
                "file_type": "pdf"
            },
            "embedding": [0.0, 1.0, 0.0]
        }
    ]

    store.add_documents(documents)

    return SemanticRetriever(
        vector_store=store,
        embedding_generator=FakeEmbeddingGenerator(),
        top_k=2
    )


def test_retrieve_relevant_documents(retriever):
    results = retriever.retrieve("What is AI?")

    assert len(results) == 2
    assert results[0]["id"] == "chunk_1"
    assert results[0]["similarity_score"] == pytest.approx(1.0)


def test_retrieval_returns_content_and_metadata(retriever):
    results = retriever.retrieve("Explain AI")

    assert "Artificial Intelligence" in results[0]["content"]
    assert results[0]["metadata"]["source"] == "ai.txt"
    assert "similarity_score" in results[0]
    assert "distance" in results[0]


def test_custom_top_k(retriever):
    results = retriever.retrieve("AI", top_k=3)

    assert len(results) == 3


def test_metadata_filter(retriever):
    results = retriever.retrieve(
        "AI",
        metadata_filter={"source": "network.pdf"}
    )

    assert len(results) == 1
    assert results[0]["id"] == "chunk_3"


def test_no_matching_metadata(retriever):
    results = retriever.retrieve(
        "AI",
        metadata_filter={"source": "missing.txt"}
    )

    assert results == []


def test_empty_query(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve("   ")


def test_invalid_query_type(retriever):
    with pytest.raises(TypeError):
        retriever.retrieve(123)


def test_invalid_top_k(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve("AI", top_k=0)


def test_invalid_metadata_filter(retriever):
    with pytest.raises(TypeError):
        retriever.retrieve("AI", metadata_filter="ai.txt")


def test_empty_database(tmp_path):
    store = VectorStore(
        persist_directory=str(tmp_path / "empty_db"),
        collection_name="empty_test"
    )

    retriever = SemanticRetriever(
        vector_store=store,
        embedding_generator=FakeEmbeddingGenerator()
    )

    assert retriever.retrieve("What is AI?") == []

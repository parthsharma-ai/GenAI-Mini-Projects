
import pytest

from src.advanced_retriever import AdvancedRetriever


class FakeEmbeddingGenerator:

    def generate_embeddings(self, texts):
        return [[0.1, 0.2, 0.3] for _ in texts]


class FakeVectorDatabase:

    def __init__(self):
        self.documents = []

    def search_by_embedding(
        self,
        query_embedding,
        top_k=5,
        metadata_filter=None
    ):

        results = self.documents

        if metadata_filter:
            results = [
                doc for doc in results
                if all(
                    doc["metadata"].get(key) == value
                    for key, value in metadata_filter.items()
                )
            ]

        return results[:top_k]


@pytest.fixture
def retriever():

    database = FakeVectorDatabase()

    database.documents = [
        {
            "id": "1",
            "content": "Artificial intelligence and neural networks",
            "metadata": {"source": "ai.pdf"},
            "similarity_score": 0.95
        },
        {
            "id": "2",
            "content": "Machine learning algorithms",
            "metadata": {"source": "ml.pdf"},
            "similarity_score": 0.85
        }
    ]

    obj = AdvancedRetriever(
        database,
        FakeEmbeddingGenerator(),
        top_k=2
    )

    obj.build_keyword_index([
        {
            "content": "Artificial intelligence and neural networks",
            "metadata": {"chunk_id": "1", "source": "ai.pdf"}
        },
        {
            "content": "Machine learning algorithms",
            "metadata": {"chunk_id": "2", "source": "ml.pdf"}
        }
    ])

    return obj


def test_keyword_index(retriever):
    assert len(retriever.documents) == 2
    assert retriever.bm25 is not None


def test_keyword_search(retriever):

    results = retriever.keyword_search("artificial intelligence")

    assert len(results) >= 1
    assert results[0]["id"] == "1"


def test_semantic_search(retriever):

    results = retriever.semantic_search("AI technology")

    assert len(results) == 2
    assert results[0]["id"] == "1"


def test_reciprocal_rank_fusion(retriever):

    semantic = [{"id": "1", "content": "AI"}]
    keyword = [{"id": "1", "content": "AI"}]

    results = retriever.reciprocal_rank_fusion(
        semantic,
        keyword
    )

    assert len(results) == 1
    assert results[0]["rrf_score"] > 0


def test_hybrid_search(retriever):

    results = retriever.hybrid_search("artificial intelligence")

    assert len(results) >= 1
    assert "rrf_score" in results[0]


def test_metadata_filter(retriever):

    results = retriever.semantic_search(
        "AI",
        metadata_filter={"source": "ai.pdf"}
    )

    assert len(results) == 1
    assert results[0]["metadata"]["source"] == "ai.pdf"


def test_empty_keyword_index(retriever):

    retriever.build_keyword_index([])

    assert retriever.keyword_search("AI") == []


def test_invalid_query(retriever):

    with pytest.raises(ValueError):
        retriever.hybrid_search("   ")


def test_invalid_top_k(retriever):

    with pytest.raises(ValueError):
        retriever.hybrid_search("AI", top_k=0)


def test_invalid_document_list(retriever):

    with pytest.raises(TypeError):
        retriever.build_keyword_index("invalid")


def test_invalid_rrf_k(retriever):

    with pytest.raises(ValueError):
        retriever.reciprocal_rank_fusion([], [], k=0)


def test_unique_hybrid_results(retriever):

    results = retriever.hybrid_search("artificial intelligence")

    ids = [result["id"] for result in results]

    assert len(ids) == len(set(ids))


def test_invalid_metadata_filter(retriever):

    with pytest.raises(TypeError):
        retriever.semantic_search(
            "AI",
            metadata_filter="invalid"
        )


def test_keyword_no_matching_results(retriever):

    results = retriever.keyword_search("quantum astronomy")

    assert results == []

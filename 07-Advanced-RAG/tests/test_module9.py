
import pytest

from src.advanced_retrieval_pipeline import AdvancedRetrievalPipeline


# -----------------------------
# Fake Components
# -----------------------------

class FakeRetriever:
    def __init__(self, results=None):
        self.results = [] if results is None else results
        self.calls = []

    def retrieve(self, query, top_k=5):
        self.calls.append((query, top_k))
        return self.results


class FakeReranker:
    def __init__(self):
        self.calls = []

    def rerank(self, query, documents, top_k=None):
        self.calls.append((query, documents, top_k))
        return documents[:top_k] if top_k else documents


class FakeCompressor:
    def __init__(self):
        self.calls = []

    def compress(self, query, documents):
        self.calls.append((query, documents))
        return documents


# -----------------------------
# Helpers
# -----------------------------

def make_documents():
    return [
        {
            "chunk_id": "1",
            "content": "RAG combines retrieval and language models.",
            "metadata": {
                "source": "rag.txt",
                "category": "AI",
                "year": 2025,
                "author": "Alice"
            }
        },
        {
            "chunk_id": "2",
            "content": "BM25 is a keyword ranking algorithm.",
            "metadata": {
                "source": "bm25.txt",
                "category": "Search",
                "year": 2024,
                "author": "Bob"
            }
        },
        {
            "chunk_id": "3",
            "content": "Vector databases store embeddings.",
            "metadata": {
                "source": "vector.txt",
                "category": "AI",
                "year": 2026,
                "author": "Alice"
            }
        }
    ]


def make_pipeline(
    results=None,
    with_reranker=False,
    with_compressor=False
):
    retriever = FakeRetriever(
        make_documents() if results is None else results
    )

    reranker = FakeReranker() if with_reranker else None
    compressor = FakeCompressor() if with_compressor else None

    pipeline = AdvancedRetrievalPipeline(
        retriever,
        reranker=reranker,
        compressor=compressor
    )

    return pipeline, retriever, reranker, compressor


# -----------------------------
# Initialization Tests
# -----------------------------

def test_valid_initialization():
    pipeline, _, _, _ = make_pipeline()

    assert pipeline.retriever is not None


def test_initialization_with_reranker():
    pipeline, _, reranker, _ = make_pipeline(
        with_reranker=True
    )

    assert pipeline.reranker is reranker


def test_initialization_with_compressor():
    pipeline, _, _, compressor = make_pipeline(
        with_compressor=True
    )

    assert pipeline.compressor is compressor


def test_invalid_retriever():
    with pytest.raises(ValueError):
        AdvancedRetrievalPipeline(object())


def test_invalid_reranker():
    with pytest.raises(ValueError):
        AdvancedRetrievalPipeline(
            FakeRetriever(),
            reranker=object()
        )


def test_invalid_compressor():
    with pytest.raises(ValueError):
        AdvancedRetrievalPipeline(
            FakeRetriever(),
            compressor=object()
        )


# -----------------------------
# Metadata Filter Tests
# -----------------------------

def test_filter_no_filters():
    documents = make_documents()

    results = AdvancedRetrievalPipeline.filter_documents(
        documents
    )

    assert len(results) == 3


def test_filter_empty_filters():
    documents = make_documents()

    results = AdvancedRetrievalPipeline.filter_documents(
        documents,
        {}
    )

    assert len(results) == 3


def test_filter_equality():
    results = AdvancedRetrievalPipeline.filter_documents(
        make_documents(),
        {"source": "rag.txt"}
    )

    assert len(results) == 1
    assert results[0]["chunk_id"] == "1"


def test_filter_inequality():
    results = AdvancedRetrievalPipeline.filter_documents(
        make_documents(),
        {"source": {"$ne": "rag.txt"}}
    )

    assert len(results) == 2


def test_filter_in():
    results = AdvancedRetrievalPipeline.filter_documents(
        make_documents(),
        {"category": {"$in": ["AI", "Search"]}}
    )

    assert len(results) == 3


def test_filter_nin():
    results = AdvancedRetrievalPipeline.filter_documents(
        make_documents(),
        {"category": {"$nin": ["AI"]}}
    )

    assert len(results) == 1
    assert results[0]["chunk_id"] == "2"


def test_filter_greater_than():
    results = AdvancedRetrievalPipeline.filter_documents(
        make_documents(),
        {"year": {"$gt": 2024}}
    )

    assert len(results) == 2


def test_filter_greater_than_equal():
    results = AdvancedRetrievalPipeline.filter_documents(
        make_documents(),
        {"year": {"$gte": 2025}}
    )

    assert len(results) == 2


def test_filter_less_than():
    results = AdvancedRetrievalPipeline.filter_documents(
        make_documents(),
        {"year": {"$lt": 2026}}
    )

    assert len(results) == 2


def test_filter_less_than_equal():
    results = AdvancedRetrievalPipeline.filter_documents(
        make_documents(),
        {"year": {"$lte": 2025}}
    )

    assert len(results) == 2


def test_filter_exists_true():
    results = AdvancedRetrievalPipeline.filter_documents(
        make_documents(),
        {"author": {"$exists": True}}
    )

    assert len(results) == 3


def test_filter_exists_false():
    results = AdvancedRetrievalPipeline.filter_documents(
        make_documents(),
        {"department": {"$exists": False}}
    )

    assert len(results) == 3


def test_filter_missing_field():
    results = AdvancedRetrievalPipeline.filter_documents(
        make_documents(),
        {"department": "Engineering"}
    )

    assert results == []


# -----------------------------
# Combined Conditions
# -----------------------------

def test_and_condition():
    results = AdvancedRetrievalPipeline.filter_documents(
        make_documents(),
        {
            "category": "AI",
            "year": {"$gte": 2025}
        },
        condition="AND"
    )

    assert len(results) == 2


def test_or_condition():
    results = AdvancedRetrievalPipeline.filter_documents(
        make_documents(),
        {
            "source": "rag.txt",
            "source2": "not-found"
        },
        condition="OR"
    )

    assert len(results) == 1


def test_and_condition_no_match():
    results = AdvancedRetrievalPipeline.filter_documents(
        make_documents(),
        {
            "category": "AI",
            "author": "Bob"
        },
        condition="AND"
    )

    assert results == []


def test_or_condition_multiple_matches():
    results = AdvancedRetrievalPipeline.filter_documents(
        make_documents(),
        {
            "category": "AI",
            "author": "Bob"
        },
        condition="OR"
    )

    assert len(results) == 3


# -----------------------------
# Filter Validation
# -----------------------------

def test_invalid_documents():
    with pytest.raises(ValueError):
        AdvancedRetrievalPipeline.filter_documents(
            "invalid"
        )


def test_invalid_document_type():
    with pytest.raises(ValueError):
        AdvancedRetrievalPipeline.filter_documents(
            ["invalid"]
        )


def test_invalid_metadata_type():
    with pytest.raises(ValueError):
        AdvancedRetrievalPipeline.filter_documents(
            [{"content": "Test", "metadata": "invalid"}]
        )


def test_invalid_filters():
    with pytest.raises(ValueError):
        AdvancedRetrievalPipeline.filter_documents(
            make_documents(),
            "invalid"
        )


def test_invalid_condition():
    with pytest.raises(ValueError):
        AdvancedRetrievalPipeline.filter_documents(
            make_documents(),
            {"category": "AI"},
            condition="XOR"
        )


def test_unsupported_operator():
    with pytest.raises(ValueError):
        AdvancedRetrievalPipeline.filter_documents(
            make_documents(),
            {"year": {"$unknown": 2025}}
        )


def test_in_requires_collection():
    with pytest.raises(ValueError):
        AdvancedRetrievalPipeline.filter_documents(
            make_documents(),
            {"category": {"$in": "AI"}}
        )


def test_exists_requires_boolean():
    with pytest.raises(ValueError):
        AdvancedRetrievalPipeline.filter_documents(
            make_documents(),
            {"category": {"$exists": "yes"}}
        )


def test_numeric_filter_requires_numbers():
    with pytest.raises(ValueError):
        AdvancedRetrievalPipeline.filter_documents(
            make_documents(),
            {"category": {"$gt": 10}}
        )


def test_empty_field_name():
    with pytest.raises(ValueError):
        AdvancedRetrievalPipeline.filter_documents(
            make_documents(),
            {"": "AI"}
        )


# -----------------------------
# Pipeline Retrieval Tests
# -----------------------------

def test_pipeline_retrieve():
    pipeline, _, _, _ = make_pipeline()

    result = pipeline.retrieve("RAG")

    assert len(result["results"]) == 3


def test_pipeline_passes_query():
    pipeline, retriever, _, _ = make_pipeline()

    pipeline.retrieve("What is RAG?")

    assert retriever.calls[0][0] == "What is RAG?"


def test_pipeline_passes_top_k():
    pipeline, retriever, _, _ = make_pipeline()

    pipeline.retrieve("RAG", top_k=2)

    assert retriever.calls[0][1] == 2


def test_pipeline_applies_metadata_filter():
    pipeline, _, _, _ = make_pipeline()

    result = pipeline.retrieve(
        "RAG",
        filters={"category": "AI"}
    )

    assert len(result["results"]) == 2


def test_pipeline_applies_or_filter():
    pipeline, _, _, _ = make_pipeline()

    result = pipeline.retrieve(
        "RAG",
        filters={
            "source": "rag.txt",
            "source2": "not-found"
        },
        condition="OR"
    )

    assert len(result["results"]) == 1


def test_pipeline_with_reranker():
    pipeline, _, reranker, _ = make_pipeline(
        with_reranker=True
    )

    pipeline.retrieve("RAG")

    assert len(reranker.calls) == 1


def test_pipeline_with_compressor():
    pipeline, _, _, compressor = make_pipeline(
        with_compressor=True
    )

    pipeline.retrieve("RAG")

    assert len(compressor.calls) == 1


def test_pipeline_with_all_components():
    pipeline, _, reranker, compressor = make_pipeline(
        with_reranker=True,
        with_compressor=True
    )

    pipeline.retrieve("RAG")

    assert len(reranker.calls) == 1
    assert len(compressor.calls) == 1


def test_pipeline_empty_results():
    pipeline, _, _, _ = make_pipeline(results=[])

    result = pipeline.retrieve("RAG")

    assert result["results"] == []
    assert result["final_count"] == 0


def test_pipeline_invalid_query():
    pipeline, _, _, _ = make_pipeline()

    with pytest.raises(ValueError):
        pipeline.retrieve("")


@pytest.mark.parametrize(
    "top_k",
    [0, -1, 1.5, True, "5"]
)
def test_pipeline_invalid_top_k(top_k):
    pipeline, _, _, _ = make_pipeline()

    with pytest.raises(ValueError):
        pipeline.retrieve("RAG", top_k=top_k)


def test_pipeline_invalid_rerank_top_k():
    pipeline, _, _, _ = make_pipeline(
        with_reranker=True
    )

    with pytest.raises(ValueError):
        pipeline.retrieve("RAG", rerank_top_k=0)


def test_pipeline_retriever_must_return_list():
    pipeline, retriever, _, _ = make_pipeline()

    retriever.retrieve = lambda query, top_k=5: None

    with pytest.raises(ValueError):
        pipeline.retrieve("RAG")


def test_pipeline_output_structure():
    pipeline, _, _, _ = make_pipeline()

    result = pipeline.retrieve("RAG")

    assert "query" in result
    assert "results" in result
    assert "retrieved_count" in result
    assert "filtered_count" in result
    assert "final_count" in result


def test_pipeline_counts():
    pipeline, _, _, _ = make_pipeline()

    result = pipeline.retrieve(
        "RAG",
        filters={"category": "AI"}
    )

    assert result["retrieved_count"] == 3
    assert result["filtered_count"] == 2
    assert result["final_count"] == 2


def test_pipeline_query_trimmed():
    pipeline, _, _, _ = make_pipeline()

    result = pipeline.retrieve("  RAG  ")

    assert result["query"] == "RAG"


def test_pipeline_result_limit():
    pipeline, _, _, _ = make_pipeline()

    result = pipeline.retrieve("RAG", top_k=2)

    assert len(result["results"]) == 2


def test_reranker_invalid_response():
    pipeline, _, reranker, _ = make_pipeline(
        with_reranker=True
    )

    reranker.rerank = lambda query, documents, top_k=None: None

    with pytest.raises(ValueError):
        pipeline.retrieve("RAG")


def test_compressor_invalid_response():
    pipeline, _, _, compressor = make_pipeline(
        with_compressor=True
    )

    compressor.compress = lambda query, documents: None

    with pytest.raises(ValueError):
        pipeline.retrieve("RAG")


import pytest

from src.hybrid_retriever import HybridRetriever


# -----------------------------
# Fake Retrievers
# -----------------------------

class FakeSemanticRetriever:
    def __init__(self, results=None):
        self.results = [] if results is None else results
        self.calls = []

    def retrieve(self, query, top_k=5):
        self.calls.append((query, top_k))
        return self.results


class FakeBM25Retriever:
    def __init__(self, results=None):
        self.results = [] if results is None else results
        self.calls = []

    def retrieve(self, query, top_k=5):
        self.calls.append((query, top_k))
        return self.results


# -----------------------------
# Helper
# -----------------------------

def make_retriever(
    semantic_results=None,
    bm25_results=None,
    rrf_k=60,
    top_k=5
):
    semantic = FakeSemanticRetriever(semantic_results)
    bm25 = FakeBM25Retriever(bm25_results)

    hybrid = HybridRetriever(
        semantic,
        bm25,
        rrf_k=rrf_k,
        top_k=top_k
    )

    return hybrid, semantic, bm25


def document(chunk_id, content=None, metadata=None):
    return {
        "chunk_id": chunk_id,
        "content": content or f"Document {chunk_id}",
        "metadata": metadata or {}
    }


# -----------------------------
# Initialization Tests
# -----------------------------

def test_valid_initialization():
    hybrid, _, _ = make_retriever()
    assert hybrid.rrf_k == 60
    assert hybrid.top_k == 5


def test_custom_initialization():
    hybrid, _, _ = make_retriever(rrf_k=50, top_k=3)
    assert hybrid.rrf_k == 50
    assert hybrid.top_k == 3


def test_invalid_semantic_retriever():
    with pytest.raises(ValueError):
        HybridRetriever(
            object(),
            FakeBM25Retriever()
        )


def test_invalid_bm25_retriever():
    with pytest.raises(ValueError):
        HybridRetriever(
            FakeSemanticRetriever(),
            object()
        )


@pytest.mark.parametrize("value", [0, -1, True, "60"])
def test_invalid_rrf_k(value):
    with pytest.raises(ValueError):
        HybridRetriever(
            FakeSemanticRetriever(),
            FakeBM25Retriever(),
            rrf_k=value
        )


@pytest.mark.parametrize("value", [0, -1, 1.5, True, "5"])
def test_invalid_top_k(value):
    with pytest.raises(ValueError):
        HybridRetriever(
            FakeSemanticRetriever(),
            FakeBM25Retriever(),
            top_k=value
        )


# -----------------------------
# Query Validation Tests
# -----------------------------

def test_empty_query():
    hybrid, _, _ = make_retriever()

    with pytest.raises(ValueError):
        hybrid.retrieve("")


def test_whitespace_query():
    hybrid, _, _ = make_retriever()

    with pytest.raises(ValueError):
        hybrid.retrieve("   ")


def test_non_string_query():
    hybrid, _, _ = make_retriever()

    with pytest.raises(ValueError):
        hybrid.retrieve(123)


def test_invalid_runtime_top_k():
    hybrid, _, _ = make_retriever()

    with pytest.raises(ValueError):
        hybrid.retrieve("test", top_k=0)


# -----------------------------
# Retriever Invocation Tests
# -----------------------------

def test_semantic_retriever_called():
    hybrid, semantic, _ = make_retriever()

    hybrid.retrieve("RAG")

    assert semantic.calls == [("RAG", 5)]


def test_bm25_retriever_called():
    hybrid, _, bm25 = make_retriever()

    hybrid.retrieve("RAG")

    assert bm25.calls == [("RAG", 5)]


def test_custom_top_k_passed():
    hybrid, semantic, bm25 = make_retriever(top_k=3)

    hybrid.retrieve("RAG")

    assert semantic.calls[0][1] == 3
    assert bm25.calls[0][1] == 3


def test_runtime_top_k_passed():
    hybrid, semantic, bm25 = make_retriever()

    hybrid.retrieve("RAG", top_k=2)

    assert semantic.calls[0][1] == 2
    assert bm25.calls[0][1] == 2


# -----------------------------
# Result Validation Tests
# -----------------------------

def test_semantic_must_return_list():
    semantic = FakeSemanticRetriever()
    semantic.retrieve = lambda query, top_k=5: None

    hybrid = HybridRetriever(
        semantic,
        FakeBM25Retriever()
    )

    with pytest.raises(ValueError):
        hybrid.retrieve("RAG")


def test_bm25_must_return_list():
    bm25 = FakeBM25Retriever()
    bm25.retrieve = lambda query, top_k=5: None

    hybrid = HybridRetriever(
        FakeSemanticRetriever(),
        bm25
    )

    with pytest.raises(ValueError):
        hybrid.retrieve("RAG")


def test_semantic_result_must_be_dictionary():
    hybrid, semantic, _ = make_retriever(
        semantic_results=["invalid"]
    )

    with pytest.raises(ValueError):
        hybrid.retrieve("RAG")


def test_bm25_result_must_be_dictionary():
    hybrid, _, bm25 = make_retriever(
        bm25_results=["invalid"]
    )

    with pytest.raises(ValueError):
        hybrid.retrieve("RAG")


def test_document_without_identifier_or_content():
    hybrid, _, _ = make_retriever(
        semantic_results=[{"metadata": {}}]
    )

    with pytest.raises(ValueError):
        hybrid.retrieve("RAG")


# -----------------------------
# RRF Calculation Tests
# -----------------------------

def test_rrf_score_single_retriever():
    hybrid, _, _ = make_retriever(
        semantic_results=[document("1")]
    )

    result = hybrid.retrieve("RAG")

    expected = 1 / 61

    assert result["results"][0]["rrf_score"] == pytest.approx(expected)


def test_rrf_score_both_retrievers():
    hybrid, _, _ = make_retriever(
        semantic_results=[document("1")],
        bm25_results=[document("1")]
    )

    result = hybrid.retrieve("RAG")

    expected = (1 / 61) + (1 / 61)

    assert result["results"][0]["rrf_score"] == pytest.approx(expected)


def test_rrf_uses_rank_positions():
    hybrid, _, _ = make_retriever(
        semantic_results=[
            document("1"),
            document("2")
        ],
        bm25_results=[
            document("2"),
            document("1")
        ]
    )

    result = hybrid.retrieve("RAG")

    results = {
        item["chunk_id"]: item
        for item in result["results"]
    }

    expected = (1 / 61) + (1 / 62)

    assert results["1"]["rrf_score"] == pytest.approx(expected)
    assert results["2"]["rrf_score"] == pytest.approx(expected)


def test_document_retrieved_by_both_has_higher_score():
    hybrid, _, _ = make_retriever(
        semantic_results=[
            document("1"),
            document("2")
        ],
        bm25_results=[
            document("1")
        ]
    )

    result = hybrid.retrieve("RAG")

    scores = {
        item["chunk_id"]: item["rrf_score"]
        for item in result["results"]
    }

    assert scores["1"] > scores["2"]


def test_rrf_k_changes_score():
    hybrid, _, _ = make_retriever(
        semantic_results=[document("1")],
        rrf_k=10
    )

    result = hybrid.retrieve("RAG")

    assert result["results"][0]["rrf_score"] == pytest.approx(1 / 11)


def test_results_sorted_by_rrf_score():
    hybrid, _, _ = make_retriever(
        semantic_results=[
            document("1"),
            document("2")
        ],
        bm25_results=[
            document("2"),
            document("3")
        ]
    )

    result = hybrid.retrieve("RAG")
    scores = [item["rrf_score"] for item in result["results"]]

    assert scores == sorted(scores, reverse=True)


# -----------------------------
# Duplicate Handling Tests
# -----------------------------

def test_duplicate_across_retrievers_combined():
    hybrid, _, _ = make_retriever(
        semantic_results=[document("1")],
        bm25_results=[document("1")]
    )

    result = hybrid.retrieve("RAG")

    assert result["total_unique_results"] == 1


def test_duplicate_within_semantic_results_counted_once():
    hybrid, _, _ = make_retriever(
        semantic_results=[
            document("1"),
            document("1")
        ]
    )

    result = hybrid.retrieve("RAG")

    assert result["total_unique_results"] == 1
    assert result["results"][0]["semantic_rank"] == 1


def test_duplicate_within_bm25_results_counted_once():
    hybrid, _, _ = make_retriever(
        bm25_results=[
            document("1"),
            document("1")
        ]
    )

    result = hybrid.retrieve("RAG")

    assert result["total_unique_results"] == 1
    assert result["results"][0]["bm25_rank"] == 1


def test_content_used_when_chunk_id_missing():
    hybrid, _, _ = make_retriever(
        semantic_results=[
            {"content": "Same document"}
        ],
        bm25_results=[
            {"content": "Same document"}
        ]
    )

    result = hybrid.retrieve("RAG")

    assert result["total_unique_results"] == 1


def test_metadata_chunk_id_used():
    hybrid, _, _ = make_retriever(
        semantic_results=[
            {
                "content": "Document A",
                "metadata": {"chunk_id": "A"}
            }
        ],
        bm25_results=[
            {
                "content": "Document A",
                "metadata": {"chunk_id": "A"}
            }
        ]
    )

    result = hybrid.retrieve("RAG")

    assert result["total_unique_results"] == 1


# -----------------------------
# Retrieval Metadata Tests
# -----------------------------

def test_retrieved_by_semantic():
    hybrid, _, _ = make_retriever(
        semantic_results=[document("1")]
    )

    result = hybrid.retrieve("RAG")

    assert result["results"][0]["retrieved_by"] == ["semantic"]


def test_retrieved_by_bm25():
    hybrid, _, _ = make_retriever(
        bm25_results=[document("1")]
    )

    result = hybrid.retrieve("RAG")

    assert result["results"][0]["retrieved_by"] == ["bm25"]


def test_retrieved_by_both():
    hybrid, _, _ = make_retriever(
        semantic_results=[document("1")],
        bm25_results=[document("1")]
    )

    result = hybrid.retrieve("RAG")

    assert result["results"][0]["retrieved_by"] == [
        "semantic",
        "bm25"
    ]


def test_semantic_rank_recorded():
    hybrid, _, _ = make_retriever(
        semantic_results=[
            document("1"),
            document("2")
        ]
    )

    result = hybrid.retrieve("RAG")

    assert result["results"][1]["semantic_rank"] == 2


def test_bm25_rank_recorded():
    hybrid, _, _ = make_retriever(
        bm25_results=[
            document("1"),
            document("2")
        ]
    )

    result = hybrid.retrieve("RAG")

    assert result["results"][1]["bm25_rank"] == 2


def test_missing_rank_is_none():
    hybrid, _, _ = make_retriever(
        semantic_results=[document("1")]
    )

    result = hybrid.retrieve("RAG")

    assert result["results"][0]["bm25_rank"] is None


# -----------------------------
# Output Structure Tests
# -----------------------------

def test_output_structure():
    hybrid, _, _ = make_retriever()

    result = hybrid.retrieve("RAG")

    assert "query" in result
    assert "results" in result
    assert "semantic_result_count" in result
    assert "bm25_result_count" in result
    assert "total_unique_results" in result


def test_query_is_trimmed():
    hybrid, _, _ = make_retriever()

    result = hybrid.retrieve("  RAG  ")

    assert result["query"] == "RAG"


def test_result_limit():
    hybrid, _, _ = make_retriever(
        semantic_results=[
            document("1"),
            document("2"),
            document("3")
        ],
        bm25_results=[
            document("4"),
            document("5"),
            document("6")
        ]
    )

    result = hybrid.retrieve("RAG", top_k=2)

    assert len(result["results"]) == 2


def test_empty_results():
    hybrid, _, _ = make_retriever()

    result = hybrid.retrieve("RAG")

    assert result["results"] == []
    assert result["total_unique_results"] == 0


def test_semantic_result_count():
    hybrid, _, _ = make_retriever(
        semantic_results=[
            document("1"),
            document("2")
        ]
    )

    result = hybrid.retrieve("RAG")

    assert result["semantic_result_count"] == 2


def test_bm25_result_count():
    hybrid, _, _ = make_retriever(
        bm25_results=[
            document("1"),
            document("2"),
            document("3")
        ]
    )

    result = hybrid.retrieve("RAG")

    assert result["bm25_result_count"] == 3


def test_original_document_data_preserved():
    original = document("1")
    hybrid, _, _ = make_retriever(
        semantic_results=[original]
    )

    result = hybrid.retrieve("RAG")

    assert result["results"][0]["content"] == original["content"]
    assert result["results"][0]["metadata"] == original["metadata"]
    assert "rrf_score" not in original

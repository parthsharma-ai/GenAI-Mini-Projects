
import pytest

from src.cross_encoder_reranker import CrossEncoderReranker


# -----------------------------
# Fake Cross-Encoder
# -----------------------------

class FakeCrossEncoder:
    def __init__(self, scores=None):
        self.scores = [] if scores is None else scores
        self.calls = []

    def predict(self, pairs):
        self.calls.append(pairs)

        if callable(self.scores):
            return self.scores(pairs)

        return self.scores


# -----------------------------
# Helpers
# -----------------------------

def make_documents():
    return [
        {
            "chunk_id": "1",
            "content": "RAG combines retrieval with language models.",
            "metadata": {"source": "rag.txt"}
        },
        {
            "chunk_id": "2",
            "content": "BM25 is a keyword ranking algorithm.",
            "metadata": {"source": "bm25.txt"}
        },
        {
            "chunk_id": "3",
            "content": "Vector databases store embeddings.",
            "metadata": {"source": "vector.txt"}
        }
    ]


def make_reranker(scores=None):
    model = FakeCrossEncoder(scores)

    reranker = CrossEncoderReranker(model=model)

    return reranker, model


# -----------------------------
# Initialization Tests
# -----------------------------

def test_initialization_with_injected_model():
    reranker, _ = make_reranker()

    assert reranker.model is not None


def test_invalid_model():
    with pytest.raises(ValueError):
        CrossEncoderReranker(model=object())


def test_empty_model_name():
    with pytest.raises(ValueError):
        CrossEncoderReranker(model_name=" ")


# -----------------------------
# Query Validation Tests
# -----------------------------

def test_empty_query():
    reranker, _ = make_reranker()

    with pytest.raises(ValueError):
        reranker.rerank("", make_documents())


def test_whitespace_query():
    reranker, _ = make_reranker()

    with pytest.raises(ValueError):
        reranker.rerank("   ", make_documents())


def test_non_string_query():
    reranker, _ = make_reranker()

    with pytest.raises(ValueError):
        reranker.rerank(123, make_documents())


# -----------------------------
# Document Validation Tests
# -----------------------------

def test_documents_must_be_list():
    reranker, _ = make_reranker()

    with pytest.raises(ValueError):
        reranker.rerank("RAG", "invalid")


def test_invalid_document_type():
    reranker, _ = make_reranker()

    with pytest.raises(ValueError):
        reranker.rerank("RAG", ["invalid"])


def test_missing_document_content():
    reranker, _ = make_reranker()

    with pytest.raises(ValueError):
        reranker.rerank("RAG", [{"chunk_id": "1"}])


def test_non_string_document_content():
    reranker, _ = make_reranker()

    with pytest.raises(ValueError):
        reranker.rerank("RAG", [{"content": 123}])


def test_empty_documents():
    reranker, model = make_reranker()

    assert reranker.rerank("RAG", []) == []
    assert model.calls == []


def test_empty_content_documents_skipped():
    reranker, model = make_reranker([0.9])

    documents = [
        {"content": ""},
        {"content": "   "},
        {"content": "Valid document"}
    ]

    results = reranker.rerank("RAG", documents)

    assert len(results) == 1
    assert len(model.calls[0]) == 1


# -----------------------------
# Top K Tests
# -----------------------------

@pytest.mark.parametrize(
    "top_k",
    [0, -1, 1.5, True, "2"]
)
def test_invalid_top_k(top_k):
    reranker, _ = make_reranker()

    with pytest.raises(ValueError):
        reranker.rerank(
            "RAG",
            make_documents(),
            top_k=top_k
        )


def test_top_k_limits_results():
    reranker, _ = make_reranker([0.3, 0.9, 0.5])

    results = reranker.rerank(
        "RAG",
        make_documents(),
        top_k=2
    )

    assert len(results) == 2


def test_top_k_none_returns_all():
    reranker, _ = make_reranker([0.3, 0.9, 0.5])

    results = reranker.rerank(
        "RAG",
        make_documents()
    )

    assert len(results) == 3


# -----------------------------
# Prediction Tests
# -----------------------------

def test_model_predict_called():
    reranker, model = make_reranker([0.5, 0.7, 0.9])

    reranker.rerank("RAG", make_documents())

    assert len(model.calls) == 1


def test_query_document_pairs_generated():
    reranker, model = make_reranker([0.5, 0.7, 0.9])

    reranker.rerank("What is RAG?", make_documents())

    assert model.calls[0][0] == (
        "What is RAG?",
        "RAG combines retrieval with language models."
    )


def test_query_is_trimmed():
    reranker, model = make_reranker([0.5, 0.7, 0.9])

    reranker.rerank("  RAG  ", make_documents())

    assert model.calls[0][0][0] == "RAG"


def test_model_returns_one_score_per_document():
    reranker, _ = make_reranker([0.9])

    with pytest.raises(ValueError):
        reranker.rerank("RAG", make_documents())


def test_invalid_model_score():
    reranker, _ = make_reranker(["invalid"])

    with pytest.raises(ValueError):
        reranker.rerank("RAG", make_documents())


def test_model_score_conversion():
    reranker, _ = make_reranker(["0.8", "0.5", "0.3"])

    results = reranker.rerank("RAG", make_documents())

    assert results[0]["rerank_score"] == 0.8


# -----------------------------
# Ranking Tests
# -----------------------------

def test_documents_sorted_by_score():
    reranker, _ = make_reranker([0.2, 0.9, 0.5])

    results = reranker.rerank("RAG", make_documents())

    scores = [
        document["rerank_score"]
        for document in results
    ]

    assert scores == sorted(scores, reverse=True)


def test_highest_score_first():
    reranker, _ = make_reranker([0.2, 0.9, 0.5])

    results = reranker.rerank("RAG", make_documents())

    assert results[0]["chunk_id"] == "2"


def test_rerank_score_added():
    reranker, _ = make_reranker([0.2, 0.9, 0.5])

    results = reranker.rerank("RAG", make_documents())

    assert all("rerank_score" in item for item in results)


def test_metadata_preserved():
    reranker, _ = make_reranker([0.2, 0.9, 0.5])

    results = reranker.rerank("RAG", make_documents())

    result = next(
        item for item in results
        if item["chunk_id"] == "1"
    )

    assert result["metadata"]["source"] == "rag.txt"


def test_original_documents_not_modified():
    documents = make_documents()
    reranker, _ = make_reranker([0.2, 0.9, 0.5])

    reranker.rerank("RAG", documents)

    assert all(
        "rerank_score" not in document
        for document in documents
    )


def test_equal_scores_preserve_original_order():
    reranker, _ = make_reranker([0.5, 0.5, 0.5])

    results = reranker.rerank("RAG", make_documents())

    assert [item["chunk_id"] for item in results] == [
        "1", "2", "3"
    ]


# -----------------------------
# Edge Cases
# -----------------------------

def test_negative_scores_supported():
    reranker, _ = make_reranker([-0.5, -0.1, -0.3])

    results = reranker.rerank("RAG", make_documents())

    assert results[0]["chunk_id"] == "2"


def test_zero_scores_supported():
    reranker, _ = make_reranker([0.0, 0.0, 0.0])

    results = reranker.rerank("RAG", make_documents())

    assert len(results) == 3


def test_single_document():
    reranker, _ = make_reranker([0.9])

    results = reranker.rerank(
        "RAG",
        [{"content": "RAG document"}]
    )

    assert len(results) == 1


def test_empty_documents_after_filtering():
    reranker, model = make_reranker([])

    results = reranker.rerank(
        "RAG",
        [{"content": ""}, {"content": "  "}]
    )

    assert results == []
    assert model.calls == []


def test_model_returns_non_iterable():
    reranker, _ = make_reranker(0.5)

    with pytest.raises(ValueError):
        reranker.rerank("RAG", make_documents())


def test_model_returns_too_many_scores():
    reranker, _ = make_reranker([0.1, 0.2, 0.3, 0.4])

    with pytest.raises(ValueError):
        reranker.rerank("RAG", make_documents())


def test_model_returns_empty_scores():
    reranker, _ = make_reranker([])

    with pytest.raises(ValueError):
        reranker.rerank("RAG", make_documents())


def test_custom_model_receives_all_valid_documents():
    reranker, model = make_reranker([0.1, 0.2, 0.3])

    reranker.rerank("RAG", make_documents())

    assert len(model.calls[0]) == 3

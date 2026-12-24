
import pytest

from src.contextual_compressor import ContextualCompressor


# -----------------------------
# Fake Relevance Model
# -----------------------------

class FakeRelevanceModel:
    def __init__(self, scores):
        self.scores = scores
        self.calls = []

    def score(self, query, sentences):
        self.calls.append((query, sentences))

        if callable(self.scores):
            return self.scores(query, sentences)

        return self.scores


# -----------------------------
# Helpers
# -----------------------------

def sample_document():
    return {
        "chunk_id": "1",
        "content": (
            "RAG combines retrieval with language models. "
            "Machine learning uses data to learn patterns. "
            "RAG provides external knowledge to LLMs."
        ),
        "metadata": {"source": "rag.txt"}
    }


def make_compressor(
    threshold=0.5,
    max_sentences=None,
    scores=None
):
    model = (
        FakeRelevanceModel(scores)
        if scores is not None
        else None
    )

    compressor = ContextualCompressor(
        relevance_model=model,
        relevance_threshold=threshold,
        max_sentences=max_sentences
    )

    return compressor, model


# -----------------------------
# Initialization Tests
# -----------------------------

def test_default_initialization():
    compressor, _ = make_compressor()

    assert compressor.relevance_threshold == 0.5
    assert compressor.max_sentences is None


def test_custom_initialization():
    compressor, _ = make_compressor(
        threshold=0.7,
        max_sentences=2
    )

    assert compressor.relevance_threshold == 0.7
    assert compressor.max_sentences == 2


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1, "0.5", True]
)
def test_invalid_threshold(threshold):
    with pytest.raises(ValueError):
        ContextualCompressor(
            relevance_threshold=threshold
        )


@pytest.mark.parametrize(
    "max_sentences",
    [0, -1, 1.5, True, "2"]
)
def test_invalid_max_sentences(max_sentences):
    with pytest.raises(ValueError):
        ContextualCompressor(
            max_sentences=max_sentences
        )


def test_invalid_relevance_model():
    with pytest.raises(ValueError):
        ContextualCompressor(
            relevance_model=object()
        )


# -----------------------------
# Sentence Splitting Tests
# -----------------------------

def test_split_sentences():
    sentences = ContextualCompressor.split_sentences(
        "First sentence. Second sentence. Third sentence!"
    )

    assert sentences == [
        "First sentence.",
        "Second sentence.",
        "Third sentence!"
    ]


def test_split_empty_text():
    assert ContextualCompressor.split_sentences("") == []


def test_split_whitespace_text():
    assert ContextualCompressor.split_sentences("   ") == []


def test_split_non_string():
    with pytest.raises(ValueError):
        ContextualCompressor.split_sentences(123)


def test_split_single_sentence():
    result = ContextualCompressor.split_sentences(
        "This is one sentence."
    )

    assert result == ["This is one sentence."]


# -----------------------------
# Keyword Scoring Tests
# -----------------------------

def test_keyword_score_full_match():
    score = ContextualCompressor._keyword_score(
        "What is RAG",
        "RAG is a retrieval system"
    )

    assert score == pytest.approx(2 / 3)


def test_keyword_score_no_match():
    score = ContextualCompressor._keyword_score(
        "What is RAG",
        "Machine learning uses data"
    )

    assert score == 0.0


def test_keyword_score_case_insensitive():
    score = ContextualCompressor._keyword_score(
        "RAG",
        "rag combines retrieval"
    )

    assert score == 1.0


# -----------------------------
# Model Scoring Tests
# -----------------------------

def test_model_called():
    compressor, model = make_compressor(
        scores=[0.9, 0.2, 0.8]
    )

    compressor.compress_document(
        "What is RAG?",
        sample_document()
    )

    assert len(model.calls) == 1


def test_model_receives_query():
    compressor, model = make_compressor(
        scores=[0.9, 0.2, 0.8]
    )

    compressor.compress_document(
        "What is RAG?",
        sample_document()
    )

    assert model.calls[0][0] == "What is RAG?"


def test_model_score_count_mismatch():
    compressor, _ = make_compressor(scores=[0.9])

    with pytest.raises(ValueError):
        compressor.compress_document(
            "RAG",
            sample_document()
        )


def test_invalid_model_score():
    compressor, _ = make_compressor(
        scores=[0.9, "invalid", 0.8]
    )

    with pytest.raises(ValueError):
        compressor.compress_document(
            "RAG",
            sample_document()
        )


def test_model_score_out_of_range():
    compressor, _ = make_compressor(
        scores=[1.5, 0.2, 0.8]
    )

    with pytest.raises(ValueError):
        compressor.compress_document(
            "RAG",
            sample_document()
        )


def test_model_score_list_required():
    compressor, _ = make_compressor(scores=0.5)

    with pytest.raises(ValueError):
        compressor.compress_document(
            "RAG",
            sample_document()
        )


# -----------------------------
# Document Validation Tests
# -----------------------------

def test_invalid_query():
    compressor, _ = make_compressor()

    with pytest.raises(ValueError):
        compressor.compress_document(
            "",
            sample_document()
        )


def test_invalid_document_type():
    compressor, _ = make_compressor()

    with pytest.raises(ValueError):
        compressor.compress_document(
            "RAG",
            "invalid"
        )


def test_missing_content():
    compressor, _ = make_compressor()

    with pytest.raises(ValueError):
        compressor.compress_document(
            "RAG",
            {"chunk_id": "1"}
        )


def test_non_string_content():
    compressor, _ = make_compressor()

    with pytest.raises(ValueError):
        compressor.compress_document(
            "RAG",
            {"content": 123}
        )


def test_empty_document():
    compressor, _ = make_compressor()

    assert compressor.compress_document(
        "RAG",
        {"content": ""}
    ) is None


# -----------------------------
# Compression Tests
# -----------------------------

def test_relevant_sentences_retained():
    compressor, _ = make_compressor(
        scores=[0.9, 0.1, 0.8]
    )

    result = compressor.compress_document(
        "RAG",
        sample_document()
    )

    assert "RAG combines retrieval" in result["content"]
    assert "Machine learning" not in result["content"]


def test_irrelevant_sentences_removed():
    compressor, _ = make_compressor(
        scores=[0.1, 0.1, 0.1]
    )

    result = compressor.compress_document(
        "RAG",
        sample_document()
    )

    assert result is None


def test_threshold_boundary_included():
    compressor, _ = make_compressor(
        threshold=0.5,
        scores=[0.5, 0.4, 0.8]
    )

    result = compressor.compress_document(
        "RAG",
        sample_document()
    )

    assert "RAG combines retrieval" in result["content"]


def test_max_sentences_applied():
    compressor, _ = make_compressor(
        threshold=0.1,
        max_sentences=1,
        scores=[0.9, 0.7, 0.8]
    )

    result = compressor.compress_document(
        "RAG",
        sample_document()
    )

    assert result["compression"]["compressed_sentence_count"] == 1


def test_original_order_preserved():
    compressor, _ = make_compressor(
        scores=[0.8, 0.9, 0.7]
    )

    result = compressor.compress_document(
        "RAG",
        sample_document()
    )

    assert result["content"].startswith("RAG combines retrieval")


def test_metadata_preserved():
    compressor, _ = make_compressor(
        scores=[0.9, 0.2, 0.8]
    )

    result = compressor.compress_document(
        "RAG",
        sample_document()
    )

    assert result["metadata"]["source"] == "rag.txt"


def test_chunk_id_preserved():
    compressor, _ = make_compressor(
        scores=[0.9, 0.2, 0.8]
    )

    result = compressor.compress_document(
        "RAG",
        sample_document()
    )

    assert result["chunk_id"] == "1"


def test_compression_metadata_added():
    compressor, _ = make_compressor(
        scores=[0.9, 0.2, 0.8]
    )

    result = compressor.compress_document(
        "RAG",
        sample_document()
    )

    assert "compression" in result


def test_compression_ratio():
    compressor, _ = make_compressor(
        scores=[1.0, 0.0, 0.0]
    )

    result = compressor.compress_document(
        "RAG",
        sample_document()
    )

    ratio = result["compression"]["compression_ratio"]

    assert 0 < ratio < 1


def test_original_document_not_modified():
    document = sample_document()

    compressor, _ = make_compressor(
        scores=[0.9, 0.2, 0.8]
    )

    compressor.compress_document("RAG", document)

    assert "compression" not in document


# -----------------------------
# Multiple Document Tests
# -----------------------------

def test_compress_multiple_documents():
    compressor, _ = make_compressor()

    documents = [
        {"content": "RAG uses retrieval and language models."},
        {"content": "Machine learning uses data."}
    ]

    results = compressor.compress("RAG", documents)

    assert isinstance(results, list)


def test_compress_returns_list():
    compressor, _ = make_compressor()

    results = compressor.compress(
        "RAG",
        [sample_document()]
    )

    assert isinstance(results, list)


def test_compress_empty_documents():
    compressor, _ = make_compressor()

    assert compressor.compress("RAG", []) == []


def test_compress_invalid_documents():
    compressor, _ = make_compressor()

    with pytest.raises(ValueError):
        compressor.compress("RAG", "invalid")


def test_compress_invalid_query():
    compressor, _ = make_compressor()

    with pytest.raises(ValueError):
        compressor.compress("", [sample_document()])


def test_compress_filters_irrelevant_documents():
    compressor, _ = make_compressor(
        scores=[0.0, 0.0, 0.0]
    )

    results = compressor.compress(
        "RAG",
        [sample_document()]
    )

    assert results == []


def test_compress_preserves_document_count_when_relevant():
    compressor, _ = make_compressor(
        scores=[0.9, 0.9, 0.9]
    )

    documents = [
        sample_document(),
        sample_document()
    ]

    results = compressor.compress("RAG", documents)

    assert len(results) == 2

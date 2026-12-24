
import pytest

from src.bm25_retriever import BM25Retriever


@pytest.fixture
def sample_documents():
    return [
        {
            "chunk_id": "1",
            "content": "Retrieval augmented generation combines retrieval and language models.",
            "metadata": {"source": "rag.txt"}
        },
        {
            "chunk_id": "2",
            "content": "BM25 is a keyword based search ranking algorithm.",
            "metadata": {"source": "bm25.txt"}
        },
        {
            "chunk_id": "3",
            "content": "Vector databases store document embeddings for semantic search.",
            "metadata": {"source": "vector.txt"}
        },
        {
            "chunk_id": "4",
            "content": "Language models generate responses using contextual information.",
            "metadata": {"source": "llm.txt"}
        }
    ]


@pytest.fixture
def retriever(sample_documents):
    return BM25Retriever(sample_documents)


# Initialization tests

def test_initialization():
    bm25 = BM25Retriever()
    assert bm25.get_document_count() == 0


def test_initialization_with_documents(sample_documents):
    bm25 = BM25Retriever(sample_documents)
    assert bm25.get_document_count() == 4


def test_custom_parameters(sample_documents):
    bm25 = BM25Retriever(sample_documents, k1=2.0, b=0.5)
    assert bm25.k1 == 2.0
    assert bm25.b == 0.5


@pytest.mark.parametrize("k1", [0, -1, True, "1.5"])
def test_invalid_k1(k1):
    with pytest.raises(ValueError):
        BM25Retriever(k1=k1)


@pytest.mark.parametrize("b", [-0.1, 1.1, True, "0.5"])
def test_invalid_b(b):
    with pytest.raises(ValueError):
        BM25Retriever(b=b)


def test_documents_must_be_list():
    with pytest.raises(ValueError):
        BM25Retriever("invalid")


# Tokenization tests

def test_tokenize_lowercase():
    assert BM25Retriever.tokenize("HELLO World") == ["hello", "world"]


def test_tokenize_punctuation():
    assert BM25Retriever.tokenize("Hello, World!") == ["hello", "world"]


def test_tokenize_numbers():
    assert BM25Retriever.tokenize("RAG 2026") == ["rag", "2026"]


def test_tokenize_empty_text():
    assert BM25Retriever.tokenize("") == []


def test_tokenize_non_string():
    with pytest.raises(ValueError):
        BM25Retriever.tokenize(123)


# Index creation tests

def test_fit_returns_self(sample_documents):
    bm25 = BM25Retriever()
    assert bm25.fit(sample_documents) is bm25


def test_fit_document_count(sample_documents):
    bm25 = BM25Retriever()
    bm25.fit(sample_documents)
    assert bm25.get_document_count() == 4


def test_fit_invalid_documents():
    bm25 = BM25Retriever()

    with pytest.raises(ValueError):
        bm25.fit("invalid")


def test_fit_invalid_document_type():
    bm25 = BM25Retriever()

    with pytest.raises(ValueError):
        bm25.fit(["invalid document"])


def test_fit_missing_content():
    bm25 = BM25Retriever()

    with pytest.raises(ValueError):
        bm25.fit([{"chunk_id": "1"}])


def test_fit_non_string_content():
    bm25 = BM25Retriever()

    with pytest.raises(ValueError):
        bm25.fit([{"content": 123}])


def test_empty_documents_are_skipped():
    bm25 = BM25Retriever([
        {"content": "Valid document"},
        {"content": ""},
        {"content": "   "}
    ])

    assert bm25.get_document_count() == 1


def test_all_empty_documents():
    bm25 = BM25Retriever([
        {"content": ""},
        {"content": "   "}
    ])

    assert bm25.get_document_count() == 0


def test_fit_replaces_previous_index():
    bm25 = BM25Retriever([
        {"content": "Old document"}
    ])

    bm25.fit([
        {"content": "New document"}
    ])

    assert bm25.get_document_count() == 1
    assert bm25.documents[0]["content"] == "New document"


# Retrieval tests

def test_retrieve_returns_list(retriever):
    results = retriever.retrieve("BM25 keyword search")
    assert isinstance(results, list)


def test_retrieve_relevant_document_first(retriever):
    results = retriever.retrieve("BM25 keyword ranking algorithm")
    assert results[0]["chunk_id"] == "2"


def test_retrieve_contains_score(retriever):
    results = retriever.retrieve("BM25 keyword search")
    assert "score" in results[0]
    assert isinstance(results[0]["score"], float)


def test_retrieve_respects_top_k(retriever):
    results = retriever.retrieve("language models", top_k=1)
    assert len(results) <= 1


def test_retrieve_preserves_metadata(retriever):
    results = retriever.retrieve("BM25 keyword")
    assert results[0]["metadata"]["source"] == "bm25.txt"


def test_retrieve_no_matching_terms(retriever):
    results = retriever.retrieve("quantum astronomy")
    assert results == []


def test_retrieve_empty_query(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve("")


def test_retrieve_whitespace_query(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve("   ")


def test_retrieve_non_string_query(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve(123)


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True, "5"])
def test_retrieve_invalid_top_k(retriever, top_k):
    with pytest.raises(ValueError):
        retriever.retrieve("BM25", top_k=top_k)


def test_retrieve_from_empty_index():
    bm25 = BM25Retriever()
    assert bm25.retrieve("BM25 search") == []


def test_retrieve_with_punctuation(retriever):
    results = retriever.retrieve("BM25, keyword-based ranking!")
    assert results[0]["chunk_id"] == "2"


def test_retrieve_does_not_modify_original_documents(sample_documents):
    original = [document.copy() for document in sample_documents]

    bm25 = BM25Retriever(sample_documents)
    bm25.retrieve("BM25 keyword")

    assert sample_documents == original


# Utility tests

def test_get_document_count(retriever):
    assert retriever.get_document_count() == 4


def test_clear_index(retriever):
    retriever.clear()

    assert retriever.get_document_count() == 0
    assert retriever.bm25 is None


def test_retrieve_after_clear(retriever):
    retriever.clear()

    assert retriever.retrieve("BM25 keyword") == []


def test_refit_after_clear(sample_documents):
    bm25 = BM25Retriever(sample_documents)
    bm25.clear()
    bm25.fit(sample_documents)

    assert bm25.get_document_count() == 4
    assert bm25.retrieve("BM25 keyword")


def test_document_without_chunk_id_is_supported():
    bm25 = BM25Retriever([
        {"content": "BM25 keyword retrieval algorithm"}
    ])

    results = bm25.retrieve("BM25 keyword")

    assert len(results) == 1
    assert results[0]["content"] == "BM25 keyword retrieval algorithm"

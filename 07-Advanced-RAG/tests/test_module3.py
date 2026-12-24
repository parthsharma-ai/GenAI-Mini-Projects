
import pytest

from src.multi_query_retriever import MultiQueryRetriever


# -----------------------------
# Fake Components
# -----------------------------

class FakeQueryExpander:
    def __init__(self, queries=None):
        self.queries = (
            ["original query", "alternative query"]
            if queries is None
            else queries
        )
        self.calls = []

    def expand_query(self, query):
        self.calls.append(query)
        return self.queries


class FakeEmbeddingGenerator:
    def __init__(self):
        self.calls = []

    def generate_query_embedding(self, query):
        self.calls.append(query)
        return [0.1, 0.2, 0.3]


class FakeVectorDatabase:
    def __init__(self, responses=None):
        self.responses = responses or {}
        self.calls = []

    def search_by_embedding(self, embedding, top_k=5):
        self.calls.append((embedding, top_k))

        query_index = len(self.calls) - 1
        query_names = list(self.responses.keys())

        if query_index < len(query_names):
            return self.responses[query_names[query_index]]

        return []


# -----------------------------
# Helper Function
# -----------------------------

def make_retriever(queries=None, responses=None, top_k=5):
    if queries is None:
        queries = ["original query", "alternative query"]

    expander = FakeQueryExpander(queries)
    embedder = FakeEmbeddingGenerator()
    database = FakeVectorDatabase(responses)

    retriever = MultiQueryRetriever(
        expander,
        embedder,
        database,
        top_k=top_k
    )

    return retriever, expander, embedder, database


# -----------------------------
# Initialization Tests
# -----------------------------

def test_valid_initialization():
    retriever, _, _, _ = make_retriever()
    assert retriever.top_k == 5


def test_custom_top_k():
    retriever, _, _, _ = make_retriever(top_k=3)
    assert retriever.top_k == 3


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True, "5", None])
def test_invalid_top_k(top_k):
    with pytest.raises(ValueError):
        make_retriever(top_k=top_k)


def test_invalid_query_expander():
    with pytest.raises(ValueError):
        MultiQueryRetriever(
            object(),
            FakeEmbeddingGenerator(),
            FakeVectorDatabase()
        )


def test_invalid_embedding_generator():
    with pytest.raises(ValueError):
        MultiQueryRetriever(
            FakeQueryExpander(),
            object(),
            FakeVectorDatabase()
        )


def test_invalid_vector_database():
    with pytest.raises(ValueError):
        MultiQueryRetriever(
            FakeQueryExpander(),
            FakeEmbeddingGenerator(),
            object()
        )


# -----------------------------
# Query Validation Tests
# -----------------------------

@pytest.mark.parametrize("query", ["", "   ", "\n", "\t"])
def test_empty_query(query):
    retriever, _, _, _ = make_retriever()

    with pytest.raises(ValueError):
        retriever.retrieve(query)


def test_non_string_query():
    retriever, _, _, _ = make_retriever()

    with pytest.raises(ValueError):
        retriever.retrieve(123)


def test_invalid_runtime_top_k():
    retriever, _, _, _ = make_retriever()

    with pytest.raises(ValueError):
        retriever.retrieve("test query", top_k=0)


# -----------------------------
# Query Expansion Tests
# -----------------------------

def test_query_expander_called():
    retriever, expander, _, _ = make_retriever()

    retriever.retrieve("What is RAG?")

    assert expander.calls == ["What is RAG?"]


def test_empty_expanded_queries():
    retriever, _, _, _ = make_retriever([])

    with pytest.raises(ValueError):
        retriever.retrieve("original")


def test_non_list_expanded_queries():
    retriever, _, _, _ = make_retriever()
    retriever.query_expander.queries = "not a list"

    with pytest.raises(ValueError):
        retriever.retrieve("original")


def test_non_string_expanded_query():
    retriever, _, _, _ = make_retriever(
        ["valid query", 123]
    )

    with pytest.raises(ValueError):
        retriever.retrieve("original")


def test_blank_expanded_queries_are_ignored():
    retriever, _, embedder, _ = make_retriever(
        ["   ", "valid query", ""]
    )

    result = retriever.retrieve("original")

    assert result["expanded_queries"] == ["valid query"]
    assert embedder.calls == ["valid query"]


def test_all_blank_expanded_queries():
    retriever, _, _, _ = make_retriever([" ", ""])

    with pytest.raises(ValueError):
        retriever.retrieve("original")


def test_duplicate_queries_removed():
    retriever, _, embedder, _ = make_retriever(
        ["RAG", "rag", "RAG system"]
    )

    result = retriever.retrieve("original")

    assert result["expanded_queries"] == ["RAG", "RAG system"]
    assert len(embedder.calls) == 2


# -----------------------------
# Embedding Tests
# -----------------------------

def test_embedding_generated_for_each_query():
    retriever, _, embedder, _ = make_retriever(
        ["query one", "query two"]
    )

    retriever.retrieve("original")

    assert embedder.calls == ["query one", "query two"]


def test_none_embedding_raises_error():
    retriever, _, embedder, _ = make_retriever(
        ["query one"]
    )

    embedder.generate_query_embedding = lambda query: None

    with pytest.raises(ValueError):
        retriever.retrieve("original")


# -----------------------------
# Vector Database Tests
# -----------------------------

def test_vector_database_called_for_each_query():
    retriever, _, _, database = make_retriever(
        ["query one", "query two"]
    )

    retriever.retrieve("original")

    assert len(database.calls) == 2


def test_top_k_passed_to_vector_database():
    retriever, _, _, database = make_retriever(
        ["query one"],
        top_k=3
    )

    retriever.retrieve("original")

    assert database.calls[0][1] == 3


def test_runtime_top_k_passed_to_database():
    retriever, _, _, database = make_retriever(
        ["query one"]
    )

    retriever.retrieve("original", top_k=2)

    assert database.calls[0][1] == 2


def test_invalid_database_response():
    retriever, _, _, database = make_retriever(
        ["query one"]
    )

    database.search_by_embedding = lambda embedding, top_k=5: None

    with pytest.raises(ValueError):
        retriever.retrieve("original")


def test_invalid_result_type():
    retriever, _, _, database = make_retriever(
        ["query one"]
    )

    database.search_by_embedding = lambda embedding, top_k=5: [
        "not a dictionary"
    ]

    with pytest.raises(ValueError):
        retriever.retrieve("original")


def test_result_without_id_or_content():
    retriever, _, _, database = make_retriever(
        ["query one"]
    )

    database.search_by_embedding = lambda embedding, top_k=5: [
        {"metadata": {"source": "test.txt"}}
    ]

    with pytest.raises(ValueError):
        retriever.retrieve("original")


# -----------------------------
# Result Combination Tests
# -----------------------------

def test_retrieval_returns_expected_structure():
    retriever, _, _, _ = make_retriever(
        ["query one"]
    )

    result = retriever.retrieve("original")

    assert "original_query" in result
    assert "expanded_queries" in result
    assert "results" in result
    assert "total_queries" in result
    assert "total_unique_results" in result


def test_original_query_preserved():
    retriever, _, _, _ = make_retriever()

    result = retriever.retrieve("  What is RAG?  ")

    assert result["original_query"] == "What is RAG?"


def test_unique_results_combined():
    responses = {
        "first": [
            {"chunk_id": "1", "content": "Document A"},
            {"chunk_id": "2", "content": "Document B"}
        ],
        "second": [
            {"chunk_id": "1", "content": "Document A"},
            {"chunk_id": "3", "content": "Document C"}
        ]
    }

    retriever, _, _, _ = make_retriever(
        ["first", "second"],
        responses=responses
    )

    result = retriever.retrieve("original")

    assert result["total_unique_results"] == 3


def test_duplicate_result_tracks_matched_queries():
    responses = {
        "first": [
            {"chunk_id": "1", "content": "Document A"}
        ],
        "second": [
            {"chunk_id": "1", "content": "Document A"}
        ]
    }

    retriever, _, _, _ = make_retriever(
        ["first", "second"],
        responses=responses
    )

    result = retriever.retrieve("original")

    document = result["results"][0]

    assert document["matched_queries"] == ["first", "second"]


def test_query_ranks_are_recorded():
    responses = {
        "first": [
            {"chunk_id": "1", "content": "Document A"},
            {"chunk_id": "2", "content": "Document B"}
        ]
    }

    retriever, _, _, _ = make_retriever(
        ["first"],
        responses=responses
    )

    result = retriever.retrieve("original")

    assert result["results"][0]["query_ranks"] == [
        {"query": "first", "rank": 1}
    ]
    assert result["results"][1]["query_ranks"] == [
        {"query": "first", "rank": 2}
    ]


def test_result_id_from_metadata():
    responses = {
        "first": [
            {
                "content": "Document A",
                "metadata": {"chunk_id": "metadata-id"}
            }
        ]
    }

    retriever, _, _, _ = make_retriever(
        ["first"],
        responses=responses
    )

    result = retriever.retrieve("original")

    assert result["total_unique_results"] == 1


def test_result_deduplication_by_content():
    responses = {
        "first": [
            {"content": "Same document"}
        ],
        "second": [
            {"content": "Same document"}
        ]
    }

    retriever, _, _, _ = make_retriever(
        ["first", "second"],
        responses=responses
    )

    result = retriever.retrieve("original")

    assert result["total_unique_results"] == 1


def test_different_content_remains_separate():
    responses = {
        "first": [
            {"content": "Document A"},
            {"content": "Document B"}
        ]
    }

    retriever, _, _, _ = make_retriever(
        ["first"],
        responses=responses
    )

    result = retriever.retrieve("original")

    assert result["total_unique_results"] == 2


def test_empty_database_results():
    responses = {
        "first": []
    }

    retriever, _, _, _ = make_retriever(
        ["first"],
        responses=responses
    )

    result = retriever.retrieve("original")

    assert result["results"] == []
    assert result["total_unique_results"] == 0


def test_total_queries_count():
    retriever, _, _, _ = make_retriever(
        ["query one", "query two", "query three"]
    )

    result = retriever.retrieve("original")

    assert result["total_queries"] == 3


def test_total_unique_results_count():
    responses = {
        "first": [
            {"chunk_id": "1", "content": "A"},
            {"chunk_id": "2", "content": "B"}
        ],
        "second": [
            {"chunk_id": "2", "content": "B"},
            {"chunk_id": "3", "content": "C"}
        ]
    }

    retriever, _, _, _ = make_retriever(
        ["first", "second"],
        responses=responses
    )

    result = retriever.retrieve("original")

    assert result["total_unique_results"] == 3


import pytest

from src.history_aware_retriever import HistoryAwareRetriever


class FakeMemory:
    def __init__(self, history=None):
        self.history = history or []
        self.last_session_id = None

    def get_history(self, session_id):
        self.last_session_id = session_id
        return self.history


class FakeRewriter:
    def __init__(self, response="What are the advantages of RAG?"):
        self.response = response
        self.last_query = None
        self.last_history = None
        self.call_count = 0

    def rewrite_query(self, query, history):
        self.last_query = query
        self.last_history = history
        self.call_count += 1
        return self.response


class FakeEmbeddingGenerator:
    def __init__(self, embedding=None):
        self.embedding = (
            [0.1, 0.2, 0.3]
            if embedding is None
            else embedding
        )
        self.last_query = None
        self.call_count = 0

    def generate_query_embedding(self, query):
        self.last_query = query
        self.call_count += 1
        return self.embedding


class FakeVectorDatabase:
    def __init__(self, results=None):
        self.results = (
            [{"id": "chunk_1", "content": "RAG information"}]
            if results is None
            else results
        )
        self.last_embedding = None
        self.last_top_k = None
        self.last_filter = None
        self.call_count = 0

    def search_by_embedding(
        self,
        query_embedding,
        top_k=5,
        metadata_filter=None,
    ):
        self.last_embedding = query_embedding
        self.last_top_k = top_k
        self.last_filter = metadata_filter
        self.call_count += 1
        return self.results


@pytest.fixture
def components():
    history = [
        {"role": "user", "content": "What is RAG?"},
        {"role": "assistant", "content": "RAG means Retrieval-Augmented Generation."},
    ]

    memory = FakeMemory(history)
    rewriter = FakeRewriter()
    embeddings = FakeEmbeddingGenerator()
    database = FakeVectorDatabase()

    return memory, rewriter, embeddings, database


@pytest.fixture
def retriever(components):
    memory, rewriter, embeddings, database = components

    return HistoryAwareRetriever(
        query_rewriter=rewriter,
        embedding_generator=embeddings,
        vector_database=database,
        conversation_memory=memory,
    )


def test_initialization(retriever):
    assert isinstance(retriever, HistoryAwareRetriever)


def test_retrieve_returns_dictionary(retriever):
    result = retriever.retrieve("What are its advantages?", "session_1")
    assert isinstance(result, dict)


def test_result_contains_original_query(retriever):
    result = retriever.retrieve("What are its advantages?", "session_1")
    assert result["original_query"] == "What are its advantages?"


def test_result_contains_rewritten_query(retriever):
    result = retriever.retrieve("What are its advantages?", "session_1")
    assert result["rewritten_query"] == "What are the advantages of RAG?"


def test_result_contains_session_id(retriever):
    result = retriever.retrieve("Explain it.", "session_1")
    assert result["session_id"] == "session_1"


def test_result_contains_history(retriever, components):
    result = retriever.retrieve("Explain it.", "session_1")
    memory, _, _, _ = components
    assert result["history"] == memory.history


def test_result_contains_retrieved_documents(retriever):
    result = retriever.retrieve("Explain it.", "session_1")
    assert result["results"][0]["id"] == "chunk_1"


def test_memory_receives_session_id(retriever, components):
    retriever.retrieve("Explain it.", "session_1")
    memory, _, _, _ = components
    assert memory.last_session_id == "session_1"


def test_rewriter_receives_query_and_history(retriever, components):
    retriever.retrieve("What are its advantages?", "session_1")
    _, rewriter, _, _ = components
    assert rewriter.last_query == "What are its advantages?"
    assert rewriter.last_history is not None


def test_embedding_uses_rewritten_query(retriever, components):
    retriever.retrieve("What are its advantages?", "session_1")
    _, _, embeddings, _ = components
    assert embeddings.last_query == "What are the advantages of RAG?"


def test_database_receives_embedding(retriever, components):
    retriever.retrieve("Explain it.", "session_1")
    _, _, embeddings, database = components
    assert database.last_embedding == embeddings.embedding


def test_default_top_k(retriever, components):
    retriever.retrieve("Explain it.", "session_1")
    _, _, _, database = components
    assert database.last_top_k == 5


def test_custom_top_k(retriever, components):
    retriever.retrieve("Explain it.", "session_1", top_k=3)
    _, _, _, database = components
    assert database.last_top_k == 3


def test_metadata_filter_is_forwarded(retriever, components):
    filter_value = {"source": "report.pdf"}
    retriever.retrieve(
        "Explain it.", "session_1",
        metadata_filter=filter_value,
    )
    _, _, _, database = components
    assert database.last_filter == filter_value


def test_empty_results(retriever, components):
    _, _, _, database = components
    database.results = []

    result = retriever.retrieve("Explain it.", "session_1")
    assert result["results"] == []


def test_invalid_query_type(retriever):
    with pytest.raises(TypeError):
        retriever.retrieve(123, "session_1")


def test_empty_query(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve("  ", "session_1")


def test_invalid_session_id_type(retriever):
    with pytest.raises(TypeError):
        retriever.retrieve("Explain it.", 123)


def test_empty_session_id(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve("Explain it.", " ")


def test_invalid_top_k(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve("Explain it.", "session_1", top_k=0)


def test_boolean_top_k(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve("Explain it.", "session_1", top_k=True)


def test_invalid_metadata_filter(retriever):
    with pytest.raises(TypeError):
        retriever.retrieve(
            "Explain it.", "session_1",
            metadata_filter="invalid",
        )


def test_invalid_history_type(components):
    memory, rewriter, embeddings, database = components
    memory.history = "invalid"

    retriever = HistoryAwareRetriever(
        rewriter, embeddings, database, memory
    )

    with pytest.raises(TypeError):
        retriever.retrieve("Explain it.", "session_1")


def test_empty_rewritten_query(components):
    memory, _, embeddings, database = components
    rewriter = FakeRewriter(response=" ")

    retriever = HistoryAwareRetriever(
        rewriter, embeddings, database, memory
    )

    with pytest.raises(ValueError):
        retriever.retrieve("Explain it.", "session_1")


def test_invalid_rewritten_query_type(components):
    memory, _, embeddings, database = components
    rewriter = FakeRewriter(response=None)

    retriever = HistoryAwareRetriever(
        rewriter, embeddings, database, memory
    )

    with pytest.raises(TypeError):
        retriever.retrieve("Explain it.", "session_1")


def test_none_embedding(components):
    memory, rewriter, _, database = components
    embeddings = FakeEmbeddingGenerator(embedding=None)
    embeddings.embedding = None

    retriever = HistoryAwareRetriever(
        rewriter, embeddings, database, memory
    )

    with pytest.raises(ValueError):
        retriever.retrieve("Explain it.", "session_1")


def test_invalid_database_result_type(components):
    memory, rewriter, embeddings, _ = components
    database = FakeVectorDatabase(results=None)
    database.results = "invalid"

    retriever = HistoryAwareRetriever(
        rewriter, embeddings, database, memory
    )

    with pytest.raises(TypeError):
        retriever.retrieve("Explain it.", "session_1")


def test_invalid_component_method():
    with pytest.raises(TypeError):
        HistoryAwareRetriever(
            query_rewriter=object(),
            embedding_generator=object(),
            vector_database=object(),
            conversation_memory=object(),
        )


def test_each_component_called_once(retriever, components):
    retriever.retrieve("Explain it.", "session_1")
    _, rewriter, embeddings, database = components

    assert rewriter.call_count == 1
    assert embeddings.call_count == 1
    assert database.call_count == 1

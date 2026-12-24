
import pytest

from src.parent_child_retriever import ParentChildRetriever


# -----------------------------
# Fake Child Retriever
# -----------------------------

class FakeChildRetriever:
    def __init__(self, results=None):
        self.results = [] if results is None else results
        self.calls = []

    def retrieve(self, query, top_k=5):
        self.calls.append((query, top_k))
        return self.results


# -----------------------------
# Helpers
# -----------------------------

def make_documents():
    return [
        {
            "chunk_id": "parent_1",
            "content": (
                "Retrieval augmented generation combines document "
                "retrieval with language models to generate accurate "
                "answers using external knowledge sources."
            ),
            "metadata": {"source": "rag.txt"}
        },
        {
            "chunk_id": "parent_2",
            "content": (
                "Vector databases store embeddings and support "
                "similarity search across document collections."
            ),
            "metadata": {"source": "vector.txt"}
        }
    ]


def make_retriever(results=None, child_size=5, child_overlap=1):
    child_retriever = FakeChildRetriever(results)

    retriever = ParentChildRetriever(
        child_retriever,
        child_size=child_size,
        child_overlap=child_overlap
    )

    return retriever, child_retriever


# -----------------------------
# Initialization Tests
# -----------------------------

def test_initialization():
    retriever, _ = make_retriever()

    assert retriever.child_size == 5
    assert retriever.child_overlap == 1


def test_custom_initialization():
    retriever, _ = make_retriever(
        child_size=10,
        child_overlap=2
    )

    assert retriever.child_size == 10
    assert retriever.child_overlap == 2


def test_invalid_child_retriever():
    with pytest.raises(ValueError):
        ParentChildRetriever(object())


@pytest.mark.parametrize(
    "child_size",
    [0, -1, 1.5, True, "5"]
)
def test_invalid_child_size(child_size):
    with pytest.raises(ValueError):
        ParentChildRetriever(
            FakeChildRetriever(),
            child_size=child_size
        )


@pytest.mark.parametrize(
    "overlap",
    [-1, 5, 6, 1.5, True, "1"]
)
def test_invalid_overlap(overlap):
    with pytest.raises(ValueError):
        ParentChildRetriever(
            FakeChildRetriever(),
            child_size=5,
            child_overlap=overlap
        )


# -----------------------------
# Child Splitting Tests
# -----------------------------

def test_split_into_children():
    retriever, _ = make_retriever(child_size=3, child_overlap=0)

    chunks = retriever.split_into_children(
        "one two three four five six"
    )

    assert chunks == [
        "one two three",
        "four five six"
    ]


def test_child_overlap():
    retriever, _ = make_retriever(child_size=4, child_overlap=2)

    chunks = retriever.split_into_children(
        "one two three four five six"
    )

    assert chunks == [
        "one two three four",
        "three four five six"
    ]


def test_empty_text():
    retriever, _ = make_retriever()

    assert retriever.split_into_children("") == []


def test_whitespace_text():
    retriever, _ = make_retriever()

    assert retriever.split_into_children("   ") == []


def test_non_string_text():
    retriever, _ = make_retriever()

    with pytest.raises(ValueError):
        retriever.split_into_children(123)


def test_single_child():
    retriever, _ = make_retriever(child_size=5)

    chunks = retriever.split_into_children("one two")

    assert chunks == ["one two"]


def test_last_child_can_be_smaller():
    retriever, _ = make_retriever(child_size=3, child_overlap=0)

    chunks = retriever.split_into_children(
        "one two three four"
    )

    assert chunks[-1] == "four"


# -----------------------------
# Document Addition Tests
# -----------------------------

def test_add_documents():
    retriever, _ = make_retriever()

    children = retriever.add_documents(make_documents())

    assert len(children) > 0


def test_parent_count():
    retriever, _ = make_retriever()

    retriever.add_documents(make_documents())

    assert retriever.get_parent_count() == 2


def test_child_count():
    retriever, _ = make_retriever()

    retriever.add_documents(make_documents())

    assert retriever.get_child_count() > 0


def test_parent_id_preserved():
    retriever, _ = make_retriever()

    retriever.add_documents(make_documents())

    assert "parent_1" in retriever.parents


def test_child_parent_mapping():
    retriever, _ = make_retriever()

    children = retriever.add_documents(make_documents())

    assert all(
        child["parent_id"] in retriever.parents
        for child in children
    )


def test_generated_child_ids_are_unique():
    retriever, _ = make_retriever()

    children = retriever.add_documents(make_documents())

    ids = [child["chunk_id"] for child in children]

    assert len(ids) == len(set(ids))


def test_invalid_documents():
    retriever, _ = make_retriever()

    with pytest.raises(ValueError):
        retriever.add_documents("invalid")


def test_invalid_document_type():
    retriever, _ = make_retriever()

    with pytest.raises(ValueError):
        retriever.add_documents(["invalid"])


def test_missing_content():
    retriever, _ = make_retriever()

    with pytest.raises(ValueError):
        retriever.add_documents([{"chunk_id": "1"}])


def test_non_string_content():
    retriever, _ = make_retriever()

    with pytest.raises(ValueError):
        retriever.add_documents([{"content": 123}])


def test_empty_documents_skipped():
    retriever, _ = make_retriever()

    retriever.add_documents([
        {"content": ""},
        {"content": "Valid content"}
    ])

    assert retriever.get_parent_count() == 1


def test_duplicate_parent_ids():
    retriever, _ = make_retriever()

    with pytest.raises(ValueError):
        retriever.add_documents([
            {"chunk_id": "same", "content": "First document"},
            {"chunk_id": "same", "content": "Second document"}
        ])


def test_default_parent_ids():
    retriever, _ = make_retriever()

    retriever.add_documents([
        {"content": "First document"},
        {"content": "Second document"}
    ])

    assert "parent_0" in retriever.parents
    assert "parent_1" in retriever.parents


# -----------------------------
# Retrieval Tests
# -----------------------------

def test_retrieve_returns_parent():
    retriever, child_retriever = make_retriever()

    retriever.add_documents(make_documents())

    child_retriever.results = [
        {
            "chunk_id": "parent_1_child_0",
            "parent_id": "parent_1",
            "content": "Retrieval augmented generation",
            "score": 0.9
        }
    ]

    results = retriever.retrieve("What is RAG?")

    assert len(results) == 1
    assert results[0]["chunk_id"] == "parent_1"


def test_child_retriever_called():
    retriever, child_retriever = make_retriever()

    retriever.add_documents(make_documents())
    retriever.retrieve("RAG")

    assert child_retriever.calls == [("RAG", 5)]


def test_top_k_passed_to_child_retriever():
    retriever, child_retriever = make_retriever()

    retriever.add_documents(make_documents())
    retriever.retrieve("RAG", top_k=2)

    assert child_retriever.calls[0][1] == 2


def test_duplicate_parents_removed():
    retriever, child_retriever = make_retriever()

    retriever.add_documents(make_documents())

    child_retriever.results = [
        {
            "chunk_id": "child_1",
            "parent_id": "parent_1"
        },
        {
            "chunk_id": "child_2",
            "parent_id": "parent_1"
        }
    ]

    results = retriever.retrieve("RAG")

    assert len(results) == 1


def test_multiple_parents_returned():
    retriever, child_retriever = make_retriever()

    retriever.add_documents(make_documents())

    child_retriever.results = [
        {"parent_id": "parent_1"},
        {"parent_id": "parent_2"}
    ]

    results = retriever.retrieve("RAG")

    assert len(results) == 2


def test_missing_parent_skipped():
    retriever, child_retriever = make_retriever()

    retriever.add_documents(make_documents())

    child_retriever.results = [
        {"parent_id": "missing_parent"},
        {"parent_id": "parent_1"}
    ]

    results = retriever.retrieve("RAG")

    assert len(results) == 1
    assert results[0]["parent_id"] == "parent_1"


def test_child_score_preserved():
    retriever, child_retriever = make_retriever()

    retriever.add_documents(make_documents())

    child_retriever.results = [
        {
            "chunk_id": "child_1",
            "parent_id": "parent_1",
            "score": 0.95
        }
    ]

    results = retriever.retrieve("RAG")

    assert results[0]["child_score"] == 0.95


def test_matched_child_id_preserved():
    retriever, child_retriever = make_retriever()

    retriever.add_documents(make_documents())

    child_retriever.results = [
        {
            "chunk_id": "child_1",
            "parent_id": "parent_1"
        }
    ]

    results = retriever.retrieve("RAG")

    assert results[0]["matched_child_id"] == "child_1"


def test_empty_retrieval_results():
    retriever, _ = make_retriever()

    retriever.add_documents(make_documents())

    assert retriever.retrieve("RAG") == []


def test_empty_parent_index():
    retriever, _ = make_retriever()

    assert retriever.retrieve("RAG") == []


def test_invalid_child_retrieval_response():
    retriever, child_retriever = make_retriever()

    retriever.add_documents(make_documents())

    child_retriever.retrieve = lambda query, top_k=5: None

    with pytest.raises(ValueError):
        retriever.retrieve("RAG")


def test_invalid_child_result_type():
    retriever, child_retriever = make_retriever()

    retriever.add_documents(make_documents())

    child_retriever.results = ["invalid"]

    with pytest.raises(ValueError):
        retriever.retrieve("RAG")


def test_empty_query():
    retriever, _ = make_retriever()

    with pytest.raises(ValueError):
        retriever.retrieve("")


def test_non_string_query():
    retriever, _ = make_retriever()

    with pytest.raises(ValueError):
        retriever.retrieve(123)


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True, "5"])
def test_invalid_top_k(top_k):
    retriever, _ = make_retriever()

    with pytest.raises(ValueError):
        retriever.retrieve("RAG", top_k=top_k)


def test_retrieval_limit():
    retriever, child_retriever = make_retriever()

    retriever.add_documents(make_documents())

    child_retriever.results = [
        {"parent_id": "parent_1"},
        {"parent_id": "parent_2"}
    ]

    results = retriever.retrieve("RAG", top_k=1)

    assert len(results) == 1


# -----------------------------
# Clear Tests
# -----------------------------

def test_clear():
    retriever, _ = make_retriever()

    retriever.add_documents(make_documents())
    retriever.clear()

    assert retriever.get_parent_count() == 0
    assert retriever.get_child_count() == 0


def test_clear_removes_parent_data():
    retriever, _ = make_retriever()

    retriever.add_documents(make_documents())
    retriever.clear()

    assert retriever.parents == {}


def test_clear_removes_child_data():
    retriever, _ = make_retriever()

    retriever.add_documents(make_documents())
    retriever.clear()

    assert retriever.children == []


def test_add_documents_after_clear():
    retriever, _ = make_retriever()

    retriever.add_documents(make_documents())
    retriever.clear()
    retriever.add_documents(make_documents())

    assert retriever.get_parent_count() == 2


def test_metadata_preserved():
    retriever, _ = make_retriever()

    retriever.add_documents(make_documents())

    child = retriever.children[0]

    assert child["metadata"]["source"] in [
        "rag.txt",
        "vector.txt"
    ]


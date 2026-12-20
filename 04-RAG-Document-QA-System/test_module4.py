
import pytest

from src.vector_store import VectorStore


@pytest.fixture
def store(tmp_path):
    return VectorStore(
        persist_directory=str(tmp_path / "chroma_test_db"),
        collection_name="test_documents"
    )


def sample_documents():
    return [
        {
            "content": "Artificial Intelligence is transforming technology.",
            "metadata": {
                "chunk_id": "chunk_1",
                "source": "ai.txt",
                "page_number": None
            },
            "embedding": [0.1, 0.2, 0.3]
        },
        {
            "content": "Machine Learning is a branch of AI.",
            "metadata": {
                "chunk_id": "chunk_2",
                "source": "ml.txt",
                "page_number": 2
            },
            "embedding": [0.4, 0.5, 0.6]
        }
    ]


def test_add_documents(store):
    result = store.add_documents(sample_documents())

    assert result == 2
    assert store.count_documents() == 2


def test_get_all_documents(store):
    store.add_documents(sample_documents())

    result = store.get_documents()

    assert len(result) == 2
    assert result[0]["content"] == (
        "Artificial Intelligence is transforming technology."
    )


def test_get_document_by_id(store):
    store.add_documents(sample_documents())

    result = store.get_documents(["chunk_1"])

    assert len(result) == 1
    assert result[0]["id"] == "chunk_1"
    assert result[0]["metadata"]["source"] == "ai.txt"


def test_metadata_none_is_removed(store):
    store.add_documents(sample_documents())

    result = store.get_documents(["chunk_1"])

    assert "page_number" not in result[0]["metadata"]


def test_delete_documents(store):
    store.add_documents(sample_documents())

    deleted = store.delete_documents(["chunk_1"])

    assert deleted == 1
    assert store.count_documents() == 1


def test_empty_documents(store):
    assert store.add_documents([]) == 0
    assert store.count_documents() == 0


def test_invalid_document_content(store):
    documents = [{
        "content": "",
        "metadata": {"chunk_id": "bad_chunk"},
        "embedding": [0.1, 0.2, 0.3]
    }]

    with pytest.raises(ValueError):
        store.add_documents(documents)


def test_invalid_embedding(store):
    documents = [{
        "content": "Test document",
        "metadata": {"chunk_id": "bad_embedding"},
        "embedding": []
    }]

    with pytest.raises(ValueError):
        store.add_documents(documents)


def test_invalid_input_type(store):
    with pytest.raises(TypeError):
        store.add_documents("invalid input")

    with pytest.raises(TypeError):
        store.delete_documents("chunk_1")


def test_upsert_updates_existing_document(store):
    first = [{
        "content": "Original content",
        "metadata": {"chunk_id": "chunk_1"},
        "embedding": [0.1, 0.2, 0.3]
    }]

    updated = [{
        "content": "Updated content",
        "metadata": {"chunk_id": "chunk_1"},
        "embedding": [0.3, 0.2, 0.1]
    }]

    store.add_documents(first)
    store.add_documents(updated)

    result = store.get_documents(["chunk_1"])

    assert store.count_documents() == 1
    assert result[0]["content"] == "Updated content"


def test_persistent_storage(tmp_path):
    db_path = str(tmp_path / "persistent_db")

    first_store = VectorStore(
        persist_directory=db_path,
        collection_name="persistent_test"
    )

    first_store.add_documents(sample_documents())

    second_store = VectorStore(
        persist_directory=db_path,
        collection_name="persistent_test"
    )

    assert second_store.count_documents() == 2

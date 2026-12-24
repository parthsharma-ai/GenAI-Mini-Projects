
import pytest

from src.vector_database import VectorDatabase


@pytest.fixture
def database(tmp_path):
    return VectorDatabase(
        persist_directory=str(tmp_path / "chroma_test"),
        collection_name="test_collection",
    )


def make_document(
    chunk_id="chunk_1",
    content="Artificial intelligence is useful.",
    source="sample.txt",
    embedding=None,
):
    return {
        "content": content,
        "metadata": {
            "chunk_id": chunk_id,
            "source": source,
        },
        "embedding": (
            [1.0, 0.0, 0.0]
            if embedding is None
            else embedding
        ),
    }


def test_initialization(database):
    assert database.count_documents() == 0


def test_add_document(database):
    assert database.add_documents([make_document()]) == 1
    assert database.count_documents() == 1


def test_add_multiple_documents(database):
    documents = [
        make_document("chunk_1", "First document."),
        make_document("chunk_2", "Second document."),
    ]
    assert database.add_documents(documents) == 2
    assert database.count_documents() == 2


def test_add_empty_list(database):
    assert database.add_documents([]) == 0


def test_invalid_documents_type(database):
    with pytest.raises(TypeError):
        database.add_documents("invalid")


def test_missing_content(database):
    with pytest.raises(ValueError):
        database.add_documents([{
            "metadata": {"chunk_id": "one"},
            "embedding": [1.0, 0.0, 0.0],
        }])


def test_missing_embedding(database):
    with pytest.raises(ValueError):
        database.add_documents([{
            "content": "Sample",
            "metadata": {"chunk_id": "one"},
        }])


def test_empty_content(database):
    with pytest.raises(ValueError):
        database.add_documents([make_document(content=" ")])


def test_missing_chunk_id(database):
    with pytest.raises(ValueError):
        database.add_documents([{
            "content": "Sample",
            "metadata": {"source": "sample.txt"},
            "embedding": [1.0, 0.0],
        }])


def test_invalid_embedding_type(database):
    with pytest.raises(TypeError):
        database.add_documents([
            make_document(embedding="invalid")
        ])


def test_empty_embedding(database):
    with pytest.raises(ValueError):
        database.add_documents([
            make_document(embedding=[])
        ])


def test_duplicate_ids_in_batch(database):
    documents = [
        make_document("same_id"),
        make_document("same_id"),
    ]
    with pytest.raises(ValueError):
        database.add_documents(documents)


def test_duplicate_existing_id(database):
    database.add_documents([make_document("same_id")])
    with pytest.raises(ValueError):
        database.add_documents([
            make_document("same_id", "Another document")
        ])


def test_search_by_embedding(database):
    database.add_documents([
        make_document(
            "one", "Artificial intelligence",
            embedding=[1.0, 0.0, 0.0],
        ),
        make_document(
            "two", "Cooking recipes",
            embedding=[0.0, 1.0, 0.0],
        ),
    ])

    result = database.search_by_embedding(
        [1.0, 0.0, 0.0], top_k=1
    )
    assert len(result) == 1
    assert result[0]["id"] == "one"


def test_search_empty_database(database):
    assert database.search_by_embedding(
        [1.0, 0.0, 0.0]
    ) == []


def test_search_invalid_top_k(database):
    with pytest.raises(ValueError):
        database.search_by_embedding(
            [1.0, 0.0, 0.0], top_k=0
        )


def test_metadata_filter(database):
    database.add_documents([
        make_document("one", source="report.pdf"),
        make_document("two", source="notes.txt"),
    ])

    result = database.search_by_embedding(
        [1.0, 0.0, 0.0],
        metadata_filter={"source": "report.pdf"},
    )
    assert len(result) == 1
    assert result[0]["metadata"]["source"] == "report.pdf"


def test_get_documents_by_id(database):
    database.add_documents([
        make_document("one"),
        make_document("two"),
    ])
    result = database.get_documents(ids=["one"])
    assert len(result) == 1
    assert result[0]["id"] == "one"


def test_get_all_documents(database):
    database.add_documents([
        make_document("one"),
        make_document("two"),
    ])
    assert len(database.get_documents()) == 2


def test_delete_documents(database):
    database.add_documents([
        make_document("one"),
        make_document("two"),
    ])
    deleted = database.delete_documents(["one"])
    assert deleted == 1
    assert database.count_documents() == 1


def test_delete_nonexistent_document(database):
    assert database.delete_documents(["missing"]) == 0


def test_count_documents(database):
    database.add_documents([
        make_document("one"),
        make_document("two"),
    ])
    assert database.count_documents() == 2


def test_clear_database(database):
    database.add_documents([
        make_document("one"),
        make_document("two"),
    ])
    deleted = database.clear_database()
    assert deleted == 2
    assert database.count_documents() == 0


def test_metadata_list_conversion(database):
    document = make_document()
    document["metadata"]["tags"] = ["AI", "RAG"]
    database.add_documents([document])
    result = database.get_documents()
    assert result[0]["metadata"]["tags"] == "AI, RAG"


def test_invalid_metadata(database):
    with pytest.raises(TypeError):
        database.add_documents([{
            "content": "Sample",
            "metadata": "invalid",
            "embedding": [1.0, 0.0],
        }])


def test_persistence(tmp_path):
    directory = str(tmp_path / "persistent_db")

    first = VectorDatabase(
        persist_directory=directory,
        collection_name="persistent_test",
    )
    first.add_documents([make_document("persistent_1")])

    second = VectorDatabase(
        persist_directory=directory,
        collection_name="persistent_test",
    )
    assert second.count_documents() == 1


def test_invalid_collection_name():
    with pytest.raises(ValueError):
        VectorDatabase(collection_name="invalid collection name")


def test_invalid_metadata_filter(database):
    with pytest.raises(TypeError):
        database.search_by_embedding(
            [1.0, 0.0, 0.0],
            metadata_filter="invalid",
        )


def test_invalid_get_ids(database):
    with pytest.raises(TypeError):
        database.get_documents(ids="one")


def test_invalid_delete_ids(database):
    with pytest.raises(TypeError):
        database.delete_documents("one")

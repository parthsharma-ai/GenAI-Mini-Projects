
import pytest

from src.vector_database import VectorDatabase


@pytest.fixture
def database(tmp_path):

    return VectorDatabase(
        persist_directory=tmp_path / "test_db",
        collection_name="test_collection"
    )


def sample_document(
    chunk_id="chunk_001",
    content="Artificial Intelligence",
    embedding=None
):

    if embedding is None:
        embedding = [0.1, 0.2, 0.3]

    return {
        "content": content,
        "embedding": embedding,
        "metadata": {
            "chunk_id": chunk_id,
            "source": "sample.pdf",
            "page_number": 1
        }
    }


def test_add_documents(database):

    documents = [
        sample_document("chunk_001"),
        sample_document(
            "chunk_002",
            "Machine Learning",
            [0.2, 0.3, 0.4]
        )
    ]

    result = database.add_documents(documents)

    assert result == 2
    assert database.count_documents() == 2


def test_add_empty_documents(database):

    assert database.add_documents([]) == 0
    assert database.count_documents() == 0


def test_invalid_document_input(database):

    with pytest.raises(TypeError):
        database.add_documents("invalid")


def test_empty_document_content(database):

    document = sample_document(content="   ")

    with pytest.raises(ValueError):
        database.add_documents([document])


def test_invalid_embedding(database):

    document = sample_document(embedding=[])

    with pytest.raises(ValueError):
        database.add_documents([document])


def test_non_numeric_embedding(database):

    document = sample_document(
        embedding=[0.1, "invalid", 0.3]
    )

    with pytest.raises(ValueError):
        database.add_documents([document])


def test_missing_chunk_id(database):

    document = sample_document()
    document["metadata"] = {"source": "sample.pdf"}

    with pytest.raises(ValueError):
        database.add_documents([document])


def test_duplicate_ids_in_input(database):

    documents = [
        sample_document("chunk_001"),
        sample_document("chunk_001")
    ]

    with pytest.raises(ValueError):
        database.add_documents(documents)


def test_get_documents(database):

    database.add_documents([
        sample_document()
    ])

    result = database.get_documents(["chunk_001"])

    assert len(result) == 1
    assert result[0]["id"] == "chunk_001"
    assert result[0]["content"] == "Artificial Intelligence"


def test_search_by_embedding(database):

    database.add_documents([
        sample_document(
            "chunk_001",
            "Artificial Intelligence",
            [0.1, 0.2, 0.3]
        ),
        sample_document(
            "chunk_002",
            "Machine Learning",
            [0.2, 0.3, 0.4]
        )
    ])

    result = database.search_by_embedding(
        [0.1, 0.2, 0.3],
        top_k=2
    )

    assert len(result) == 2
    assert "similarity_score" in result[0]
    assert "distance" in result[0]


def test_delete_documents(database):

    database.add_documents([
        sample_document()
    ])

    deleted = database.delete_documents(["chunk_001"])

    assert deleted == 1
    assert database.count_documents() == 0


def test_delete_non_existing_document(database):

    deleted = database.delete_documents(["unknown"])

    assert deleted == 0


def test_clear_database(database):

    database.add_documents([
        sample_document("chunk_001"),
        sample_document("chunk_002")
    ])

    cleared = database.clear_database()

    assert cleared == 2
    assert database.count_documents() == 0


def test_empty_search(database):

    result = database.search_by_embedding(
        [0.1, 0.2, 0.3]
    )

    assert result == []


def test_invalid_top_k(database):

    with pytest.raises(ValueError):
        database.search_by_embedding(
            [0.1, 0.2, 0.3],
            top_k=0
        )


def test_metadata_preservation(database):

    database.add_documents([
        sample_document()
    ])

    result = database.get_documents(["chunk_001"])

    assert result[0]["metadata"]["source"] == "sample.pdf"
    assert result[0]["metadata"]["page_number"] == 1


def test_invalid_ids(database):

    with pytest.raises(TypeError):
        database.get_documents("chunk_001")


def test_non_finite_embedding(database):

    document = sample_document(
        embedding=[0.1, float("nan"), 0.3]
    )

    with pytest.raises(ValueError):
        database.add_documents([document])

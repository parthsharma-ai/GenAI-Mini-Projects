
import pytest

from src.intelligent_chunker import IntelligentChunker


@pytest.fixture
def chunker():
    return IntelligentChunker(
        chunk_size=100,
        chunk_overlap=20
    )


def test_basic_text_chunking(chunker):

    text = (
        "This is the first sentence. "
        "This is the second sentence. "
        "This is the third sentence."
    )

    result = chunker.chunk_text(text)

    assert len(result) >= 1
    assert all(isinstance(chunk, str) for chunk in result)


def test_chunk_size_limit(chunker):

    text = " ".join(
        ["This is a sentence with multiple words."] * 15
    )

    result = chunker.chunk_text(text)

    assert all(
        len(chunk) <= chunker.chunk_size
        for chunk in result
    )


def test_empty_text(chunker):

    assert chunker.chunk_text("") == []
    assert chunker.chunk_text("   ") == []


def test_invalid_text(chunker):

    with pytest.raises(TypeError):
        chunker.chunk_text(123)


def test_invalid_chunk_size():

    with pytest.raises(ValueError):
        IntelligentChunker(chunk_size=0)


def test_invalid_overlap():

    with pytest.raises(ValueError):
        IntelligentChunker(
            chunk_size=100,
            chunk_overlap=100
        )


def test_long_sentence_splitting(chunker):

    text = " ".join(["word"] * 100)

    result = chunker.chunk_text(text)

    assert len(result) > 1


def test_table_chunking(chunker):

    table = {
        "headers": ["Name", "Age"],
        "rows": [
            ["Parth", "21"],
            ["Rahul", "22"],
            ["Aman", "23"]
        ]
    }

    result = chunker.chunk_table(table)

    assert len(result) >= 1
    assert result[0]["headers"] == ["Name", "Age"]
    assert result[0]["rows"][0] == ["Parth", "21"]


def test_table_headers_preserved(chunker):

    table = {
        "headers": ["Product", "Price"],
        "rows": [
            ["Laptop", "50000"],
            ["Phone", "20000"],
            ["Tablet", "15000"]
        ]
    }

    result = chunker.chunk_table(table)

    for chunk in result:
        assert chunk["headers"] == ["Product", "Price"]


def test_table_chunking_empty_rows(chunker):

    table = {
        "headers": ["Name", "Age"],
        "rows": []
    }

    assert chunker.chunk_table(table) == []


def test_document_chunking(chunker):

    documents = [{
        "content": (
            "Introduction. This is the first section. "
            "This is another sentence."
        ),
        "metadata": {
            "source": "sample.txt",
            "section_title": "Introduction",
            "structure_type": "section"
        }
    }]

    result = chunker.chunk_documents(documents)

    assert len(result) >= 1
    assert "chunk_id" in result[0]["metadata"]
    assert result[0]["metadata"]["source"] == "sample.txt"


def test_table_document_chunking(chunker):

    documents = [{
        "content": "Name | Age\nParth | 21",
        "metadata": {
            "source": "students.csv",
            "structure_type": "table",
            "table_data": {
                "headers": ["Name", "Age"],
                "rows": [
                    ["Parth", "21"],
                    ["Rahul", "22"]
                ]
            }
        }
    }]

    result = chunker.chunk_documents(documents)

    assert len(result) >= 1
    assert "Columns: Name | Age" in result[0]["content"]
    assert result[0]["metadata"]["structure_type"] == "table"


def test_metadata_preservation(chunker):

    documents = [{
        "content": "This is document content.",
        "metadata": {
            "source": "sample.pdf",
            "page_number": 3,
            "section_title": "Introduction"
        }
    }]

    result = chunker.chunk_documents(documents)

    assert result[0]["metadata"]["source"] == "sample.pdf"
    assert result[0]["metadata"]["page_number"] == 3
    assert result[0]["metadata"]["section_title"] == "Introduction"


def test_unique_chunk_ids(chunker):

    documents = [{
        "content": (
            "First sentence. Second sentence. "
            "Third sentence. Fourth sentence."
        ),
        "metadata": {"source": "sample.txt"}
    }]

    result = chunker.chunk_documents(documents)

    ids = [
        document["metadata"]["chunk_id"]
        for document in result
    ]

    assert len(ids) == len(set(ids))

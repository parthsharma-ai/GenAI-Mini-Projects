
import pytest

from src.text_chunker import TextChunker


def test_clean_text():
    chunker = TextChunker()

    text = "  Hello    world.   \n\n\nPython is useful.  "
    result = chunker.clean_text(text)

    assert result == "Hello world.\n\nPython is useful."


def test_empty_text():
    chunker = TextChunker()

    assert chunker.chunk_text("") == []
    assert chunker.chunk_text("   ") == []


def test_text_is_split_into_chunks():
    chunker = TextChunker(chunk_size=50, chunk_overlap=10)

    text = "Artificial intelligence is transforming technology. " * 10
    chunks = chunker.chunk_text(text)

    assert len(chunks) > 1
    assert all(len(chunk) > 0 for chunk in chunks)


def test_chunk_overlap():
    chunker = TextChunker(chunk_size=50, chunk_overlap=10)

    text = "one two three four five six seven eight nine ten " * 5
    chunks = chunker.chunk_text(text)

    assert len(chunks) > 1
    assert any(
        word in chunks[0] and word in chunks[1]
        for word in chunks[0].split()
    )


def test_document_metadata_is_preserved():
    chunker = TextChunker(chunk_size=30, chunk_overlap=5)

    documents = [{
        "content": "This is a sample document containing enough text to create multiple chunks.",
        "metadata": {
            "source": "sample.txt",
            "file_type": "txt"
        }
    }]

    result = chunker.chunk_documents(documents)

    assert len(result) > 1
    assert result[0]["metadata"]["source"] == "sample.txt"
    assert result[0]["metadata"]["file_type"] == "txt"
    assert result[0]["metadata"]["chunk_index"] == 0
    assert "chunk_id" in result[0]["metadata"]


def test_invalid_chunk_settings():
    with pytest.raises(ValueError):
        TextChunker(chunk_size=0)

    with pytest.raises(ValueError):
        TextChunker(chunk_size=100, chunk_overlap=100)

    with pytest.raises(ValueError):
        TextChunker(chunk_size=100, chunk_overlap=-1)


def test_non_string_input():
    chunker = TextChunker()

    with pytest.raises(TypeError):
        chunker.clean_text(123)

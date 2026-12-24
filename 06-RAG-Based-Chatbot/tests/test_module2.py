
import pytest

from src.text_chunker import TextChunker


@pytest.fixture
def chunker():
    return TextChunker(
        chunk_size=100,
        chunk_overlap=20,
        min_chunk_size=10,
    )


def make_document(content, metadata=None):
    return {
        "content": content,
        "metadata": metadata or {"source": "sample.txt"},
    }


def test_initialization():
    chunker = TextChunker(200, 40, 20)

    assert chunker.chunk_size == 200
    assert chunker.chunk_overlap == 40
    assert chunker.min_chunk_size == 20


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        TextChunker(chunk_size=0)


def test_invalid_overlap():
    with pytest.raises(ValueError):
        TextChunker(chunk_size=100, chunk_overlap=100)


def test_negative_overlap():
    with pytest.raises(ValueError):
        TextChunker(chunk_size=100, chunk_overlap=-1)


def test_empty_document(chunker):
    result = chunker.chunk_document(
        make_document("")
    )

    assert result == []


def test_whitespace_document(chunker):
    result = chunker.chunk_document(
        make_document("   \n  ")
    )

    assert result == []


def test_single_small_document(chunker):
    result = chunker.chunk_document(
        make_document("This is a small document.")
    )

    assert len(result) == 1
    assert "small document" in result[0]["content"]


def test_metadata_preservation(chunker):
    document = make_document(
        "Testing metadata preservation.",
        {"source": "report.pdf", "page_number": 3},
    )

    result = chunker.chunk_document(document)

    assert result[0]["metadata"]["source"] == "report.pdf"
    assert result[0]["metadata"]["page_number"] == 3


def test_chunk_id_generation(chunker):
    document = make_document(
        "Testing unique chunk identifiers."
    )

    result = chunker.chunk_document(document)

    assert "chunk_id" in result[0]["metadata"]
    assert len(result[0]["metadata"]["chunk_id"]) == 32


def test_chunk_size_limit(chunker):
    text = " ".join(
        ["Artificial intelligence is useful."] * 20
    )

    result = chunker.chunk_document(
        make_document(text)
    )

    assert len(result) > 1

    for chunk in result:
        assert len(chunk["content"]) <= 100


def test_chunk_index(chunker):
    text = " ".join(
        ["Machine learning is powerful."] * 15
    )

    result = chunker.chunk_document(
        make_document(text)
    )

    indexes = [
        item["metadata"]["chunk_index"]
        for item in result
    ]

    assert indexes == list(range(len(result)))


def test_multiple_documents(chunker):
    documents = [
        make_document("First document."),
        make_document("Second document."),
    ]

    result = chunker.chunk_documents(documents)

    assert len(result) == 2


def test_invalid_document_type(chunker):
    with pytest.raises(TypeError):
        chunker.chunk_document("invalid")


def test_missing_content(chunker):
    with pytest.raises(ValueError):
        chunker.chunk_document(
            {"metadata": {}}
        )


def test_invalid_content_type(chunker):
    with pytest.raises(TypeError):
        chunker.chunk_document(
            {"content": 123, "metadata": {}}
        )


def test_zero_overlap():
    chunker = TextChunker(
        chunk_size=100,
        chunk_overlap=0,
    )

    text = " ".join(
        ["Deep learning uses neural networks."] * 15
    )

    result = chunker.chunk_document(
        make_document(text)
    )

    assert len(result) > 1


def test_chunk_overlap():
    chunker = TextChunker(
        chunk_size=100,
        chunk_overlap=20,
    )

    text = " ".join(
        ["Artificial intelligence changes technology."] * 15
    )

    result = chunker.chunk_document(
        make_document(text)
    )

    assert len(result) > 1

    for index in range(1, len(result)):
        assert result[index]["content"]


def test_long_word_handling():
    chunker = TextChunker(
        chunk_size=20,
        chunk_overlap=0,
        min_chunk_size=5,
    )

    long_word = "A" * 45

    result = chunker.chunk_document(
        make_document(long_word)
    )

    assert "".join(
        item["content"] for item in result
    ) == long_word

    assert all(
        len(item["content"]) <= 20
        for item in result
    )


def test_chunk_documents_invalid_input(chunker):
    with pytest.raises(TypeError):
        chunker.chunk_documents("not a list")


def test_deterministic_chunk_ids(chunker):
    document = make_document(
        "This is a deterministic ID test."
    )

    first = chunker.chunk_document(document)
    second = chunker.chunk_document(document)

    assert (
        first[0]["metadata"]["chunk_id"]
        == second[0]["metadata"]["chunk_id"]
    )


def test_missing_metadata(chunker):
    result = chunker.chunk_document(
        {"content": "Document without metadata."}
    )

    assert result[0]["metadata"]["source"] == "unknown"


def test_invalid_metadata_type(chunker):
    with pytest.raises(TypeError):
        chunker.chunk_document({
            "content": "Some content.",
            "metadata": "invalid",
        })


def test_paragraph_normalization(chunker):
    document = make_document(
        "First paragraph.\r\n\r\n\r\nSecond paragraph."
    )

    result = chunker.chunk_document(document)

    combined = " ".join(
        item["content"] for item in result
    )

    assert "First paragraph." in combined
    assert "Second paragraph." in combined

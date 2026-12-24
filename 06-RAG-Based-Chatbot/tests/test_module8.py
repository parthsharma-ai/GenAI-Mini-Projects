
import pytest

from src.context_builder import ContextBuilder


@pytest.fixture
def builder():
    return ContextBuilder(max_context_chars=6000)


@pytest.fixture
def documents():
    return [
        {
            "id": "chunk_1",
            "content": "RAG combines retrieval with generation.",
            "metadata": {
                "chunk_id": "chunk_1",
                "source": "guide.pdf",
                "page": 2,
            },
        },
        {
            "id": "chunk_2",
            "content": "Embeddings represent text as vectors.",
            "metadata": {
                "chunk_id": "chunk_2",
                "source": "notes.docx",
                "page": 4,
            },
        },
    ]


def test_initialization(builder):
    assert builder.max_context_chars == 6000


def test_invalid_max_context_chars():
    with pytest.raises(ValueError):
        ContextBuilder(max_context_chars=0)


def test_build_context(builder, documents):
    result = builder.build_context(documents)

    assert "RAG combines retrieval with generation." in result["context"]


def test_context_contains_all_chunks(builder, documents):
    result = builder.build_context(documents)

    assert "RAG combines retrieval" in result["context"]
    assert "Embeddings represent text" in result["context"]


def test_chunks_used_count(builder, documents):
    result = builder.build_context(documents)

    assert result["chunks_used"] == 2


def test_citations_count(builder, documents):
    result = builder.build_context(documents)

    assert len(result["citations"]) == 2


def test_citation_contains_source(builder, documents):
    result = builder.build_context(documents)

    assert result["citations"][0]["source"] == "guide.pdf"


def test_citation_contains_page(builder, documents):
    result = builder.build_context(documents)

    assert result["citations"][0]["page"] == 2


def test_citation_contains_chunk_id(builder, documents):
    result = builder.build_context(documents)

    assert result["citations"][0]["chunk_id"] == "chunk_1"


def test_empty_results(builder):
    result = builder.build_context([])

    assert result["context"] == ""
    assert result["citations"] == []
    assert result["chunks_used"] == 0


def test_empty_content_is_skipped(builder):
    result = builder.build_context([
        {"id": "one", "content": "   ", "metadata": {}}
    ])

    assert result["chunks_used"] == 0


def test_duplicate_chunk_ids_are_removed(builder):
    documents = [
        {
            "id": "same",
            "content": "First version.",
            "metadata": {"source": "one.pdf"},
        },
        {
            "id": "same",
            "content": "Duplicate version.",
            "metadata": {"source": "two.pdf"},
        },
    ]

    result = builder.build_context(documents)

    assert result["chunks_used"] == 1
    assert "First version." in result["context"]
    assert "Duplicate version." not in result["context"]


def test_duplicate_content_without_ids_is_removed(builder):
    documents = [
        {"content": "Same content.", "metadata": {}},
        {"content": "Same content.", "metadata": {}},
    ]

    result = builder.build_context(documents)

    assert result["chunks_used"] == 1


def test_context_respects_character_limit():
    builder = ContextBuilder(max_context_chars=100)

    documents = [
        {
            "id": "one",
            "content": "A" * 30,
            "metadata": {"source": "one.txt"},
        },
        {
            "id": "two",
            "content": "B" * 100,
            "metadata": {"source": "two.txt"},
        },
    ]

    result = builder.build_context(documents)

    assert result["context_length"] <= 100
    assert result["chunks_used"] == 1


def test_custom_character_limit(builder, documents):
    result = builder.build_context(documents, max_chars=50)

    assert result["context_length"] <= 50


def test_invalid_character_limit(builder, documents):
    with pytest.raises(ValueError):
        builder.build_context(documents, max_chars=0)


def test_invalid_character_limit_type(builder, documents):
    with pytest.raises(ValueError):
        builder.build_context(documents, max_chars=True)


def test_invalid_results_type(builder):
    with pytest.raises(TypeError):
        builder.build_context("invalid")


def test_invalid_result_item(builder):
    with pytest.raises(TypeError):
        builder.build_context(["invalid"])


def test_missing_content(builder):
    with pytest.raises(ValueError):
        builder.build_context([{"metadata": {}}])


def test_invalid_content_type(builder):
    with pytest.raises(TypeError):
        builder.build_context([
            {"content": 123, "metadata": {}}
        ])


def test_invalid_metadata_type(builder):
    with pytest.raises(TypeError):
        builder.build_context([
            {"content": "Sample", "metadata": "invalid"}
        ])


def test_unknown_source_fallback(builder):
    result = builder.build_context([
        {"id": "one", "content": "Sample content.", "metadata": {}}
    ])

    assert result["citations"][0]["source"] == "Unknown source"


def test_sheet_metadata_in_citation(builder):
    result = builder.build_context([
        {
            "id": "one",
            "content": "Spreadsheet content.",
            "metadata": {
                "source": "data.xlsx",
                "sheet": "Sales",
            },
        }
    ])

    assert result["citations"][0]["sheet"] == "Sales"


def test_table_metadata_in_citation(builder):
    result = builder.build_context([
        {
            "id": "one",
            "content": "Table content.",
            "metadata": {
                "source": "data.csv",
                "table": "Customers",
            },
        }
    ])

    assert result["citations"][0]["table"] == "Customers"


def test_context_length_matches_actual_length(builder, documents):
    result = builder.build_context(documents)

    assert result["context_length"] == len(result["context"])


def test_build_prompt(builder, documents):
    result = builder.build_prompt(
        "What is RAG?",
        documents,
    )

    assert "What is RAG?" in result["prompt"]
    assert "RAG combines retrieval" in result["prompt"]


def test_prompt_contains_grounding_instruction(builder, documents):
    result = builder.build_prompt("What is RAG?", documents)

    assert "Do not invent facts." in result["prompt"]


def test_prompt_returns_citations(builder, documents):
    result = builder.build_prompt("What is RAG?", documents)

    assert len(result["citations"]) == 2


def test_invalid_prompt_query_type(builder, documents):
    with pytest.raises(TypeError):
        builder.build_prompt(123, documents)


def test_empty_prompt_query(builder, documents):
    with pytest.raises(ValueError):
        builder.build_prompt("  ", documents)

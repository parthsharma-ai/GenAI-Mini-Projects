
import pytest

from src.response_validator import ResponseValidator


@pytest.fixture
def validator():
    return ResponseValidator()


@pytest.fixture
def documents():
    return [
        {
            "id": "chunk_1",
            "content": "RAG combines retrieval and generation.",
            "metadata": {
                "source": "guide.pdf",
                "chunk_id": "chunk_1",
            },
        },
        {
            "id": "chunk_2",
            "content": "Embeddings represent text as vectors.",
            "metadata": {
                "source": "notes.docx",
                "chunk_id": "chunk_2",
            },
        },
    ]


@pytest.fixture
def citations():
    return [
        {"source": "guide.pdf", "chunk_id": "chunk_1"},
        {"source": "notes.docx", "chunk_id": "chunk_2"},
    ]


def test_initialization(validator):
    assert validator.require_citations is True


def test_disable_required_citations():
    validator = ResponseValidator(require_citations=False)
    assert validator.require_citations is False


def test_invalid_require_citations():
    with pytest.raises(TypeError):
        ResponseValidator(require_citations="yes")


def test_valid_response(validator, documents, citations):
    result = validator.validate(
        "RAG combines retrieval and generation.",
        citations,
        documents,
    )
    assert result["is_valid"] is True
    assert result["issues"] == []


def test_valid_answer_is_trimmed(validator, documents, citations):
    result = validator.validate(
        "  RAG is useful.  ",
        citations,
        documents,
    )
    assert result["answer"] == "RAG is useful."


def test_empty_answer(validator, documents, citations):
    with pytest.raises(ValueError):
        validator.validate("  ", citations, documents)


def test_invalid_answer_type(validator, documents, citations):
    with pytest.raises(TypeError):
        validator.validate(123, citations, documents)


def test_invalid_citations_type(validator, documents):
    with pytest.raises(TypeError):
        validator.validate("An answer.", "invalid", documents)


def test_invalid_citation_item(validator, documents):
    with pytest.raises(TypeError):
        validator.validate("An answer.", ["invalid"], documents)


def test_missing_citation_source(validator, documents):
    with pytest.raises(ValueError):
        validator.validate(
            "An answer.",
            [{"chunk_id": "chunk_1"}],
            documents,
        )


def test_invalid_citation_source_type(validator, documents):
    with pytest.raises(TypeError):
        validator.validate(
            "An answer.",
            [{"source": 123}],
            documents,
        )


def test_empty_citation_source(validator, documents):
    with pytest.raises(ValueError):
        validator.validate(
            "An answer.",
            [{"source": " "}],
            documents,
        )


def test_invalid_documents_type(validator, citations):
    with pytest.raises(TypeError):
        validator.validate("An answer.", citations, "invalid")


def test_invalid_document_item(validator, citations):
    with pytest.raises(TypeError):
        validator.validate("An answer.", citations, ["invalid"])


def test_invalid_document_metadata(validator, citations):
    with pytest.raises(TypeError):
        validator.validate(
            "An answer.",
            citations,
            [{"metadata": "invalid"}],
        )


def test_missing_retrieved_sources(validator):
    result = validator.validate(
        "An answer.",
        [{"source": "guide.pdf"}],
        [{"content": "Some text.", "metadata": {}}],
    )

    assert result["is_valid"] is False
    assert len(result["invalid_citations"]) == 1


def test_invalid_citation_source(validator, documents):
    result = validator.validate(
        "An answer.",
        [{"source": "unknown.pdf"}],
        documents,
    )

    assert result["is_valid"] is False
    assert len(result["invalid_citations"]) == 1


def test_valid_and_invalid_citations(validator, documents):
    citations = [
        {"source": "guide.pdf"},
        {"source": "unknown.pdf"},
    ]

    result = validator.validate(
        "An answer.",
        citations,
        documents,
    )

    assert len(result["valid_citations"]) == 1
    assert len(result["invalid_citations"]) == 1
    assert result["is_valid"] is False


def test_missing_citations(validator, documents):
    result = validator.validate(
        "An answer.",
        [],
        documents,
    )

    assert result["is_valid"] is False
    assert "The response has no citations." in result["issues"]


def test_optional_citations():
    validator = ResponseValidator(require_citations=False)

    result = validator.validate(
        "An answer.",
        [],
        [{"metadata": {"source": "guide.pdf"}}],
    )

    assert result["is_valid"] is True


def test_empty_retrieved_documents(validator):
    result = validator.validate(
        "An answer.",
        [],
        [],
    )

    assert result["is_valid"] is False
    assert "No supporting documents were retrieved." in result["issues"]


def test_retrieved_sources_are_unique(validator, citations):
    documents = [
        {"metadata": {"source": "guide.pdf"}},
        {"metadata": {"source": "guide.pdf"}},
        {"metadata": {"source": "notes.docx"}},
    ]

    result = validator.validate("An answer.", citations, documents)

    assert result["retrieved_sources"] == [
        "guide.pdf",
        "notes.docx",
    ]


def test_source_whitespace_is_trimmed(validator):
    documents = [
        {"metadata": {"source": " guide.pdf "}}
    ]

    result = validator.validate(
        "An answer.",
        [{"source": "guide.pdf"}],
        documents,
    )

    assert result["is_valid"] is True


def test_missing_metadata_is_handled(validator):
    result = validator.validate(
        "An answer.",
        [],
        [{"content": "Some content."}],
    )

    assert result["is_valid"] is False


def test_result_contains_all_expected_fields(validator, documents, citations):
    result = validator.validate("An answer.", citations, documents)

    expected_fields = {
        "is_valid",
        "answer",
        "issues",
        "valid_citations",
        "invalid_citations",
        "retrieved_sources",
    }

    assert set(result.keys()) == expected_fields


def test_validate_response(validator, documents, citations):
    response = {
        "answer": "RAG combines retrieval and generation.",
        "citations": citations,
        "retrieved_documents": documents,
    }

    result = validator.validate_response(response)

    assert result["is_valid"] is True


def test_validate_response_invalid_type(validator):
    with pytest.raises(TypeError):
        validator.validate_response("invalid")


def test_validate_response_missing_field(validator):
    with pytest.raises(ValueError):
        validator.validate_response({"answer": "An answer."})


def test_validate_response_invalid_answer(validator, documents, citations):
    response = {
        "answer": "",
        "citations": citations,
        "retrieved_documents": documents,
    }

    with pytest.raises(ValueError):
        validator.validate_response(response)

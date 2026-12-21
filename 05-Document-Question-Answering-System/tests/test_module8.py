
import pytest

from src.response_validator import ResponseValidator


@pytest.fixture
def validator():
    return ResponseValidator(min_similarity=0.35)


@pytest.fixture
def documents():

    return [
        {
            "content": "Artificial Intelligence is a field of computer science.",
            "metadata": {
                "source": "ai.pdf",
                "page_number": 2,
                "section_title": "Introduction"
            },
            "similarity_score": 0.85
        },
        {
            "content": "Machine Learning is a subset of AI.",
            "metadata": {
                "source": "ml.pdf",
                "page_number": 4,
                "section_title": "Machine Learning"
            },
            "similarity_score": 0.75
        }
    ]


def test_valid_retrieval(validator, documents):

    result = validator.validate_retrieval(documents)

    assert len(result["relevant_documents"]) == 2
    assert result["sufficient_context"] is True


def test_low_similarity_rejection(validator):

    documents = [{
        "content": "Unrelated content.",
        "metadata": {"source": "other.pdf"},
        "similarity_score": 0.10
    }]

    result = validator.validate_retrieval(documents)

    assert len(result["rejected_documents"]) == 1
    assert result["sufficient_context"] is False


def test_mixed_relevance(validator):

    documents = [
        {
            "content": "Relevant content.",
            "metadata": {"source": "ai.pdf"},
            "similarity_score": 0.90
        },
        {
            "content": "Irrelevant content.",
            "metadata": {"source": "other.pdf"},
            "similarity_score": 0.10
        }
    ]

    result = validator.validate_retrieval(documents)

    assert len(result["relevant_documents"]) == 1
    assert len(result["rejected_documents"]) == 1


def test_empty_retrieval(validator):

    result = validator.validate_retrieval([])

    assert result["relevant_documents"] == []
    assert result["sufficient_context"] is False


def test_invalid_retrieval_input(validator):

    with pytest.raises(TypeError):
        validator.validate_retrieval("invalid")


def test_invalid_similarity_threshold():

    with pytest.raises(ValueError):
        ResponseValidator(min_similarity=1.5)


def test_invalid_similarity_type(validator):

    with pytest.raises(TypeError):
        validator.validate_retrieval([
            {
                "content": "Test",
                "metadata": {},
                "similarity_score": "high"
            }
        ])


def test_invalid_similarity_value(validator):

    result = validator.validate_retrieval([
        {
            "content": "Test",
            "metadata": {},
            "similarity_score": 1.5
        }
    ])

    assert len(result["rejected_documents"]) == 1


def test_generate_citations(validator, documents):

    citations = validator.generate_citations(documents)

    assert len(citations) == 2
    assert citations[0]["citation_id"] == "C1"
    assert citations[0]["source"] == "ai.pdf"
    assert citations[0]["page_number"] == 2


def test_duplicate_citation_removal(validator):

    documents = [
        {
            "content": "First chunk",
            "metadata": {
                "source": "ai.pdf",
                "page_number": 2
            }
        },
        {
            "content": "Second chunk",
            "metadata": {
                "source": "ai.pdf",
                "page_number": 2
            }
        }
    ]

    citations = validator.generate_citations(documents)

    assert len(citations) == 1


def test_table_citation(validator):

    documents = [{
        "content": "Student table",
        "metadata": {
            "source": "students.docx",
            "table_index": 0
        }
    }]

    citations = validator.generate_citations(documents)

    assert citations[0]["table_index"] == 0


def test_validate_response(validator, documents):

    result = validator.validate_response(
        "AI is a field of computer science.",
        documents
    )

    assert result["is_grounded"] is True
    assert len(result["citations"]) == 2


def test_empty_answer(validator, documents):

    result = validator.validate_response("", documents)

    assert result["is_grounded"] is False


def test_invalid_answer(validator, documents):

    with pytest.raises(TypeError):
        validator.validate_response(123, documents)


def test_missing_similarity_score(validator):

    documents = [{
        "content": "Keyword retrieval content.",
        "metadata": {"source": "keyword.pdf"}
    }]

    result = validator.validate_retrieval(documents)

    assert len(result["relevant_documents"]) == 1


def test_invalid_document_metadata(validator):

    with pytest.raises(TypeError):
        validator.validate_retrieval([
            {
                "content": "Test content",
                "metadata": "invalid"
            }
        ])

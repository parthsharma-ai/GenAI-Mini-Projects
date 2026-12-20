
import pytest

from src.response_validator import ResponseValidator


@pytest.fixture
def sample_documents():
    return [
        {
            "id": "chunk_1",
            "content": "Machine learning is a branch of AI.",
            "metadata": {
                "source": "ai.txt",
                "page_number": 2
            },
            "similarity_score": 0.95
        },
        {
            "id": "chunk_2",
            "content": "Machine learning learns patterns from data.",
            "metadata": {
                "source": "ml.pdf",
                "page_number": 3
            },
            "similarity_score": 0.85
        },
        {
            "id": "chunk_3",
            "content": "Unrelated document content.",
            "metadata": {
                "source": "other.txt",
                "page_number": 1
            },
            "similarity_score": 0.20
        }
    ]


@pytest.fixture
def validator():
    return ResponseValidator(
        min_similarity_score=0.35,
        min_relevant_chunks=1
    )


def test_relevant_documents_are_selected(validator, sample_documents):
    result = validator.validate_retrieval(sample_documents)

    assert len(result["relevant_documents"]) == 2
    assert len(result["rejected_documents"]) == 1


def test_insufficient_context_is_detected(validator):
    documents = [
        {
            "content": "Unrelated content",
            "metadata": {"source": "test.txt"},
            "similarity_score": 0.10
        }
    ]

    result = validator.validate_retrieval(documents)

    assert result["sufficient_context"] is False


def test_empty_retrieval_is_insufficient(validator):
    result = validator.validate_retrieval([])

    assert result["sufficient_context"] is False
    assert result["relevant_documents"] == []


def test_custom_minimum_relevant_chunks(sample_documents):
    validator = ResponseValidator(
        min_similarity_score=0.35,
        min_relevant_chunks=3
    )

    result = validator.validate_retrieval(sample_documents)

    assert result["sufficient_context"] is False


def test_citations_are_generated(validator, sample_documents):
    result = validator.generate_citations(sample_documents[:2])

    assert len(result) == 2
    assert result[0]["reference"] == "ai.txt, page 2"
    assert result[1]["reference"] == "ml.pdf, page 3"


def test_duplicate_citations_are_removed(validator, sample_documents):
    duplicate = sample_documents[0].copy()

    duplicate["id"] = "chunk_4"
    duplicate["content"] = "Another chunk from the same page."

    documents = sample_documents[:2] + [duplicate]

    citations = validator.generate_citations(documents)

    assert len(citations) == 2


def test_citation_without_page_number(validator):
    documents = [
        {
            "content": "Some content",
            "metadata": {"source": "notes.txt"},
            "similarity_score": 0.90
        }
    ]

    citations = validator.generate_citations(documents)

    assert citations[0]["reference"] == "notes.txt"
    assert citations[0]["page_number"] is None


def test_answer_validation_with_relevant_context(
    validator,
    sample_documents
):
    result = validator.validate_answer(
        "Machine learning is a branch of AI.",
        sample_documents
    )

    assert result["is_grounded"] is True
    assert len(result["citations"]) == 2
    assert len(result["rejected_documents"]) == 1


def test_answer_validation_without_relevant_context(validator):
    result = validator.validate_answer(
        "I do not have enough information.",
        []
    )

    assert result["is_grounded"] is False
    assert result["citations"] == []


def test_invalid_answer(validator):
    with pytest.raises(ValueError):
        validator.validate_answer("   ", [])


def test_invalid_similarity_score(validator):
    documents = [
        {
            "content": "Test content",
            "metadata": {},
            "similarity_score": 1.5
        }
    ]

    with pytest.raises(ValueError):
        validator.validate_retrieval(documents)


def test_invalid_document_list(validator):
    with pytest.raises(TypeError):
        validator.validate_retrieval("not a list")


def test_invalid_threshold():
    with pytest.raises(ValueError):
        ResponseValidator(min_similarity_score=1.5)


def test_invalid_minimum_chunks():
    with pytest.raises(ValueError):
        ResponseValidator(min_relevant_chunks=0)

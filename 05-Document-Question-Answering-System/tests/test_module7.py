
import pytest

from src.llm_answer_generator import LLMAnswerGenerator


class FakeResponse:

    def __init__(self, text):
        self.text = text


class FakeModels:

    def __init__(self, answer="Artificial Intelligence is a field of computer science."):
        self.answer = answer
        self.last_prompt = None
        self.last_model = None

    def generate_content(self, model, contents):

        self.last_model = model
        self.last_prompt = contents

        return FakeResponse(self.answer)


class FakeClient:

    def __init__(self, answer="Artificial Intelligence is a field of computer science."):
        self.models = FakeModels(answer)


@pytest.fixture
def generator():

    return LLMAnswerGenerator(
        model_name="test-model",
        client=FakeClient()
    )


@pytest.fixture
def sample_documents():

    return [
        {
            "content": "Artificial Intelligence is a field of computer science.",
            "metadata": {
                "source": "ai.pdf",
                "page_number": 2,
                "section_title": "Introduction"
            }
        },
        {
            "content": "Machine Learning is a subset of AI.",
            "metadata": {
                "source": "ml.pdf",
                "page_number": 4
            }
        }
    ]


def test_build_context(generator, sample_documents):

    context = generator.build_context(sample_documents)

    assert "Artificial Intelligence" in context
    assert "ai.pdf" in context
    assert "Page: 2" in context


def test_build_prompt(generator, sample_documents):

    prompt = generator.build_prompt(
        "What is AI?",
        sample_documents
    )

    assert "What is AI?" in prompt
    assert "Artificial Intelligence" in prompt
    assert "DOCUMENT CONTEXT" in prompt


def test_generate_answer(generator):

    answer = generator.generate_answer("Test prompt")

    assert isinstance(answer, str)
    assert "Artificial Intelligence" in answer


def test_answer_question(generator, sample_documents):

    result = generator.answer_question(
        "What is AI?",
        sample_documents
    )

    assert result["is_context_available"] is True
    assert result["question"] == "What is AI?"
    assert "Artificial Intelligence" in result["answer"]


def test_insufficient_context(generator):

    result = generator.answer_question(
        "What is AI?",
        []
    )

    assert result["is_context_available"] is False
    assert "could not find sufficient" in result["answer"].lower()


def test_empty_document_content(generator):

    documents = [{
        "content": "   ",
        "metadata": {"source": "empty.pdf"}
    }]

    result = generator.answer_question(
        "What is AI?",
        documents
    )

    assert result["is_context_available"] is False


def test_invalid_question(generator):

    with pytest.raises(ValueError):
        generator.answer_question("   ", [])


def test_invalid_question_type(generator):

    with pytest.raises(TypeError):
        generator.answer_question(123, [])


def test_invalid_documents(generator):

    with pytest.raises(TypeError):
        generator.answer_question("What is AI?", "invalid")


def test_context_metadata(generator):

    documents = [{
        "content": "Neural networks are used in deep learning.",
        "metadata": {
            "source": "deep_learning.pdf",
            "page_number": 5,
            "section_title": "Neural Networks"
        }
    }]

    context = generator.build_context(documents)

    assert "deep_learning.pdf" in context
    assert "Page: 5" in context
    assert "Neural Networks" in context


def test_model_name(generator):

    assert generator.model_name == "test-model"


def test_empty_prompt(generator):

    with pytest.raises(ValueError):
        generator.generate_answer("   ")


def test_invalid_prompt(generator):

    with pytest.raises(TypeError):
        generator.generate_answer(123)


def test_generate_answer_api_failure():

    class FailingModels:

        def generate_content(self, model, contents):
            raise Exception("API unavailable")

    class FailingClient:
        models = FailingModels()

    obj = LLMAnswerGenerator(
        client=FailingClient()
    )

    with pytest.raises(RuntimeError):
        obj.generate_answer("Test prompt")


def test_empty_llm_response():

    obj = LLMAnswerGenerator(
        client=FakeClient("")
    )

    with pytest.raises(RuntimeError):
        obj.generate_answer("Test prompt")


def test_retrieve_and_answer(generator):

    class FakeRetriever:

        def hybrid_search(
            self,
            query,
            top_k=None,
            metadata_filter=None
        ):

            return [{
                "content": "AI is a field of computer science.",
                "metadata": {"source": "ai.pdf"}
            }]

    result = generator.retrieve_and_answer(
        "What is AI?",
        FakeRetriever()
    )

    assert result["is_context_available"] is True
    assert result["question"] == "What is AI?"


def test_retrieve_and_answer_empty_result(generator):

    class FakeRetriever:

        def hybrid_search(
            self,
            query,
            top_k=None,
            metadata_filter=None
        ):
            return []

    result = generator.retrieve_and_answer(
        "What is AI?",
        FakeRetriever()
    )

    assert result["is_context_available"] is False


def test_invalid_retriever_query(generator):

    class FakeRetriever:

        def hybrid_search(self, *args, **kwargs):
            return []

    with pytest.raises(ValueError):
        generator.retrieve_and_answer(
            "   ",
            FakeRetriever()
        )


def test_invalid_minimum_context():

    with pytest.raises(ValueError):
        LLMAnswerGenerator(
            client=FakeClient(),
            min_context_chunks=0
        )

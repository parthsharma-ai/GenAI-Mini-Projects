
import pytest
import math

from src.embedding_generator import EmbeddingGenerator


class FakeEmbeddingModel:

    def encode(
        self,
        texts,
        batch_size,
        convert_to_numpy,
        normalize_embeddings,
        show_progress_bar
    ):

        embeddings = []

        for text in texts:

            vector = [float(len(text)), 2.0, 3.0]

            magnitude = math.sqrt(
                sum(value ** 2 for value in vector)
            )

            if normalize_embeddings:
                vector = [
                    value / magnitude
                    for value in vector
                ]

            embeddings.append(vector)

        return FakeArray(embeddings)


class FakeArray:

    def __init__(self, values):
        self.values = values

    def tolist(self):
        return self.values


@pytest.fixture
def generator():

    obj = EmbeddingGenerator(batch_size=4)

    obj.load_model = lambda: FakeEmbeddingModel()

    return obj


def test_generate_embeddings(generator):

    result = generator.generate_embeddings([
        "Artificial Intelligence",
        "Machine Learning"
    ])

    assert len(result) == 2
    assert len(result[0]) == 3


def test_empty_text_list(generator):

    result = generator.generate_embeddings([])

    assert result == []


def test_invalid_input_type(generator):

    with pytest.raises(TypeError):
        generator.generate_embeddings("Hello")


def test_non_string_text(generator):

    with pytest.raises(TypeError):
        generator.generate_embeddings(["Hello", 123])


def test_empty_text_validation(generator):

    with pytest.raises(ValueError):
        generator.generate_embeddings(["Hello", "   "])


def test_invalid_batch_size():

    with pytest.raises(ValueError):
        EmbeddingGenerator(batch_size=0)


def test_batch_size_type():

    with pytest.raises(TypeError):
        EmbeddingGenerator(batch_size=2.5)


def test_normalized_embeddings(generator):

    result = generator.generate_embeddings(["Hello world"])

    vector = result[0]

    magnitude = math.sqrt(
        sum(value ** 2 for value in vector)
    )

    assert abs(magnitude - 1.0) < 1e-6


def test_generate_document_embeddings(generator):

    documents = [
        {
            "content": "Artificial Intelligence",
            "metadata": {"source": "ai.pdf"}
        },
        {
            "content": "Machine Learning",
            "metadata": {"source": "ml.pdf"}
        }
    ]

    result = generator.generate_document_embeddings(documents)

    assert len(result) == 2
    assert "embedding" in result[0]
    assert result[0]["metadata"]["source"] == "ai.pdf"


def test_document_metadata_preservation(generator):

    documents = [{
        "content": "Testing embeddings",
        "metadata": {
            "source": "test.pdf",
            "page_number": 3,
            "chunk_id": "chunk_001"
        }
    }]

    result = generator.generate_document_embeddings(documents)

    assert result[0]["metadata"]["source"] == "test.pdf"
    assert result[0]["metadata"]["page_number"] == 3
    assert result[0]["metadata"]["chunk_id"] == "chunk_001"


def test_empty_documents(generator):

    assert generator.generate_document_embeddings([]) == []


def test_invalid_document_content(generator):

    documents = [{
        "content": "",
        "metadata": {}
    }]

    with pytest.raises(ValueError):
        generator.generate_document_embeddings(documents)


def test_invalid_metadata(generator):

    documents = [{
        "content": "Test content",
        "metadata": "invalid"
    }]

    with pytest.raises(TypeError):
        generator.generate_document_embeddings(documents)


def test_invalid_document_list(generator):

    with pytest.raises(TypeError):
        generator.generate_document_embeddings("invalid")


import numpy as np
import pytest

from src.embedding_generator import EmbeddingGenerator


class FakeEmbeddingModel:
    def __init__(self, dimension=384):
        self.dimension = dimension
        self.last_batch_size = None

    def encode(
        self,
        texts,
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ):
        self.last_batch_size = batch_size

        vectors = []

        for text in texts:
            vector = np.zeros(self.dimension, dtype=np.float32)

            for index, char in enumerate(text):
                vector[index % self.dimension] += ord(char)

            if normalize_embeddings:
                norm = np.linalg.norm(vector)

                if norm > 0:
                    vector = vector / norm

            vectors.append(vector)

        return np.array(vectors, dtype=np.float32)

    def get_sentence_embedding_dimension(self):
        return self.dimension


@pytest.fixture
def generator():
    instance = EmbeddingGenerator(batch_size=16)
    instance.model = FakeEmbeddingModel()
    return instance


def test_initialization():
    generator = EmbeddingGenerator()

    assert generator.model_name == (
        "sentence-transformers/all-MiniLM-L6-v2"
    )
    assert generator.batch_size == 32
    assert generator.model is None


def test_custom_initialization():
    generator = EmbeddingGenerator(
        model_name="custom-model",
        batch_size=8,
        device="cpu",
    )

    assert generator.model_name == "custom-model"
    assert generator.batch_size == 8
    assert generator.device == "cpu"


def test_invalid_batch_size():
    with pytest.raises(ValueError):
        EmbeddingGenerator(batch_size=0)


def test_negative_batch_size():
    with pytest.raises(ValueError):
        EmbeddingGenerator(batch_size=-1)


def test_invalid_batch_size_type():
    with pytest.raises(ValueError):
        EmbeddingGenerator(batch_size=2.5)


def test_generate_embeddings(generator):
    result = generator.generate_embeddings([
        "Artificial intelligence",
        "Machine learning",
    ])

    assert len(result) == 2
    assert len(result[0]) == 384
    assert len(result[1]) == 384


def test_embeddings_are_normalized(generator):
    result = generator.generate_embeddings([
        "Artificial intelligence",
        "Deep learning",
    ])

    for embedding in result:
        assert np.linalg.norm(embedding) == pytest.approx(
            1.0,
            abs=1e-5,
        )


def test_empty_list(generator):
    assert generator.generate_embeddings([]) == []


def test_invalid_input_type(generator):
    with pytest.raises(TypeError):
        generator.generate_embeddings("not a list")


def test_non_string_text(generator):
    with pytest.raises(TypeError):
        generator.generate_embeddings(["valid", 123])


def test_empty_text(generator):
    with pytest.raises(ValueError):
        generator.generate_embeddings(["valid", ""])


def test_query_embedding(generator):
    result = generator.generate_query_embedding(
        "What is artificial intelligence?"
    )

    assert len(result) == 384


def test_empty_query(generator):
    with pytest.raises(ValueError):
        generator.generate_query_embedding("  ")


def test_invalid_query_type(generator):
    with pytest.raises(TypeError):
        generator.generate_query_embedding(123)


def test_generate_document_embeddings(generator):
    documents = [
        {
            "content": "First document",
            "metadata": {"source": "first.txt"},
        },
        {
            "content": "Second document",
            "metadata": {"source": "second.txt"},
        },
    ]

    result = generator.generate_document_embeddings(documents)

    assert len(result) == 2
    assert len(result[0]["embedding"]) == 384
    assert result[0]["metadata"]["source"] == "first.txt"


def test_empty_documents(generator):
    assert generator.generate_document_embeddings([]) == []


def test_invalid_documents_type(generator):
    with pytest.raises(TypeError):
        generator.generate_document_embeddings("invalid")


def test_missing_document_content(generator):
    with pytest.raises(ValueError):
        generator.generate_document_embeddings([
            {"metadata": {}}
        ])


def test_invalid_document_content(generator):
    with pytest.raises(TypeError):
        generator.generate_document_embeddings([
            {"content": 123}
        ])


def test_empty_document_content(generator):
    with pytest.raises(ValueError):
        generator.generate_document_embeddings([
            {"content": " "}
        ])


def test_invalid_metadata(generator):
    with pytest.raises(TypeError):
        generator.generate_document_embeddings([
            {
                "content": "Valid content",
                "metadata": "invalid",
            }
        ])


def test_metadata_is_preserved(generator):
    documents = [{
        "content": "Sample content",
        "metadata": {
            "source": "sample.pdf",
            "page_number": 4,
            "chunk_id": "abc123",
        },
    }]

    result = generator.generate_document_embeddings(documents)

    assert result[0]["metadata"]["source"] == "sample.pdf"
    assert result[0]["metadata"]["page_number"] == 4
    assert result[0]["metadata"]["chunk_id"] == "abc123"


def test_get_embedding_dimension(generator):
    assert generator.get_embedding_dimension() == 384


def test_model_is_reused(generator):
    first = generator.load_model()
    second = generator.load_model()

    assert first is second


def test_batch_size_passed_to_model(generator):
    generator.generate_embeddings(["First", "Second"])

    assert generator.model.last_batch_size == 16


def test_non_finite_embeddings_are_rejected():
    class InvalidModel:
        def encode(self, texts, **kwargs):
            return np.full((len(texts), 3), np.nan)

    generator = EmbeddingGenerator()
    generator.model = InvalidModel()

    with pytest.raises(ValueError):
        generator.generate_embeddings(["test"])


def test_invalid_embedding_shape():
    class InvalidModel:
        def encode(self, texts, **kwargs):
            return np.zeros((1, 3))

    generator = EmbeddingGenerator()
    generator.model = InvalidModel()

    with pytest.raises(ValueError):
        generator.generate_embeddings(["one", "two"])

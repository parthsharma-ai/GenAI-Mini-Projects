
import numpy as np
import pytest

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
        # Generate deterministic 384-dimensional test vectors
        vectors = []

        for text in texts:
            vector = np.zeros(384, dtype=float)
            vector[0] = len(text)
            vector[1] = 1.0

            if normalize_embeddings:
                vector = vector / np.linalg.norm(vector)

            vectors.append(vector)

        return np.array(vectors)


@pytest.fixture
def generator():
    embedding_generator = EmbeddingGenerator()
    embedding_generator.model = FakeEmbeddingModel()
    return embedding_generator


def test_generate_single_embedding(generator):
    result = generator.generate_embeddings(["Artificial Intelligence"])

    assert len(result) == 1
    assert len(result[0]) == 384


def test_generate_multiple_embeddings(generator):
    texts = ["Machine Learning", "Deep Learning", "Neural Networks"]

    result = generator.generate_embeddings(texts)

    assert len(result) == 3
    assert all(len(vector) == 384 for vector in result)


def test_embeddings_are_normalized(generator):
    result = generator.generate_embeddings(["Artificial Intelligence"])

    vector = np.array(result[0])
    magnitude = np.linalg.norm(vector)

    assert magnitude == pytest.approx(1.0)


def test_empty_list(generator):
    assert generator.generate_embeddings([]) == []


def test_invalid_input_type(generator):
    with pytest.raises(TypeError):
        generator.generate_embeddings("Artificial Intelligence")


def test_non_string_item(generator):
    with pytest.raises(TypeError):
        generator.generate_embeddings(["AI", 123])


def test_empty_text(generator):
    with pytest.raises(ValueError):
        generator.generate_embeddings(["   "])


def test_document_embeddings_preserve_metadata(generator):
    documents = [
        {
            "content": "Artificial Intelligence is transforming technology.",
            "metadata": {
                "source": "sample.txt",
                "chunk_index": 0
            }
        }
    ]

    result = generator.generate_document_embeddings(documents)

    assert len(result) == 1
    assert len(result[0]["embedding"]) == 384
    assert result[0]["metadata"]["source"] == "sample.txt"
    assert result[0]["metadata"]["chunk_index"] == 0
    assert result[0]["content"] == documents[0]["content"]


def test_invalid_batch_size():
    with pytest.raises(ValueError):
        EmbeddingGenerator(batch_size=0)


def test_model_is_loaded_only_once(generator):
    first_model = generator.load_model()
    second_model = generator.load_model()

    assert first_model is second_model

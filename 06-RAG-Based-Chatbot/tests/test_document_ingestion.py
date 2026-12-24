
import pytest

from src.document_ingestion import DocumentIngestionPipeline


class FakeDocumentLoader:
    def load_document(self, file_path):
        return [
            {
                "content": "Artificial intelligence is transforming industries.",
                "metadata": {"source": "sample.txt"},
            }
        ]

    def load_directory(self, directory_path):
        return [
            {
                "content": "Artificial intelligence is transforming industries.",
                "metadata": {"source": "sample.txt"},
            },
            {
                "content": "Machine learning is a branch of artificial intelligence.",
                "metadata": {"source": "notes.txt"},
            },
        ]


class FakeTextChunker:
    def chunk_documents(self, documents):
        chunks = []

        for index, document in enumerate(documents):
            chunks.append({
                "content": document["content"],
                "metadata": {
                    **document["metadata"],
                    "chunk_id": f"chunk-{index}",
                    "chunk_index": index,
                },
            })

        return chunks


class FakeEmbeddingGenerator:
    def generate_document_embeddings(self, documents):
        return [
            {
                **document,
                "embedding": [0.1, 0.2, 0.3],
            }
            for document in documents
        ]


class FakeVectorDatabase:
    def __init__(self):
        self.documents = []

    def add_documents(self, documents):
        self.documents.extend(documents)
        return len(documents)


@pytest.fixture
def pipeline():
    loader = FakeDocumentLoader()
    chunker = FakeTextChunker()
    embedder = FakeEmbeddingGenerator()
    database = FakeVectorDatabase()

    instance = DocumentIngestionPipeline(
        loader,
        chunker,
        embedder,
        database,
    )

    return instance, database


def test_ingest_documents_success(pipeline):
    instance, database = pipeline

    documents = FakeDocumentLoader().load_document("sample.txt")
    result = instance.ingest_documents(documents)

    assert result["documents_loaded"] == 1
    assert result["chunks_created"] == 1
    assert result["chunks_stored"] == 1
    assert len(database.documents) == 1


def test_ingest_directory_success(pipeline):
    instance, database = pipeline

    result = instance.ingest_directory("documents")

    assert result["documents_loaded"] == 2
    assert result["chunks_created"] == 2
    assert result["chunks_stored"] == 2
    assert len(database.documents) == 2


def test_ingest_file_success(pipeline):
    instance, database = pipeline

    result = instance.ingest_file("sample.txt")

    assert result["documents_loaded"] == 1
    assert result["chunks_stored"] == 1
    assert len(database.documents) == 1


def test_empty_documents(pipeline):
    instance, database = pipeline

    result = instance.ingest_documents([])

    assert result["documents_loaded"] == 0
    assert result["chunks_created"] == 0
    assert result["chunks_stored"] == 0
    assert database.documents == []


def test_invalid_documents_input(pipeline):
    instance, _ = pipeline

    with pytest.raises(TypeError):
        instance.ingest_documents("invalid")


def test_no_chunks_created(pipeline):
    instance, database = pipeline
    instance.text_chunker.chunk_documents = lambda documents: []

    documents = FakeDocumentLoader().load_document("sample.txt")
    result = instance.ingest_documents(documents)

    assert result["documents_loaded"] == 1
    assert result["chunks_created"] == 0
    assert result["chunks_stored"] == 0
    assert database.documents == []


def test_embedding_count_mismatch(pipeline):
    instance, _ = pipeline
    instance.embedding_generator.generate_document_embeddings = (
        lambda documents: []
    )

    documents = FakeDocumentLoader().load_document("sample.txt")

    with pytest.raises(ValueError):
        instance.ingest_documents(documents)

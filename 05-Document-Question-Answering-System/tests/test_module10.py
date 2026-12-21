
import pytest

from src.document_loader import DocumentLoader
from src.structure_extractor import DocumentStructureExtractor
from src.intelligent_chunker import IntelligentChunker
from src.vector_database import VectorDatabase
from src.advanced_retriever import AdvancedRetriever
from src.llm_answer_generator import LLMAnswerGenerator


class FakeEmbeddingGenerator:

    def generate_embeddings(self, texts):
        return [
            [1.0, 0.0, 0.0]
            for _ in texts
        ]

    def generate_document_embeddings(self, documents):

        results = []

        embeddings = self.generate_embeddings(
            [document["content"] for document in documents]
        )

        for document, embedding in zip(documents, embeddings):

            results.append({
                "content": document["content"],
                "metadata": document.get("metadata", {}).copy(),
                "embedding": embedding
            })

        return results


class FakeResponse:

    def __init__(self, text):
        self.text = text


class FakeModels:

    def generate_content(self, model, contents):

        return FakeResponse(
            "Artificial Intelligence is a field of computer science."
        )


class FakeClient:

    def __init__(self):
        self.models = FakeModels()


@pytest.fixture
def pipeline(tmp_path):

    documents_directory = tmp_path / "documents"
    documents_directory.mkdir()

    (documents_directory / "ai.txt").write_text(
        "Artificial Intelligence is a field of computer science. "
        "It includes machine learning and neural networks.",
        encoding="utf-8"
    )

    (documents_directory / "ml.txt").write_text(
        "Machine Learning is a subset of Artificial Intelligence. "
        "It uses algorithms to learn patterns from data.",
        encoding="utf-8"
    )

    # Module 1: Document loading
    loader = DocumentLoader()

    documents = loader.load_directory(
        documents_directory
    )

    # Module 2: Structure extraction
    structure_extractor = DocumentStructureExtractor()

    structured_documents = (
        structure_extractor.extract_structure(documents)
    )

    # Module 3: Chunking
    chunker = IntelligentChunker(
        chunk_size=500,
        chunk_overlap=80
    )

    chunks = chunker.chunk_documents(
        structured_documents
    )

    # Module 4: Embeddings
    embedding_generator = FakeEmbeddingGenerator()

    embedded_documents = (
        embedding_generator.generate_document_embeddings(
            chunks
        )
    )

    # Module 5: Vector database
    database = VectorDatabase(
        persist_directory=tmp_path / "chroma_db",
        collection_name="integration_test"
    )

    database.add_documents(
        embedded_documents
    )

    # Module 6: Retrieval
    retriever = AdvancedRetriever(
        vector_database=database,
        embedding_generator=embedding_generator,
        top_k=5
    )

    retriever.build_keyword_index(chunks)

    # Module 7 and 8: Answer generation and validation
    answer_generator = LLMAnswerGenerator(
        model_name="test-model",
        client=FakeClient()
    )

    return {
        "loader": loader,
        "documents": documents,
        "structured_documents": structured_documents,
        "chunks": chunks,
        "embedded_documents": embedded_documents,
        "database": database,
        "retriever": retriever,
        "answer_generator": answer_generator
    }


def test_complete_document_loading(pipeline):

    assert len(pipeline["documents"]) == 2


def test_structure_extraction(pipeline):

    assert len(pipeline["structured_documents"]) >= 2

    assert all(
        "structure_type" in document["metadata"]
        for document in pipeline["structured_documents"]
    )


def test_chunk_generation(pipeline):

    assert len(pipeline["chunks"]) >= 2

    assert all(
        "chunk_id" in chunk["metadata"]
        for chunk in pipeline["chunks"]
    )


def test_embedding_generation(pipeline):

    assert len(pipeline["embedded_documents"]) == len(
        pipeline["chunks"]
    )

    assert all(
        len(document["embedding"]) == 3
        for document in pipeline["embedded_documents"]
    )


def test_vector_database_storage(pipeline):

    assert (
        pipeline["database"].count_documents()
        == len(pipeline["chunks"])
    )


def test_semantic_retrieval(pipeline):

    results = pipeline["retriever"].semantic_search(
        "Artificial Intelligence",
        top_k=3
    )

    assert len(results) >= 1
    assert "content" in results[0]


def test_keyword_retrieval(pipeline):

    results = pipeline["retriever"].keyword_search(
        "Artificial Intelligence",
        top_k=3
    )

    assert len(results) >= 1


def test_hybrid_retrieval(pipeline):

    results = pipeline["retriever"].hybrid_search(
        "Artificial Intelligence",
        top_k=3
    )

    assert len(results) >= 1

    assert all(
        "rrf_score" in result
        for result in results
    )


def test_answer_generation(pipeline):

    result = pipeline["answer_generator"].retrieve_and_answer(
        "What is Artificial Intelligence?",
        pipeline["retriever"]
    )

    assert result["is_context_available"] is True
    assert result["is_grounded"] is True
    assert len(result["answer"]) > 0


def test_citation_generation(pipeline):

    result = pipeline["answer_generator"].retrieve_and_answer(
        "What is Artificial Intelligence?",
        pipeline["retriever"]
    )

    assert len(result["citations"]) >= 1

    assert "source" in result["citations"][0]


def test_insufficient_context_handling(pipeline):

    result = pipeline["answer_generator"].answer_question(
        "What is Artificial Intelligence?",
        []
    )

    assert result["is_context_available"] is False
    assert result["is_grounded"] is False


def test_metadata_preservation(pipeline):

    result = pipeline["database"].get_documents()

    assert len(result) >= 1

    assert all(
        "source" in document["metadata"]
        for document in result
    )


def test_unique_chunk_ids(pipeline):

    ids = [
        document["metadata"]["chunk_id"]
        for document in pipeline["chunks"]
    ]

    assert len(ids) == len(set(ids))


def test_database_cleanup(pipeline):

    deleted = pipeline["database"].clear_database()

    assert deleted == len(pipeline["chunks"])
    assert pipeline["database"].count_documents() == 0

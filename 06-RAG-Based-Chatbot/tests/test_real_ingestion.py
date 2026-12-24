
from src.document_loader import DocumentLoader
from src.text_chunker import TextChunker
from src.embedding_generator import EmbeddingGenerator
from src.vector_database import VectorDatabase
from src.document_ingestion import DocumentIngestionPipeline


def main():
    print("\n1. Initializing components...")

    loader = DocumentLoader()
    chunker = TextChunker(
        chunk_size=500,
        chunk_overlap=80,
    )
    embedder = EmbeddingGenerator(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    database = VectorDatabase(
        persist_directory="./data/integration_chroma_db",
        collection_name="integration_test",
    )

    # Clear previous test records to avoid duplicate IDs.
    database.clear_database()

    pipeline = DocumentIngestionPipeline(
        document_loader=loader,
        text_chunker=chunker,
        embedding_generator=embedder,
        vector_database=database,
    )

    print("Components initialized.")

    print("\n2. Loading and ingesting sample document...")

    result = pipeline.ingest_file(
        "documents/integration_sample.txt"
    )

    print("Ingestion result:", result)

    assert result["documents_loaded"] > 0
    assert result["chunks_created"] > 0
    assert result["chunks_stored"] > 0

    print("\n3. Checking ChromaDB storage...")

    stored_count = database.count_documents()
    print("Stored chunks:", stored_count)

    assert stored_count == result["chunks_stored"]

    print("\n4. Testing semantic retrieval...")

    query = "How does RAG use vector databases?"

    query_embedding = embedder.generate_query_embedding(query)

    search_results = database.search_by_embedding(
        query_embedding=query_embedding,
        top_k=3,
    )

    print("Query:", query)
    print("Retrieved results:", len(search_results))

    assert len(search_results) > 0

    for index, item in enumerate(search_results, start=1):
        print(f"\nResult {index}")
        print("Content:", item["content"])
        print("Source:", item["metadata"].get("source"))
        print("Distance:", item["distance"])

    print("\nSUCCESS: Real ingestion and retrieval completed.")


if __name__ == "__main__":
    main()

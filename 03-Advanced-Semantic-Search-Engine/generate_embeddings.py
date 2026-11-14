
from src.document_loader import DocumentLoader
from src.text_chunker import TextChunker
from src.embedding_manager import EmbeddingManager


def main():

    # Step 1: Load documents
    loader = DocumentLoader()

    documents = loader.load_documents()

    # Step 2: Divide documents into chunks
    chunker = TextChunker(
        chunk_size=100,
        chunk_overlap=20
    )

    chunks = chunker.chunk_documents(documents)

    # Step 3: Initialize embedding model
    embedding_manager = EmbeddingManager()

    # Step 4: Generate embeddings
    embeddings = embedding_manager.generate_embeddings(chunks)

    # Step 5: Save embeddings and metadata
    embedding_manager.save_embeddings(
        embeddings,
        chunks
    )

    print("\n========== FINAL SUMMARY ==========")

    print("Documents loaded:", len(documents))
    print("Chunks created:", len(chunks))
    print("Embedding shape:", embeddings.shape)
    print("Embedding dimensions:", embeddings.shape[1])

    print("\nModule 2 completed successfully!")


if __name__ == "__main__":
    main()

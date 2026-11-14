
from src.embedding_manager import EmbeddingManager
from src.vector_store import FaissVectorStore


def main():

    print("Loading saved embeddings...")

    # Load Module 2 outputs
    embeddings, chunks = (
        EmbeddingManager.load_embeddings()
    )

    print("Embeddings shape:", embeddings.shape)
    print("Metadata records:", len(chunks))

    # Create vector store
    vector_store = FaissVectorStore(
        dimension=384
    )

    # Build FAISS index
    vector_store.build_index(
        embeddings,
        chunks
    )

    # Save index
    vector_store.save_index()

    print("\n========== INDEX SUMMARY ==========")

    print("Total vectors:", vector_store.index.ntotal)
    print("Vector dimensions:", vector_store.index.d)

    print("\nFAISS indexing completed successfully!")


if __name__ == "__main__":
    main()

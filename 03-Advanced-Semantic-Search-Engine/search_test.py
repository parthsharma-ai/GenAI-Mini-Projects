
from src.embedding_manager import EmbeddingManager
from src.vector_store import FaissVectorStore


def main():

    embedding_manager = EmbeddingManager()

    vector_store = FaissVectorStore(dimension=384)
    vector_store.load_index()

    query = "What is artificial intelligence?"

    print("\nUser Query:", query)

    query_embedding = embedding_manager.model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    results = vector_store.search(
        query_embedding,
        top_k=3
    )

    print("\n========== SEARCH RESULTS ==========")

    for rank, result in enumerate(results, start=1):

        print(f"\nRank: {rank}")
        print(f"Score: {result['score']:.4f}")
        print(f"Source: {result['metadata']['source']}")
        print(f"Text: {result['text']}")


if __name__ == "__main__":
    main()

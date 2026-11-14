
import numpy as np

from src.embedding_manager import EmbeddingManager
from src.vector_store import FaissVectorStore


def main():

    print("TESTING FAISS VECTOR INDEX")

    embeddings, chunks = EmbeddingManager.load_embeddings()

    vector_store = FaissVectorStore(dimension=384)

    # Test 1: Build index
    vector_store.build_index(embeddings, chunks)

    assert vector_store.index.ntotal == len(chunks)

    # Test 2: Check dimensions
    assert vector_store.index.d == 384

    # Test 3: Search
    results = vector_store.search(
        embeddings[0],
        top_k=2
    )

    assert len(results) == 2

    # Test 4: First result should match query vector
    assert results[0]["score"] > 0.99

    # Test 5: Save index
    vector_store.save_index()

    # Test 6: Load index
    new_store = FaissVectorStore(dimension=384)
    new_store.load_index()

    assert new_store.index.ntotal == len(chunks)

    # Test 7: Search loaded index
    loaded_results = new_store.search(
        embeddings[0],
        top_k=2
    )

    assert len(loaded_results) == 2

    assert np.isclose(
        results[0]["score"],
        loaded_results[0]["score"],
        atol=1e-5
    )

    print("\nALL MODULE 3 TESTS PASSED!")


if __name__ == "__main__":
    main()


from src.hybrid_search import HybridSearch


def main():

    print("TESTING HYBRID SEARCH")

    search_engine = HybridSearch()

    # Test 1: Load both indexes
    search_engine.load_indexes()

    assert search_engine.vector_store.index is not None
    assert search_engine.bm25_search.bm25 is not None

    # Test 2: Perform hybrid search
    results = search_engine.search(
        "artificial intelligence",
        top_k=3
    )

    assert len(results) > 0

    # Test 3: Check result structure
    for result in results:

        assert "text" in result
        assert "metadata" in result
        assert "rrf_score" in result
        assert "faiss_score" in result
        assert "bm25_score" in result

    # Test 4: Check ranking order
    scores = [
        result["rrf_score"]
        for result in results
    ]

    assert scores == sorted(scores, reverse=True)

    # Test 5: Check duplicate removal
    keys = [
        search_engine.get_chunk_key(result)
        for result in results
    ]

    assert len(keys) == len(set(keys))

    # Test 6: Check empty query handling
    try:

        search_engine.search("   ")

        raise AssertionError("Empty query was not rejected.")

    except ValueError:
        pass

    print("\nALL MODULE 5 TESTS PASSED!")


if __name__ == "__main__":
    main()

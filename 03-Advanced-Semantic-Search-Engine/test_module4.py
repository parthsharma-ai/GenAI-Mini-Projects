
import json
import numpy as np

from src.bm25_search import BM25Search


def main():

    print("TESTING BM25 KEYWORD SEARCH")

    # Load chunks
    with open(
        "outputs/chunk_metadata.json",
        "r",
        encoding="utf-8"
    ) as file:

        chunks = json.load(file)

    # Initialize search engine
    search_engine = BM25Search()

    # Test 1: Build index
    search_engine.build_index(chunks)

    assert search_engine.bm25 is not None

    # Test 2: Check indexed documents
    assert len(search_engine.chunks) == len(chunks)

    # Test 3: Search
    results = search_engine.search(
        "artificial intelligence",
        top_k=2
    )

    assert len(results) == min(2, len(chunks))

    # Test 4: Check result structure
    for result in results:

        assert "text" in result
        assert "score" in result
        assert "metadata" in result

        assert "source" in result["metadata"]

        assert np.isfinite(result["score"])

    # Test 5: Check ranking order
    scores = [result["score"] for result in results]

    assert scores == sorted(scores, reverse=True)

    # Test 6: Empty query should be rejected
    try:
        search_engine.search("   ")
        raise AssertionError("Empty query was not rejected.")

    except ValueError:
        pass

    print("\nALL MODULE 4 TESTS PASSED!")


if __name__ == "__main__":
    main()

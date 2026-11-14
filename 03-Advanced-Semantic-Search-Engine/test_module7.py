
from src.reranker import CrossEncoderReranker


def main():

    print("TESTING CROSS-ENCODER RERANKER")

    # Sample retrieved candidates
    sample_results = [

        {
            "text": "Machine learning enables computers to learn from data.",
            "rrf_score": 0.030,
            "metadata": {
                "source": "machine_learning.txt",
                "chunk_id": 0
            }
        },

        {
            "text": "Artificial intelligence is used in healthcare.",
            "rrf_score": 0.025,
            "metadata": {
                "source": "artificial_intelligence.txt",
                "chunk_id": 0
            }
        },

        {
            "text": "Generative AI creates text, images and code.",
            "rrf_score": 0.020,
            "metadata": {
                "source": "generative_ai.txt",
                "chunk_id": 0
            }
        }
    ]

    reranker = CrossEncoderReranker()

    query = "How do computers learn from data?"

    # Test 1: Reranking
    results = reranker.rerank(
        query,
        sample_results,
        top_k=3
    )

    assert len(results) == 3

    # Test 2: Score exists
    for result in results:

        assert "cross_encoder_score" in result

    # Test 3: Results are sorted
    scores = [
        result["cross_encoder_score"]
        for result in results
    ]

    assert scores == sorted(scores, reverse=True)

    # Test 4: Top-k works
    top_results = reranker.rerank(
        query,
        sample_results,
        top_k=2
    )

    assert len(top_results) == 2

    # Test 5: Empty results
    empty_results = reranker.rerank(
        query,
        [],
        top_k=3
    )

    assert len(empty_results) == 0

    # Test 6: Empty query validation
    try:

        reranker.rerank(
            "   ",
            sample_results
        )

        raise AssertionError("Empty query was not rejected.")

    except ValueError:
        pass

    print("\nALL MODULE 7 TESTS PASSED!")


if __name__ == "__main__":
    main()

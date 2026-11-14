
from src.metadata_filter import MetadataFilter


def main():

    print("TESTING METADATA FILTERING")

    # Sample hybrid search results
    sample_results = [
        {
            "text": "AI uses machine learning.",
            "rrf_score": 0.032,
            "metadata": {
                "source": "machine_learning.txt",
                "chunk_id": 0
            }
        },
        {
            "text": "Generative AI creates content.",
            "rrf_score": 0.025,
            "metadata": {
                "source": "generative_ai.txt",
                "chunk_id": 0
            }
        },
        {
            "text": "AI is used in healthcare.",
            "rrf_score": 0.020,
            "metadata": {
                "source": "artificial_intelligence.txt",
                "chunk_id": 1
            }
        }
    ]

    # Test 1: Filter by source
    results = MetadataFilter.filter_results(
        sample_results,
        allowed_sources=["machine_learning.txt"]
    )

    assert len(results) == 1
    assert results[0]["metadata"]["source"] == "machine_learning.txt"

    # Test 2: Filter by chunk ID
    results = MetadataFilter.filter_results(
        sample_results,
        metadata_filters={"chunk_id": 0}
    )

    assert len(results) == 2

    # Test 3: Filter by minimum score
    results = MetadataFilter.filter_results(
        sample_results,
        min_score=0.030
    )

    assert len(results) == 1

    # Test 4: Combine multiple filters
    results = MetadataFilter.filter_results(
        sample_results,
        allowed_sources=["machine_learning.txt"],
        metadata_filters={"chunk_id": 0},
        min_score=0.030
    )

    assert len(results) == 1

    # Test 5: Ranking
    ranked = MetadataFilter.rank_results(
        sample_results,
        top_k=2
    )

    assert ranked[0]["rrf_score"] >= ranked[1]["rrf_score"]

    # Test 6: Top-k
    assert len(ranked) == 2

    # Test 7: Empty results
    empty = MetadataFilter.filter_results(
        sample_results,
        allowed_sources=["unknown.txt"]
    )

    assert len(empty) == 0

    print("\nALL MODULE 6 TESTS PASSED!")


if __name__ == "__main__":
    main()

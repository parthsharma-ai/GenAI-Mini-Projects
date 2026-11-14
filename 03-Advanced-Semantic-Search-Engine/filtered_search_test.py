
from src.hybrid_search import HybridSearch
from src.metadata_filter import MetadataFilter


def main():

    # Initialize hybrid search
    search_engine = HybridSearch()

    # Load FAISS and BM25 indexes
    search_engine.load_indexes()

    # Search query
    query = "artificial intelligence and machine learning"

    print("\nUser Query:", query)

    # Retrieve hybrid results
    results = search_engine.search(
        query,
        top_k=10
    )

    print("\nTotal retrieved results:", len(results))

    # Apply source filter
    filtered_results = MetadataFilter.filter_results(
        results,
        allowed_sources=[
            "machine_learning.txt"
        ]
    )

    # Rank filtered results
    final_results = MetadataFilter.rank_results(
        filtered_results,
        top_k=3
    )

    print("\n========== FILTERED SEARCH RESULTS ==========")

    if not final_results:
        print("No matching results found.")

    for rank, result in enumerate(final_results, start=1):

        print(f"\nRank: {rank}")
        print(f"Source: {result['metadata']['source']}")
        print(f"Chunk ID: {result['metadata']['chunk_id']}")
        print(f"RRF Score: {result['rrf_score']:.6f}")
        print(f"Text: {result['text']}")

    print("\nMetadata filtering completed successfully!")


if __name__ == "__main__":
    main()


from src.hybrid_search import HybridSearch
from src.metadata_filter import MetadataFilter
from src.reranker import CrossEncoderReranker


def main():

    # Step 1: Initialize hybrid search
    search_engine = HybridSearch()

    # Step 2: Load FAISS and BM25 indexes
    search_engine.load_indexes()

    # Step 3: Initialize Cross-Encoder
    reranker = CrossEncoderReranker()

    # Step 4: User query
    query = "How do computers learn from data?"

    print("\nUser Query:", query)

    # Step 5: Retrieve more candidates than final results
    candidates = search_engine.search(
        query,
        top_k=10
    )

    print("\nInitial candidates:", len(candidates))

    # Step 6: Apply metadata filtering
    filtered_candidates = MetadataFilter.filter_results(
        candidates,
        allowed_sources=None
    )

    print(
        "Candidates after filtering:",
        len(filtered_candidates)
    )

    # Step 7: Rerank candidates
    final_results = reranker.rerank(
        query,
        filtered_candidates,
        top_k=3
    )

    # Step 8: Display final results
    reranker.display_results(final_results)

    print("\nReranked search completed successfully!")


if __name__ == "__main__":
    main()

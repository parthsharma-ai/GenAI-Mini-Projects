
from src.hybrid_search import HybridSearch


def main():

    # Initialize hybrid search
    search_engine = HybridSearch()

    # Load FAISS and BM25 indexes
    search_engine.load_indexes()

    # User query
    query = "How do computers learn from data?"

    print("\nUser Query:", query)

    # Perform hybrid search
    results = search_engine.search(
        query,
        top_k=3
    )

    # Display combined results
    search_engine.display_results(results)

    print("\nHybrid search completed successfully!")


if __name__ == "__main__":
    main()

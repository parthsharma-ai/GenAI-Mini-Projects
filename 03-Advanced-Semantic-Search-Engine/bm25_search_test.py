
import json

from src.bm25_search import BM25Search


def main():

    # Load document chunks created in Module 1
    with open(
        "outputs/chunk_metadata.json",
        "r",
        encoding="utf-8"
    ) as file:

        chunks = json.load(file)

    print("Loaded chunks:", len(chunks))

    # Initialize BM25
    search_engine = BM25Search()

    # Build keyword search index
    search_engine.build_index(chunks)

    # Test query
    query = "artificial intelligence machine learning"

    print("\nUser Query:", query)

    # Search
    results = search_engine.search(
        query,
        top_k=3
    )

    # Display results
    search_engine.display_results(results)

    print("\nBM25 search completed successfully!")


if __name__ == "__main__":
    main()

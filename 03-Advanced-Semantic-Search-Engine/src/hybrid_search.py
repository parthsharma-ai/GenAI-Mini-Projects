
from src.embedding_manager import EmbeddingManager
from src.vector_store import FaissVectorStore
from src.bm25_search import BM25Search


class HybridSearch:

    def __init__(self, rrf_constant=60):

        self.embedding_manager = EmbeddingManager()

        self.vector_store = FaissVectorStore(
            dimension=384
        )

        self.bm25_search = BM25Search()

        self.rrf_constant = rrf_constant

        self.chunks = []

    def load_indexes(self):

        print("\nLoading search indexes...")

        # Load saved document chunks
        self.chunks = EmbeddingManager.load_embeddings()[1]

        # Load FAISS index
        self.vector_store.load_index()

        # Build BM25 index
        self.bm25_search.build_index(self.chunks)

        print("\nHybrid search is ready!")

    @staticmethod
    def get_chunk_key(result):

        metadata = result["metadata"]

        return (
            metadata["source"],
            metadata["chunk_id"]
        )

    def reciprocal_rank_fusion(
        self,
        faiss_results,
        bm25_results
    ):

        combined = {}

        rankings = [
            faiss_results,
            bm25_results
        ]

        for ranking in rankings:

            for rank, result in enumerate(ranking, start=1):

                key = self.get_chunk_key(result)

                if key not in combined:

                    combined[key] = {
                        "text": result["text"],
                        "metadata": result["metadata"],
                        "rrf_score": 0.0,
                        "faiss_score": None,
                        "bm25_score": None
                    }

                combined[key]["rrf_score"] += (
                    1 / (self.rrf_constant + rank)
                )

                # Preserve original scores for inspection
                if ranking is faiss_results:
                    combined[key]["faiss_score"] = result["score"]

                else:
                    combined[key]["bm25_score"] = result["score"]

        final_results = sorted(
            combined.values(),
            key=lambda item: item["rrf_score"],
            reverse=True
        )

        return final_results

    def search(self, query, top_k=3):

        if not query.strip():
            raise ValueError("Search query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        # Generate query embedding
        query_embedding = self.embedding_manager.model.encode(
            query,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        # Retrieve candidates from both search systems
        candidate_k = min(
            len(self.chunks),
            max(top_k * 2, top_k)
        )

        faiss_results = self.vector_store.search(
            query_embedding,
            top_k=candidate_k
        )

        bm25_results = self.bm25_search.search(
            query,
            top_k=candidate_k
        )

        # Combine rankings
        combined_results = self.reciprocal_rank_fusion(
            faiss_results,
            bm25_results
        )

        return combined_results[:top_k]

    def display_results(self, results):

        print("\n========== HYBRID SEARCH RESULTS ==========")

        if not results:
            print("No results found.")
            return

        for rank, result in enumerate(results, start=1):

            print(f"\nRank: {rank}")

            print(
                f"RRF Score: {result['rrf_score']:.6f}"
            )

            print(
                f"FAISS Score: {result['faiss_score']}"
            )

            print(
                f"BM25 Score: {result['bm25_score']}"
            )

            print(
                f"Source: {result['metadata']['source']}"
            )

            print(f"Text: {result['text']}")


if __name__ == "__main__":

    print("Hybrid Search module ready.")


from sentence_transformers import CrossEncoder


class CrossEncoderReranker:

    def __init__(
        self,
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"
    ):

        print("Loading Cross-Encoder model...")

        self.model = CrossEncoder(model_name)

        print("Cross-Encoder loaded successfully!")

    def rerank(self, query, results, top_k=3):

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        if not results:
            return []

        # Prepare query-document pairs
        pairs = [
            (query, result["text"])
            for result in results
        ]

        print(
            f"\nReranking {len(pairs)} candidate documents..."
        )

        # Calculate relevance scores
        scores = self.model.predict(pairs)

        # Attach Cross-Encoder scores
        reranked_results = []

        for result, score in zip(results, scores):

            updated_result = result.copy()

            updated_result["cross_encoder_score"] = float(score)

            reranked_results.append(updated_result)

        # Sort by Cross-Encoder relevance
        reranked_results.sort(
            key=lambda item: item["cross_encoder_score"],
            reverse=True
        )

        return reranked_results[:top_k]

    @staticmethod
    def display_results(results):

        print("\n========== RERANKED RESULTS ==========")

        if not results:
            print("No results found.")
            return

        for rank, result in enumerate(results, start=1):

            print(f"\nRank: {rank}")

            print(
                "Cross-Encoder Score:",
                round(result["cross_encoder_score"], 4)
            )

            print(
                "Original RRF Score:",
                round(result["rrf_score"], 6)
            )

            print(
                "Source:",
                result["metadata"]["source"]
            )

            print("Text:", result["text"])


if __name__ == "__main__":

    print("Cross-Encoder Reranker module ready.")

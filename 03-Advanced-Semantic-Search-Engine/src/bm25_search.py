
import re
from rank_bm25 import BM25Okapi


class BM25Search:

    def __init__(self):
        self.bm25 = None
        self.chunks = []
        self.tokenized_corpus = []

    @staticmethod
    def tokenize(text):
        """Convert text into lowercase word tokens."""
        return re.findall(r"\b\w+\b", text.lower())

    def build_index(self, chunks):

        if not chunks:
            raise ValueError("No document chunks provided.")

        self.chunks = chunks

        self.tokenized_corpus = [
            self.tokenize(chunk["text"])
            for chunk in chunks
        ]

        if any(not tokens for tokens in self.tokenized_corpus):
            raise ValueError("A document chunk contains no searchable words.")

        self.bm25 = BM25Okapi(self.tokenized_corpus)

        print("\nBM25 index created successfully!")
        print("Total indexed chunks:", len(self.chunks))

    def search(self, query, top_k=3):

        if self.bm25 is None:
            raise ValueError("Build the BM25 index first.")

        if not query.strip():
            raise ValueError("Search query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        query_tokens = self.tokenize(query)

        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )

        results = []

        for idx in ranked_indices[:top_k]:

            results.append({
                "score": float(scores[idx]),
                "text": self.chunks[idx]["text"],
                "metadata": self.chunks[idx]["metadata"]
            })

        return results

    def display_results(self, results):

        print("\n========== BM25 SEARCH RESULTS ==========")

        if not results:
            print("No results found.")
            return

        for rank, result in enumerate(results, start=1):

            print(f"\nRank: {rank}")
            print(f"BM25 Score: {result['score']:.4f}")
            print(f"Source: {result['metadata']['source']}")
            print(f"Text: {result['text']}")


if __name__ == "__main__":
    print("BM25 Search module ready.")

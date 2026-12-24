
import re
from rank_bm25 import BM25Okapi


class BM25Retriever:
    """Keyword-based document retrieval using BM25."""

    def __init__(self, documents=None, k1=1.5, b=0.75):
        if documents is None:
            documents = []

        if not isinstance(documents, list):
            raise ValueError("Documents must be a list.")

        if (
            not isinstance(k1, (int, float))
            or isinstance(k1, bool)
            or k1 <= 0
        ):
            raise ValueError("k1 must be a positive number.")

        if (
            not isinstance(b, (int, float))
            or isinstance(b, bool)
            or not 0 <= b <= 1
        ):
            raise ValueError("b must be between 0 and 1.")

        self.k1 = k1
        self.b = b
        self.documents = []
        self.tokenized_documents = []
        self.bm25 = None

        if documents:
            self.fit(documents)

    @staticmethod
    def tokenize(text):
        """Convert text into lowercase word tokens."""
        if not isinstance(text, str):
            raise ValueError("Text must be a string.")

        return re.findall(r"\b\w+\b", text.lower())

    def fit(self, documents):
        """Build the BM25 index from document chunks."""
        if not isinstance(documents, list):
            raise ValueError("Documents must be a list.")

        valid_documents = []
        tokenized_documents = []

        for document in documents:
            if not isinstance(document, dict):
                raise ValueError("Every document must be a dictionary.")

            content = document.get("content")

            if not isinstance(content, str):
                raise ValueError("Document content must be a string.")

            if not content.strip():
                continue

            tokens = self.tokenize(content)

            if not tokens:
                continue

            valid_documents.append(document.copy())
            tokenized_documents.append(tokens)

        self.documents = valid_documents
        self.tokenized_documents = tokenized_documents

        if self.tokenized_documents:
            self.bm25 = BM25Okapi(
                self.tokenized_documents,
                k1=self.k1,
                b=self.b
            )
        else:
            self.bm25 = None

        return self

    def retrieve(self, query, top_k=5):
        """Retrieve the most relevant documents for a query."""
        if not isinstance(query, str):
            raise ValueError("Query must be a string.")

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k < 1
        ):
            raise ValueError("top_k must be a positive integer.")

        query_tokens = self.tokenize(query)

        if not query_tokens or self.bm25 is None:
            return []

        scores = self.bm25.get_scores(query_tokens)
        query_terms = set(query_tokens)

        ranked_indices = [
            index
            for index, tokens in enumerate(self.tokenized_documents)
            if query_terms.intersection(tokens)
        ]

        ranked_indices.sort(
            key=lambda index: scores[index],
            reverse=True
        )

        results = []

        for index in ranked_indices[:top_k]:
            document = self.documents[index].copy()
            document["score"] = float(scores[index])
            results.append(document)

        return results

    def get_document_count(self):
        """Return the number of indexed documents."""
        return len(self.documents)

    def clear(self):
        """Clear the current BM25 index."""
        self.documents = []
        self.tokenized_documents = []
        self.bm25 = None

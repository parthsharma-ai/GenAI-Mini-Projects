
import numpy as np
from sentence_transformers import SentenceTransformer


class SemanticRetriever:
    """Perform semantic search using Sentence Transformer embeddings."""

    def __init__(
        self,
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model=None
    ):
        if model is None:
            if not isinstance(model_name, str) or not model_name.strip():
                raise ValueError("Model name must be a non-empty string.")
            self.model = SentenceTransformer(model_name)
        else:
            if not callable(getattr(model, "encode", None)):
                raise ValueError("Model must provide encode().")
            self.model = model

        self.model_name = model_name
        self.documents = []
        self.embeddings = None

    def generate_query_embedding(self, query):
        """Generate an embedding for a search query."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        embedding = self.model.encode(
            [query.strip()],
            convert_to_numpy=True
        )

        embedding = np.asarray(embedding, dtype=np.float32)

        if embedding.ndim != 2 or embedding.shape[0] != 1:
            raise ValueError("Model returned an invalid query embedding.")

        if not np.all(np.isfinite(embedding)):
            raise ValueError("Query embedding contains invalid values.")

        return embedding[0]

    def fit(self, documents):
        """Create embeddings for a list of document chunks."""
        if not isinstance(documents, list):
            raise ValueError("Documents must be a list.")

        valid_documents = []

        for document in documents:
            if not isinstance(document, dict):
                raise ValueError("Every document must be a dictionary.")

            content = document.get("content")

            if not isinstance(content, str):
                raise ValueError("Document content must be a string.")

            if content.strip():
                valid_documents.append(document.copy())

        self.documents = valid_documents

        if not self.documents:
            self.embeddings = None
            return self

        contents = [
            document["content"]
            for document in self.documents
        ]

        embeddings = self.model.encode(
            contents,
            convert_to_numpy=True,
            show_progress_bar=False
        )

        embeddings = np.asarray(embeddings, dtype=np.float32)

        if embeddings.ndim != 2:
            raise ValueError("Model returned invalid document embeddings.")

        if embeddings.shape[0] != len(self.documents):
            raise ValueError("Embedding count does not match document count.")

        if not np.all(np.isfinite(embeddings)):
            raise ValueError("Document embeddings contain invalid values.")

        self.embeddings = embeddings
        return self

    def add_documents(self, documents):
        """Add documents to the existing semantic index."""
        if not isinstance(documents, list):
            raise ValueError("Documents must be a list.")

        combined = self.documents + documents
        return self.fit(combined)

    def search_by_embedding(self, embedding, top_k=5):
        """Search indexed documents using a supplied embedding."""
        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k < 1
        ):
            raise ValueError("top_k must be a positive integer.")

        if self.embeddings is None or not self.documents:
            return []

        query_vector = np.asarray(embedding, dtype=np.float32)

        if query_vector.ndim != 1:
            raise ValueError("Query embedding must be one-dimensional.")

        if query_vector.shape[0] != self.embeddings.shape[1]:
            raise ValueError("Query embedding dimension does not match index.")

        if not np.all(np.isfinite(query_vector)):
            raise ValueError("Query embedding contains invalid values.")

        query_norm = np.linalg.norm(query_vector)

        if query_norm == 0:
            raise ValueError("Query embedding cannot be a zero vector.")

        document_norms = np.linalg.norm(
            self.embeddings,
            axis=1
        )

        denominator = document_norms * query_norm

        scores = np.divide(
            self.embeddings @ query_vector,
            denominator,
            out=np.zeros_like(document_norms),
            where=denominator != 0
        )

        ranked_indices = np.argsort(scores)[::-1][:top_k]

        results = []

        for index in ranked_indices:
            result = self.documents[int(index)].copy()
            result["score"] = float(scores[index])
            results.append(result)

        return results

    def retrieve(self, query, top_k=5):
        """Generate a query embedding and retrieve relevant documents."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k < 1
        ):
            raise ValueError("top_k must be a positive integer.")

        embedding = self.generate_query_embedding(query)

        return self.search_by_embedding(
            embedding,
            top_k=top_k
        )

    def get_document_count(self):
        return len(self.documents)

    def clear(self):
        self.documents = []
        self.embeddings = None

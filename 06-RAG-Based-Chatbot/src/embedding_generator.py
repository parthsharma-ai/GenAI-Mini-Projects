
import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingGenerator:
    """Generate normalized text embeddings using Sentence Transformers."""

    def __init__(
        self,
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        batch_size=32,
        device=None,
    ):
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")

        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device
        self.model = None

    def load_model(self):
        """Load the embedding model only when required."""
        if self.model is None:
            self.model = SentenceTransformer(
                self.model_name,
                device=self.device,
            )

        return self.model

    def generate_embeddings(self, texts):
        """Generate normalized embeddings for a list of texts."""
        if not isinstance(texts, list):
            raise TypeError("texts must be a list")

        if not texts:
            return []

        if not all(isinstance(text, str) for text in texts):
            raise TypeError("All texts must be strings")

        if not all(text.strip() for text in texts):
            raise ValueError("Texts cannot contain empty strings")

        model = self.load_model()

        embeddings = model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        embeddings = np.asarray(embeddings, dtype=np.float32)

        if embeddings.ndim != 2 or embeddings.shape[0] != len(texts):
            raise ValueError("Model returned an invalid embedding shape")

        if not np.all(np.isfinite(embeddings)):
            raise ValueError("Embeddings contain non-finite values")

        return embeddings.tolist()

    def generate_query_embedding(self, query):
        """Generate an embedding for a single search query."""
        if not isinstance(query, str):
            raise TypeError("query must be a string")

        if not query.strip():
            raise ValueError("Query cannot be empty")

        return self.generate_embeddings([query])[0]

    def generate_document_embeddings(self, documents):
        """Generate embeddings while preserving chunk metadata."""
        if not isinstance(documents, list):
            raise TypeError("documents must be a list")

        if not documents:
            return []

        texts = []

        for document in documents:
            if not isinstance(document, dict):
                raise TypeError("Each document must be a dictionary")

            if "content" not in document:
                raise ValueError("Document must contain content")

            content = document["content"]

            if not isinstance(content, str):
                raise TypeError("Document content must be a string")

            if not content.strip():
                raise ValueError("Document content cannot be empty")

            metadata = document.get("metadata", {})

            if not isinstance(metadata, dict):
                raise TypeError("Document metadata must be a dictionary")

            texts.append(content)

        embeddings = self.generate_embeddings(texts)

        results = []

        for document, embedding in zip(documents, embeddings):
            results.append({
                "content": document["content"],
                "metadata": document.get("metadata", {}).copy(),
                "embedding": embedding,
            })

        return results

    def get_embedding_dimension(self):
        """Return the embedding dimension of the loaded model."""
        model = self.load_model()
        return model.get_sentence_embedding_dimension()

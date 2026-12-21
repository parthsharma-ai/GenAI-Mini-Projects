
class EmbeddingGenerator:

    def __init__(
        self,
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        batch_size=32,
        device=None
    ):

        if not isinstance(batch_size, int) or isinstance(batch_size, bool):
            raise TypeError("batch_size must be an integer")

        if batch_size <= 0:
            raise ValueError("batch_size must be greater than 0")

        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device
        self.model = None

    def load_model(self):

        if self.model is None:

            from sentence_transformers import SentenceTransformer

            if self.device:

                self.model = SentenceTransformer(
                    self.model_name,
                    device=self.device
                )

            else:

                self.model = SentenceTransformer(
                    self.model_name
                )

        return self.model

    def generate_embeddings(self, texts):

        if not isinstance(texts, list):
            raise TypeError("texts must be a list of strings")

        if not texts:
            return []

        if any(not isinstance(text, str) for text in texts):
            raise TypeError("Every item must be a string")

        if any(not text.strip() for text in texts):
            raise ValueError("Texts cannot be empty")

        model = self.load_model()

        embeddings = model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        return embeddings.tolist()

    def generate_document_embeddings(self, documents):

        if not isinstance(documents, list):
            raise TypeError("documents must be a list")

        if not documents:
            return []

        texts = []

        for document in documents:

            if not isinstance(document, dict):
                raise TypeError(
                    "Each document must be a dictionary"
                )

            content = document.get("content")

            if not isinstance(content, str):
                raise TypeError(
                    "Document content must be a string"
                )

            if not content.strip():
                raise ValueError(
                    "Document content cannot be empty"
                )

            metadata = document.get("metadata", {})

            if not isinstance(metadata, dict):
                raise TypeError(
                    "Document metadata must be a dictionary"
                )

            texts.append(content)

        embeddings = self.generate_embeddings(texts)

        results = []

        for document, embedding in zip(documents, embeddings):

            results.append({
                "content": document["content"],
                "metadata": document.get("metadata", {}).copy(),
                "embedding": embedding
            })

        return results

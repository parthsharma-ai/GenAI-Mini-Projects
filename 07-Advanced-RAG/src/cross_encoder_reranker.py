
from sentence_transformers import CrossEncoder


class CrossEncoderReranker:
    """Rerank retrieved documents using a Cross-Encoder model."""

    def __init__(
        self,
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
        model=None
    ):
        if model is None:
            if not isinstance(model_name, str) or not model_name.strip():
                raise ValueError("Model name must be a non-empty string.")

            self.model = CrossEncoder(model_name)
        else:
            if not callable(getattr(model, "predict", None)):
                raise ValueError("Model must provide predict().")

            self.model = model

        self.model_name = model_name

    def rerank(self, query, documents, top_k=None):
        """Score and rerank documents for a given query."""

        if not isinstance(query, str):
            raise ValueError("Query must be a string.")

        query = query.strip()

        if not query:
            raise ValueError("Query cannot be empty.")

        if not isinstance(documents, list):
            raise ValueError("Documents must be a list.")

        if top_k is not None:
            if (
                not isinstance(top_k, int)
                or isinstance(top_k, bool)
                or top_k < 1
            ):
                raise ValueError("top_k must be a positive integer.")

        if not documents:
            return []

        pairs = []
        valid_documents = []

        for document in documents:
            if not isinstance(document, dict):
                raise ValueError("Every document must be a dictionary.")

            content = document.get("content")

            if not isinstance(content, str):
                raise ValueError("Document content must be a string.")

            if not content.strip():
                continue

            pairs.append((query, content))
            valid_documents.append(document)

        if not valid_documents:
            return []

        scores = self.model.predict(pairs)

        try:
            scores = list(scores)
        except TypeError:
            raise ValueError("Model must return a sequence of scores.")

        if len(scores) != len(valid_documents):
            raise ValueError(
                "Model must return one score per document."
            )

        reranked_documents = []

        for document, score in zip(valid_documents, scores):
            try:
                score = float(score)
            except (TypeError, ValueError):
                raise ValueError("Model returned an invalid relevance score.")

            result = document.copy()
            result["rerank_score"] = score
            reranked_documents.append(result)

        reranked_documents.sort(
            key=lambda item: item["rerank_score"],
            reverse=True
        )

        if top_k is not None:
            reranked_documents = reranked_documents[:top_k]

        return reranked_documents

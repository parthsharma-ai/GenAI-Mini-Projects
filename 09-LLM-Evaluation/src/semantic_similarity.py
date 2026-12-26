
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


class SemanticSimilarityEvaluator:
    """Evaluate semantic similarity using sentence embeddings."""

    def __init__(
        self,
        model_name="all-MiniLM-L6-v2",
        device=None,
        batch_size=32
    ):
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        if device not in ("cpu", "cuda"):
            raise ValueError("device must be 'cpu' or 'cuda'.")

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available.")

        if not isinstance(batch_size, int) or isinstance(batch_size, bool):
            raise ValueError("batch_size must be a positive integer.")

        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")

        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.model = None

    def load_model(self):
        """Load the sentence transformer model."""
        if self.model is None:
            self.model = SentenceTransformer(
                self.model_name,
                device=self.device
            )

        return self.model

    @staticmethod
    def _validate_text(text, field_name="text"):
        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                f"{field_name} must be a non-empty string."
            )

    def encode(self, texts):
        """Generate sentence embeddings."""
        if not isinstance(texts, list) or not texts:
            raise ValueError("Texts must be a non-empty list.")

        for text in texts:
            self._validate_text(text)

        model = self.load_model()

        embeddings = model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        return np.asarray(embeddings)

    def evaluate(self, reference, response):
        """Calculate semantic similarity for one pair."""
        self._validate_text(reference, "Reference")
        self._validate_text(response, "Response")

        embeddings = self.encode([reference, response])

        similarity = cosine_similarity(
            embeddings[0:1],
            embeddings[1:2]
        )[0][0]

        return {
            "semantic_similarity": float(similarity)
        }

    def evaluate_batch(self, references, responses):
        """Evaluate multiple reference-response pairs."""
        if not isinstance(references, list):
            raise ValueError("References must be a list.")

        if not isinstance(responses, list):
            raise ValueError("Responses must be a list.")

        if len(references) != len(responses):
            raise ValueError(
                "References and responses must have equal lengths."
            )

        if not references:
            raise ValueError("At least one pair is required.")

        combined = references + responses
        embeddings = self.encode(combined)

        count = len(references)
        results = []

        for index in range(count):
            similarity = cosine_similarity(
                embeddings[index:index + 1],
                embeddings[count + index:count + index + 1]
            )[0][0]

            results.append({
                "semantic_similarity": float(similarity)
            })

        return results

    def evaluate_multiple_references(self, references, response):
        """Compare a response with multiple reference answers."""
        if not isinstance(references, list) or not references:
            raise ValueError("At least one reference is required.")

        self._validate_text(response, "Response")

        embeddings = self.encode(references + [response])
        response_embedding = embeddings[-1:]

        similarities = cosine_similarity(
            embeddings[:-1],
            response_embedding
        ).flatten()

        return {
            "similarities": similarities.tolist(),
            "maximum_similarity": float(np.max(similarities)),
            "average_similarity": float(np.mean(similarities))
        }

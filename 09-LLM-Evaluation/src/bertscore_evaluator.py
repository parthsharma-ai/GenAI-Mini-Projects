
import torch
from bert_score import score


class BERTScoreEvaluator:
    """Evaluate generated responses using BERTScore."""

    def __init__(
        self,
        model_type="distilbert-base-uncased",
        device="cuda" if torch.cuda.is_available() else "cpu",
        batch_size=8,
        num_layers=None
    ):
        if not isinstance(model_type, str) or not model_type.strip():
            raise ValueError("model_type must be a non-empty string.")

        if device not in ("cpu", "cuda"):
            raise ValueError("device must be 'cpu' or 'cuda'.")

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available.")

        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        self.model_type = model_type
        self.device = device
        self.batch_size = batch_size
        self.num_layers = num_layers

    def evaluate_batch(self, references, responses):
        if not isinstance(references, list) or not isinstance(responses, list):
            raise ValueError("References and responses must be lists.")

        if len(references) != len(responses):
            raise ValueError(
                "References and responses must have equal lengths."
            )

        if not references:
            raise ValueError("At least one reference-response pair is required.")

        if any(not isinstance(x, str) or not x.strip() for x in references):
            raise ValueError("References must contain non-empty strings.")

        if any(not isinstance(x, str) or not x.strip() for x in responses):
            raise ValueError("Responses must contain non-empty strings.")

        precision, recall, f1 = score(
            cands=responses,
            refs=references,
            model_type=self.model_type,
            num_layers=self.num_layers,
            batch_size=self.batch_size,
            device=self.device,
            verbose=False
        )

        return [
            {
                "precision": float(p),
                "recall": float(r),
                "f1": float(f)
            }
            for p, r, f in zip(precision, recall, f1)
        ]

    def evaluate(self, reference, response):
        results = self.evaluate_batch(
            [reference],
            [response]
        )

        return results[0]

    def evaluate_multiple_references(self, references, response):
        if not isinstance(references, list) or not references:
            raise ValueError("At least one reference is required.")

        if any(not isinstance(ref, str) or not ref.strip() for ref in references):
            raise ValueError("References must contain non-empty strings.")

        if not isinstance(response, str) or not response.strip():
            raise ValueError("Response must be a non-empty string.")

        results = self.evaluate_batch(
            [references[0]],
            [response]
        )

        return results[0]

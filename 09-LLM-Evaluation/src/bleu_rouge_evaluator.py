
import re

import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer


class BleuRougeEvaluator:
    """Evaluate generated text using BLEU and ROUGE metrics."""

    def __init__(self):
        self.smoothing = SmoothingFunction().method1

        self.rouge = rouge_scorer.RougeScorer(
            ["rouge1", "rouge2", "rougeL"],
            use_stemmer=True
        )

    @staticmethod
    def tokenize(text):
        if not isinstance(text, str):
            raise ValueError("Text must be a string.")

        return re.findall(r"\b\w+\b", text.lower())

    def bleu_score(self, reference, response):
        reference_tokens = self.tokenize(reference)
        response_tokens = self.tokenize(response)

        if not reference_tokens or not response_tokens:
            return 0.0

        return float(
            sentence_bleu(
                [reference_tokens],
                response_tokens,
                weights=(0.25, 0.25, 0.25, 0.25),
                smoothing_function=self.smoothing
            )
        )

    def bleu_scores(self, reference, response):
        reference_tokens = self.tokenize(reference)
        response_tokens = self.tokenize(response)

        if not reference_tokens or not response_tokens:
            return {
                "bleu": 0.0,
                "bleu_1": 0.0,
                "bleu_2": 0.0,
                "bleu_3": 0.0,
                "bleu_4": 0.0
            }

        results = {}

        for n in range(1, 5):
            weights = tuple(
                1 / n if i < n else 0
                for i in range(4)
            )

            results[f"bleu_{n}"] = float(
                sentence_bleu(
                    [reference_tokens],
                    response_tokens,
                    weights=weights,
                    smoothing_function=self.smoothing
                )
            )

        results["bleu"] = results["bleu_4"]

        return results

    def rouge_scores(self, reference, response):
        self.tokenize(reference)
        self.tokenize(response)

        if not reference.strip() or not response.strip():
            return {
                "rouge1": {"precision": 0.0, "recall": 0.0, "f1": 0.0},
                "rouge2": {"precision": 0.0, "recall": 0.0, "f1": 0.0},
                "rougeL": {"precision": 0.0, "recall": 0.0, "f1": 0.0}
            }

        scores = self.rouge.score(reference, response)

        return {
            name: {
                "precision": float(score.precision),
                "recall": float(score.recall),
                "f1": float(score.fmeasure)
            }
            for name, score in scores.items()
        }

    def evaluate(self, reference, response):
        return {
            **self.bleu_scores(reference, response),
            "rouge": self.rouge_scores(reference, response)
        }

    def evaluate_batch(self, references, responses):
        if len(references) != len(responses):
            raise ValueError(
                "References and responses must have equal lengths."
            )

        return [
            self.evaluate(ref, res)
            for ref, res in zip(references, responses)
        ]

    def evaluate_multiple_references(self, references, response):
        if not isinstance(references, list) or not references:
            raise ValueError("At least one reference is required.")

        reference_tokens = [
            self.tokenize(ref)
            for ref in references
            if isinstance(ref, str) and self.tokenize(ref)
        ]

        response_tokens = self.tokenize(response)

        if not reference_tokens or not response_tokens:
            return 0.0

        return float(
            sentence_bleu(
                reference_tokens,
                response_tokens,
                smoothing_function=self.smoothing
            )
        )


import re
from typing import List, Dict, Any


class FaithfulnessEvaluator:
    """Evaluate response support using lexical overlap and entity conflicts."""

    DEFAULT_THRESHOLD = 0.5

    STOP_WORDS = {
        "a", "an", "the", "is", "are", "was", "were", "be",
        "been", "being", "to", "of", "in", "on", "at", "for",
        "and", "or", "but", "with", "by", "from", "as", "it",
        "its", "this", "that", "these", "those", "he", "she",
        "they", "them", "his", "her", "their", "we", "you",
        "i", "my", "our", "your", "has", "have", "had", "do",
        "does", "did", "will", "would", "can", "could", "may",
        "might", "should", "must"
    }

    def __init__(self, threshold: float = DEFAULT_THRESHOLD):
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not 0 < threshold <= 1
        ):
            raise ValueError(
                "threshold must be greater than 0 and at most 1."
            )

        self.threshold = float(threshold)

    @staticmethod
    def _validate_text(value: str, field_name: str) -> None:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"{field_name} must be a non-empty string."
            )

    @classmethod
    def _tokenize(cls, text: str) -> List[str]:
        words = re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())
        return [
            word for word in words
            if word not in cls.STOP_WORDS
        ]

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        sentences = re.split(
            r"(?<=[.!?])\s+|\n+",
            text.strip()
        )
        return [
            sentence.strip()
            for sentence in sentences
            if sentence.strip()
        ]

    @staticmethod
    def _extract_numbers(text: str) -> set:
        return set(re.findall(r"\b\d+(?:\.\d+)?\b", text.lower()))

    def _sentence_support(
        self,
        sentence: str,
        context: str,
        context_tokens: set
    ) -> Dict[str, Any]:

        sentence_tokens = set(self._tokenize(sentence))

        if not sentence_tokens:
            return {
                "sentence": sentence,
                "support_score": 0.0,
                "supported": False
            }

        matched_tokens = sentence_tokens.intersection(context_tokens)

        score = len(matched_tokens) / len(sentence_tokens)

        # Penalize conflicting named values, such as Paris vs Tokyo.
        sentence_numbers = self._extract_numbers(sentence)
        context_numbers = self._extract_numbers(context)

        if sentence_numbers and not sentence_numbers.issubset(context_numbers):
            score = 0.0

        # Detect a changed location following "located in".
        location_pattern = r"\b(?:located|situated)\s+in\s+([a-z]+)"
        sentence_locations = set(
            re.findall(location_pattern, sentence.lower())
        )
        context_locations = set(
            re.findall(location_pattern, context.lower())
        )

        if sentence_locations and not sentence_locations.issubset(context_locations):
            score = 0.0

        score = round(score, 4)

        return {
            "sentence": sentence,
            "support_score": score,
            "supported": score >= self.threshold
        }

    def evaluate(
        self,
        context: str,
        response: str
    ) -> Dict[str, Any]:

        self._validate_text(context, "Context")
        self._validate_text(response, "Response")

        context_tokens = set(self._tokenize(context))

        if not context_tokens:
            raise ValueError(
                "Context must contain meaningful words."
            )

        sentences = self._split_sentences(response)

        if not sentences:
            raise ValueError(
                "Response does not contain evaluable sentences."
            )

        sentence_results = [
            self._sentence_support(
                sentence,
                context,
                context_tokens
            )
            for sentence in sentences
        ]

        supported = [
            item["sentence"]
            for item in sentence_results
            if item["supported"]
        ]

        unsupported = [
            item["sentence"]
            for item in sentence_results
            if not item["supported"]
        ]

        total = len(sentence_results)

        faithfulness_score = len(supported) / total
        hallucination_score = len(unsupported) / total

        return {
            "total_sentences": total,
            "supported_sentences": supported,
            "unsupported_sentences": unsupported,
            "sentence_results": sentence_results,
            "faithfulness_score": round(faithfulness_score, 4),
            "hallucination_score": round(hallucination_score, 4),
            "hallucination_detected": len(unsupported) > 0
        }

    def evaluate_batch(
        self,
        contexts: List[str],
        responses: List[str]
    ) -> List[Dict[str, Any]]:

        if not isinstance(contexts, (list, tuple)):
            raise ValueError("Contexts must be a list or tuple.")

        if not isinstance(responses, (list, tuple)):
            raise ValueError("Responses must be a list or tuple.")

        if len(contexts) != len(responses):
            raise ValueError(
                "Contexts and responses must have equal lengths."
            )

        if not contexts:
            raise ValueError(
                "At least one evaluation record is required."
            )

        return [
            self.evaluate(context, response)
            for context, response in zip(contexts, responses)
        ]

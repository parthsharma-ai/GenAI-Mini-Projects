
import re
from collections import Counter
from difflib import SequenceMatcher

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class TextSimilarity:
    """Calculate different text similarity metrics."""

    @staticmethod
    def clean_text(text):
        if not isinstance(text, str):
            raise ValueError("Text must be a string.")

        text = text.lower().strip()
        text = re.sub(r"[^\w\s]", "", text)
        return " ".join(text.split())

    def exact_match(self, reference, response):
        return int(
            self.clean_text(reference) ==
            self.clean_text(response)
        )

    def jaccard_similarity(self, reference, response):
        ref_words = set(self.clean_text(reference).split())
        res_words = set(self.clean_text(response).split())

        if not ref_words and not res_words:
            return 1.0

        union = ref_words | res_words

        if not union:
            return 0.0

        return len(ref_words & res_words) / len(union)

    def word_overlap(self, reference, response):
        ref_words = self.clean_text(reference).split()
        res_words = self.clean_text(response).split()

        if not ref_words:
            return 0.0

        common = sum(
            (Counter(ref_words) & Counter(res_words)).values()
        )

        return common / len(ref_words)

    def cosine_similarity_score(self, reference, response):
        ref = self.clean_text(reference)
        res = self.clean_text(response)

        if not ref or not res:
            return 0.0

        vectorizer = TfidfVectorizer()

        try:
            vectors = vectorizer.fit_transform([ref, res])
            return float(
                cosine_similarity(vectors[0:1], vectors[1:2])[0][0]
            )
        except ValueError:
            return 0.0

    def character_similarity(self, reference, response):
        ref = self.clean_text(reference)
        res = self.clean_text(response)

        return SequenceMatcher(None, ref, res).ratio()

    def evaluate(self, reference, response):
        return {
            "exact_match": self.exact_match(reference, response),
            "jaccard_similarity": self.jaccard_similarity(
                reference, response
            ),
            "word_overlap": self.word_overlap(reference, response),
            "cosine_similarity": self.cosine_similarity_score(
                reference, response
            ),
            "character_similarity": self.character_similarity(
                reference, response
            )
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

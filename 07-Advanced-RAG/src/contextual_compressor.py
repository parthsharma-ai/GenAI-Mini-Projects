
import re


class ContextualCompressor:
    """Compress retrieved documents by retaining relevant sentences."""

    def __init__(
        self,
        relevance_model=None,
        relevance_threshold=0.5,
        max_sentences=None
    ):
        if not isinstance(
            relevance_threshold, (int, float)
        ) or isinstance(relevance_threshold, bool):
            raise ValueError("Relevance threshold must be numeric.")

        if not 0 <= relevance_threshold <= 1:
            raise ValueError(
                "Relevance threshold must be between 0 and 1."
            )

        if max_sentences is not None:
            if (
                not isinstance(max_sentences, int)
                or isinstance(max_sentences, bool)
                or max_sentences < 1
            ):
                raise ValueError(
                    "max_sentences must be a positive integer."
                )

        if relevance_model is not None and not callable(
            getattr(relevance_model, "score", None)
        ):
            raise ValueError("Relevance model must provide score().")

        self.relevance_model = relevance_model
        self.relevance_threshold = relevance_threshold
        self.max_sentences = max_sentences

    @staticmethod
    def split_sentences(text):
        """Split text into individual sentences."""
        if not isinstance(text, str):
            raise ValueError("Text must be a string.")

        text = text.strip()

        if not text:
            return []

        sentences = re.split(
            r"(?<=[.!?])\s+",
            text
        )

        return [
            sentence.strip()
            for sentence in sentences
            if sentence.strip()
        ]

    @staticmethod
    def _keyword_score(query, sentence):
        """Calculate basic query-term overlap."""
        query_words = set(
            re.findall(r"\b\w+\b", query.lower())
        )

        sentence_words = set(
            re.findall(r"\b\w+\b", sentence.lower())
        )

        if not query_words:
            return 0.0

        return len(
            query_words.intersection(sentence_words)
        ) / len(query_words)

    def _get_scores(self, query, sentences):
        """Get sentence relevance scores."""
        if self.relevance_model is None:
            return [
                self._keyword_score(query, sentence)
                for sentence in sentences
            ]

        scores = self.relevance_model.score(
            query,
            sentences
        )

        try:
            scores = list(scores)
        except TypeError:
            raise ValueError("Relevance model must return a score list.")

        if len(scores) != len(sentences):
            raise ValueError(
                "Relevance model must return one score per sentence."
            )

        validated_scores = []

        for score in scores:
            try:
                score = float(score)
            except (TypeError, ValueError):
                raise ValueError("Invalid relevance score.")

            if not 0 <= score <= 1:
                raise ValueError(
                    "Relevance scores must be between 0 and 1."
                )

            validated_scores.append(score)

        return validated_scores

    def compress_document(self, query, document):
        """Compress one document."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        if not isinstance(document, dict):
            raise ValueError("Document must be a dictionary.")

        content = document.get("content")

        if not isinstance(content, str):
            raise ValueError("Document content must be a string.")

        sentences = self.split_sentences(content)

        if not sentences:
            return None

        scores = self._get_scores(query, sentences)

        relevant = [
            (sentence, score, index)
            for index, (sentence, score) in enumerate(
                zip(sentences, scores)
            )
            if score >= self.relevance_threshold
        ]

        relevant.sort(
            key=lambda item: item[1],
            reverse=True
        )

        if self.max_sentences is not None:
            relevant = relevant[:self.max_sentences]

        # Preserve the original order in the final compressed context.
        relevant.sort(key=lambda item: item[2])

        if not relevant:
            return None

        compressed_content = " ".join(
            sentence for sentence, _, _ in relevant
        )

        result = document.copy()
        result["content"] = compressed_content
        result["compression"] = {
            "original_sentence_count": len(sentences),
            "compressed_sentence_count": len(relevant),
            "original_character_count": len(content),
            "compressed_character_count": len(compressed_content),
            "compression_ratio": (
                len(compressed_content) / len(content)
                if content else 0.0
            ),
            "relevance_scores": [
                score for _, score, _ in relevant
            ]
        }

        return result

    def compress(self, query, documents):
        """Compress multiple retrieved documents."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        if not isinstance(documents, list):
            raise ValueError("Documents must be a list.")

        compressed_documents = []

        for document in documents:
            result = self.compress_document(query, document)

            if result is not None:
                compressed_documents.append(result)

        return compressed_documents

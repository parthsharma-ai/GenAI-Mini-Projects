
class ResponseValidator:
    """Validates generated answers and their document citations."""

    def __init__(self, require_citations=True):
        if not isinstance(require_citations, bool):
            raise TypeError("require_citations must be a boolean")

        self.require_citations = require_citations

    def _validate_answer(self, answer):
        if not isinstance(answer, str):
            raise TypeError("answer must be a string")

        if not answer.strip():
            raise ValueError("answer cannot be empty")

    def _validate_citations(self, citations):
        if not isinstance(citations, list):
            raise TypeError("citations must be a list")

        for citation in citations:
            if not isinstance(citation, dict):
                raise TypeError("Each citation must be a dictionary")

            if "source" not in citation:
                raise ValueError("Each citation must contain a source")

            if not isinstance(citation["source"], str):
                raise TypeError("Citation source must be a string")

            if not citation["source"].strip():
                raise ValueError("Citation source cannot be empty")

    def _validate_documents(self, retrieved_documents):
        if not isinstance(retrieved_documents, list):
            raise TypeError("retrieved_documents must be a list")

        for document in retrieved_documents:
            if not isinstance(document, dict):
                raise TypeError(
                    "Each retrieved document must be a dictionary"
                )

            metadata = document.get("metadata", {})

            if not isinstance(metadata, dict):
                raise TypeError(
                    "Retrieved document metadata must be a dictionary"
                )

    def validate(
        self,
        answer,
        citations,
        retrieved_documents,
    ):
        """Validate an answer against retrieved documents and citations."""

        self._validate_answer(answer)
        self._validate_citations(citations)
        self._validate_documents(retrieved_documents)

        issues = []

        # Extract sources available in retrieved documents.
        retrieved_sources = set()

        for document in retrieved_documents:
            metadata = document.get("metadata", {})
            source = metadata.get("source")

            if isinstance(source, str) and source.strip():
                retrieved_sources.add(source.strip())

        # Check whether retrieval supplied any supporting documents.
        if not retrieved_documents:
            issues.append("No supporting documents were retrieved.")

        # Check whether citations are available.
        if not citations:
            if self.require_citations:
                issues.append("The response has no citations.")

        valid_citations = []
        invalid_citations = []

        for citation in citations:
            source = citation["source"].strip()

            if source in retrieved_sources:
                valid_citations.append(citation)
            else:
                invalid_citations.append(citation)
                issues.append(
                    f"Citation source '{source}' was not found "
                    "in the retrieved documents."
                )

        is_valid = len(issues) == 0

        return {
            "is_valid": is_valid,
            "answer": answer.strip(),
            "issues": issues,
            "valid_citations": valid_citations,
            "invalid_citations": invalid_citations,
            "retrieved_sources": sorted(retrieved_sources),
        }

    def validate_response(self, response):
        """Validate a complete response returned by ChatbotEngine."""

        if not isinstance(response, dict):
            raise TypeError("response must be a dictionary")

        required_fields = [
            "answer",
            "citations",
            "retrieved_documents",
        ]

        for field in required_fields:
            if field not in response:
                raise ValueError(
                    f"Response must contain '{field}'"
                )

        return self.validate(
            answer=response["answer"],
            citations=response["citations"],
            retrieved_documents=response["retrieved_documents"],
        )

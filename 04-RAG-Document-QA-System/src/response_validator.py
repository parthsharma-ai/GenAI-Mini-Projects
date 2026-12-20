
class ResponseValidator:

    def __init__(
        self,
        min_similarity_score=0.35,
        min_relevant_chunks=1
    ):
        if not isinstance(min_similarity_score, (int, float)):
            raise TypeError("min_similarity_score must be a number")

        if not 0 <= min_similarity_score <= 1:
            raise ValueError(
                "min_similarity_score must be between 0 and 1"
            )

        if (
            not isinstance(min_relevant_chunks, int)
            or isinstance(min_relevant_chunks, bool)
            or min_relevant_chunks <= 0
        ):
            raise ValueError(
                "min_relevant_chunks must be a positive integer"
            )

        self.min_similarity_score = min_similarity_score
        self.min_relevant_chunks = min_relevant_chunks

    def validate_retrieval(self, retrieved_documents):
        if not isinstance(retrieved_documents, list):
            raise TypeError("retrieved_documents must be a list")

        relevant_documents = []
        rejected_documents = []

        for document in retrieved_documents:

            if not isinstance(document, dict):
                raise TypeError("Every retrieved document must be a dictionary")

            score = document.get("similarity_score")

            if (
                not isinstance(score, (int, float))
                or isinstance(score, bool)
            ):
                raise ValueError(
                    "Every document must have a numeric similarity_score"
                )

            if not 0 <= score <= 1:
                raise ValueError(
                    "Similarity scores must be between 0 and 1"
                )

            if score >= self.min_similarity_score:
                relevant_documents.append(document)
            else:
                rejected_documents.append(document)

        sufficient_context = (
            len(relevant_documents) >= self.min_relevant_chunks
        )

        return {
            "sufficient_context": sufficient_context,
            "relevant_documents": relevant_documents,
            "rejected_documents": rejected_documents
        }

    def generate_citations(self, relevant_documents):
        if not isinstance(relevant_documents, list):
            raise TypeError("relevant_documents must be a list")

        citations = []
        seen_sources = set()

        for document in relevant_documents:
            if not isinstance(document, dict):
                raise TypeError("Every document must be a dictionary")

            metadata = document.get("metadata", {})

            if not isinstance(metadata, dict):
                raise TypeError("Document metadata must be a dictionary")

            source = metadata.get("source", "Unknown source")
            page_number = metadata.get("page_number")

            source_key = (source, page_number)

            if source_key in seen_sources:
                continue

            seen_sources.add(source_key)

            citation_id = len(citations) + 1

            if page_number is not None:
                reference = f"{source}, page {page_number}"
            else:
                reference = str(source)

            citations.append({
                "citation_id": citation_id,
                "source": source,
                "page_number": page_number,
                "reference": reference
            })

        return citations

    def validate_answer(self, answer, retrieved_documents):
        if not isinstance(answer, str):
            raise TypeError("Answer must be a string")

        if not answer.strip():
            raise ValueError("Answer cannot be empty")

        retrieval_result = self.validate_retrieval(
            retrieved_documents
        )

        relevant_documents = retrieval_result["relevant_documents"]
        rejected_documents = retrieval_result["rejected_documents"]
        sufficient_context = retrieval_result["sufficient_context"]

        citations = self.generate_citations(relevant_documents)

        if sufficient_context:
            grounding_message = (
                "Sufficient relevant context was retrieved. "
                "The answer has supporting document references, "
                "but similarity scores alone cannot prove that "
                "every statement is factually supported."
            )
        else:
            grounding_message = (
                "Insufficient relevant document context was found. "
                "The answer should not be treated as grounded "
                "in the uploaded documents."
            )

        return {
            "answer": answer.strip(),
            "is_grounded": sufficient_context,
            "grounding_message": grounding_message,
            "citations": citations,
            "relevant_documents": relevant_documents,
            "rejected_documents": rejected_documents
        }

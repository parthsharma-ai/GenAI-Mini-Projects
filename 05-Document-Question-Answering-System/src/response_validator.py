
class ResponseValidator:

    def __init__(self, min_similarity=0.35):

        if not isinstance(min_similarity, (int, float)):
            raise TypeError("min_similarity must be numeric")

        if isinstance(min_similarity, bool):
            raise TypeError("min_similarity must be numeric")

        if not 0 <= min_similarity <= 1:
            raise ValueError(
                "min_similarity must be between 0 and 1"
            )

        self.min_similarity = float(min_similarity)

    def validate_retrieval(self, retrieved_documents):

        if not isinstance(retrieved_documents, list):
            raise TypeError(
                "Retrieved documents must be a list"
            )

        relevant_documents = []
        rejected_documents = []

        for document in retrieved_documents:

            if not isinstance(document, dict):
                raise TypeError(
                    "Each document must be a dictionary"
                )

            content = document.get("content", "")
            metadata = document.get("metadata", {})

            if not isinstance(content, str):
                raise TypeError(
                    "Document content must be a string"
                )

            if not isinstance(metadata, dict):
                raise TypeError(
                    "Document metadata must be a dictionary"
                )

            if not content.strip():
                rejected_documents.append(document)
                continue

            similarity = document.get("similarity_score")

            if similarity is None:
                relevant_documents.append(document)
                continue

            if (
                not isinstance(similarity, (int, float))
                or isinstance(similarity, bool)
            ):
                raise TypeError(
                    "Similarity score must be numeric"
                )

            if not 0 <= similarity <= 1:
                rejected_documents.append(document)
                continue

            if similarity >= self.min_similarity:
                relevant_documents.append(document)
            else:
                rejected_documents.append(document)

        return {
            "relevant_documents": relevant_documents,
            "rejected_documents": rejected_documents,
            "sufficient_context": len(relevant_documents) > 0
        }

    def generate_citations(self, documents):

        if not isinstance(documents, list):
            raise TypeError("Documents must be a list")

        citations = []
        seen = set()

        for document in documents:

            if not isinstance(document, dict):
                raise TypeError(
                    "Each document must be a dictionary"
                )

            metadata = document.get("metadata", {})

            if not isinstance(metadata, dict):
                raise TypeError(
                    "Metadata must be a dictionary"
                )

            source = metadata.get("source", "Unknown source")
            page = metadata.get("page_number", "N/A")
            section = metadata.get("section_title", "N/A")
            table_index = metadata.get("table_index")

            citation_key = (
                source,
                page,
                section,
                table_index
            )

            if citation_key in seen:
                continue

            seen.add(citation_key)

            citation = {
                "citation_id": f"C{len(citations) + 1}",
                "source": source,
                "page_number": page,
                "section_title": section
            }

            if table_index is not None:
                citation["table_index"] = table_index

            citations.append(citation)

        return citations

    def validate_response(self, answer, relevant_documents):

        if not isinstance(answer, str):
            raise TypeError("Answer must be a string")

        if not isinstance(relevant_documents, list):
            raise TypeError(
                "Relevant documents must be a list"
            )

        citations = self.generate_citations(
            relevant_documents
        )

        is_grounded = (
            bool(answer.strip())
            and len(relevant_documents) > 0
        )

        return {
            "answer": answer,
            "citations": citations,
            "is_grounded": is_grounded,
            "grounding_message": (
                "Answer generated using retrieved document context."
                if is_grounded
                else "Insufficient document context to support an answer."
            )
        }

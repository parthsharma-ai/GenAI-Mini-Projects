
class AdvancedRetrievalPipeline:
    """Apply metadata filtering and advanced retrieval operations."""

    SUPPORTED_OPERATORS = {
        "$eq", "$ne", "$in", "$nin",
        "$gt", "$gte", "$lt", "$lte", "$exists"
    }

    def __init__(self, retriever, reranker=None, compressor=None):
        if not callable(getattr(retriever, "retrieve", None)):
            raise ValueError("Retriever must provide retrieve().")

        if reranker is not None and not callable(
            getattr(reranker, "rerank", None)
        ):
            raise ValueError("Reranker must provide rerank().")

        if compressor is not None and not callable(
            getattr(compressor, "compress", None)
        ):
            raise ValueError("Compressor must provide compress().")

        self.retriever = retriever
        self.reranker = reranker
        self.compressor = compressor

    @staticmethod
    def _get_metadata(document):
        if not isinstance(document, dict):
            raise ValueError("Every document must be a dictionary.")

        metadata = document.get("metadata", {})

        if not isinstance(metadata, dict):
            raise ValueError("Document metadata must be a dictionary.")

        return metadata

    @classmethod
    def _matches_condition(cls, metadata, field, condition):
        """Check whether metadata satisfies one field condition."""
        if not isinstance(field, str) or not field:
            raise ValueError("Metadata field must be a non-empty string.")

        if not isinstance(condition, dict):
            return metadata.get(field) == condition

        for operator, expected in condition.items():
            if operator not in cls.SUPPORTED_OPERATORS:
                raise ValueError(f"Unsupported operator: {operator}")

            exists = field in metadata
            actual = metadata.get(field)

            if operator == "$exists":
                if not isinstance(expected, bool):
                    raise ValueError("$exists requires a boolean value.")
                if exists != expected:
                    return False

            elif operator == "$eq":
                if not exists or actual != expected:
                    return False

            elif operator == "$ne":
                if exists and actual == expected:
                    return False

            elif operator == "$in":
                if not isinstance(expected, (list, tuple, set)):
                    raise ValueError("$in requires a collection.")
                if not exists or actual not in expected:
                    return False

            elif operator == "$nin":
                if not isinstance(expected, (list, tuple, set)):
                    raise ValueError("$nin requires a collection.")
                if exists and actual in expected:
                    return False

            elif operator in {"$gt", "$gte", "$lt", "$lte"}:
                if not exists:
                    return False

                if (
                    isinstance(actual, bool)
                    or isinstance(expected, bool)
                    or not isinstance(actual, (int, float))
                    or not isinstance(expected, (int, float))
                ):
                    raise ValueError(
                        f"{operator} requires numeric metadata values."
                    )

                if operator == "$gt" and not actual > expected:
                    return False
                if operator == "$gte" and not actual >= expected:
                    return False
                if operator == "$lt" and not actual < expected:
                    return False
                if operator == "$lte" and not actual <= expected:
                    return False

        return True

    @classmethod
    def filter_documents(cls, documents, filters=None, condition="AND"):
        """Filter documents using metadata conditions."""
        if not isinstance(documents, list):
            raise ValueError("Documents must be a list.")

        # Validate every document, even when no filters are supplied.
        for document in documents:
            cls._get_metadata(document)

        if condition not in {"AND", "OR"}:
            raise ValueError("Condition must be AND or OR.")

        if filters is None:
            return documents.copy()

        if not isinstance(filters, dict):
            raise ValueError("Filters must be a dictionary.")

        if not filters:
            return documents.copy()

        filtered = []

        for document in documents:
            metadata = cls._get_metadata(document)

            matches = [
                cls._matches_condition(metadata, field, expected)
                for field, expected in filters.items()
            ]

            is_match = (
                all(matches)
                if condition == "AND"
                else any(matches)
            )

            if is_match:
                filtered.append(document)

        return filtered

    def retrieve(
        self,
        query,
        top_k=5,
        filters=None,
        condition="AND",
        rerank_top_k=None
    ):
        """Execute retrieval, filtering, reranking and compression."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k < 1
        ):
            raise ValueError("top_k must be a positive integer.")

        if rerank_top_k is not None:
            if (
                not isinstance(rerank_top_k, int)
                or isinstance(rerank_top_k, bool)
                or rerank_top_k < 1
            ):
                raise ValueError(
                    "rerank_top_k must be a positive integer."
                )

        documents = self.retriever.retrieve(query, top_k=top_k)

        if not isinstance(documents, list):
            raise ValueError("Retriever must return a list.")

        filtered_documents = self.filter_documents(
            documents,
            filters=filters,
            condition=condition
        )

        filtered_count = len(filtered_documents)

        if self.reranker is not None and filtered_documents:
            filtered_documents = self.reranker.rerank(
                query,
                filtered_documents,
                top_k=rerank_top_k or top_k
            )

            if not isinstance(filtered_documents, list):
                raise ValueError("Reranker must return a list.")

        if self.compressor is not None and filtered_documents:
            filtered_documents = self.compressor.compress(
                query,
                filtered_documents
            )

            if not isinstance(filtered_documents, list):
                raise ValueError("Compressor must return a list.")

        final_results = filtered_documents[:top_k]

        return {
            "query": query.strip(),
            "results": final_results,
            "retrieved_count": len(documents),
            "filtered_count": filtered_count,
            "final_count": len(final_results)
        }

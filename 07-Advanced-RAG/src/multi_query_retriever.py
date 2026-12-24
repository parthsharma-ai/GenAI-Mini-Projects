
class MultiQueryRetriever:
    """Retrieve and combine documents using multiple search queries."""

    def __init__(
        self,
        query_expander,
        embedding_generator,
        vector_database,
        top_k=5
    ):
        if not callable(getattr(query_expander, "expand_query", None)):
            raise ValueError("Query expander must provide expand_query().")

        if not callable(
            getattr(embedding_generator, "generate_query_embedding", None)
        ):
            raise ValueError(
                "Embedding generator must provide "
                "generate_query_embedding()."
            )

        if not callable(
            getattr(vector_database, "search_by_embedding", None)
        ):
            raise ValueError(
                "Vector database must provide search_by_embedding()."
            )

        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k < 1
        ):
            raise ValueError("top_k must be a positive integer.")

        self.query_expander = query_expander
        self.embedding_generator = embedding_generator
        self.vector_database = vector_database
        self.top_k = top_k

    @staticmethod
    def _get_result_key(result):
        metadata = result.get("metadata", {})

        chunk_id = (
            result.get("chunk_id")
            or result.get("id")
            or metadata.get("chunk_id")
        )

        if chunk_id is not None:
            return ("id", str(chunk_id))

        content = result.get("content")

        if isinstance(content, str) and content.strip():
            return ("content", content.strip())

        return None

    def retrieve(self, query, top_k=None):
        if not isinstance(query, str):
            raise ValueError("Query must be a string.")

        query = query.strip()

        if not query:
            raise ValueError("Query cannot be empty.")

        if top_k is None:
            top_k = self.top_k

        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k < 1
        ):
            raise ValueError("top_k must be a positive integer.")

        expanded_queries = self.query_expander.expand_query(query)

        if not isinstance(expanded_queries, list):
            raise ValueError("Query expander must return a list.")

        if not expanded_queries:
            raise ValueError("Query expander returned no queries.")

        unique_queries = []
        seen_queries = set()

        for expanded_query in expanded_queries:
            if not isinstance(expanded_query, str):
                raise ValueError("Every expanded query must be a string.")

            expanded_query = expanded_query.strip()

            if not expanded_query:
                continue

            normalized = expanded_query.casefold()

            if normalized not in seen_queries:
                unique_queries.append(expanded_query)
                seen_queries.add(normalized)

        if not unique_queries:
            raise ValueError("No valid expanded queries available.")

        combined_results = []
        result_positions = {}

        for expanded_query in unique_queries:
            embedding = (
                self.embedding_generator.generate_query_embedding(
                    expanded_query
                )
            )

            if embedding is None:
                raise ValueError(
                    f"Embedding generation failed for: {expanded_query}"
                )

            retrieved = self.vector_database.search_by_embedding(
                embedding,
                top_k=top_k
            )

            if not isinstance(retrieved, list):
                raise ValueError(
                    "Vector database must return a list of results."
                )

            for rank, result in enumerate(retrieved, start=1):
                if not isinstance(result, dict):
                    raise ValueError(
                        "Every retrieved result must be a dictionary."
                    )

                document = result.copy()
                result_key = self._get_result_key(document)

                if result_key is None:
                    raise ValueError(
                        "Each result must contain a chunk ID "
                        "or non-empty content."
                    )

                rank_info = {
                    "query": expanded_query,
                    "rank": rank
                }

                if result_key in result_positions:
                    existing = combined_results[
                        result_positions[result_key]
                    ]

                    existing["matched_queries"].append(expanded_query)
                    existing["query_ranks"].append(rank_info)

                else:
                    document["matched_queries"] = [expanded_query]
                    document["query_ranks"] = [rank_info]

                    result_positions[result_key] = len(
                        combined_results
                    )
                    combined_results.append(document)

        return {
            "original_query": query,
            "expanded_queries": unique_queries,
            "results": combined_results,
            "total_queries": len(unique_queries),
            "total_unique_results": len(combined_results)
        }

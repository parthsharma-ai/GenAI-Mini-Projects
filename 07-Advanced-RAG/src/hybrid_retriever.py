
class HybridRetriever:
    """Combine semantic and BM25 retrieval using RRF."""

    def __init__(
        self,
        semantic_retriever,
        bm25_retriever,
        rrf_k=60,
        top_k=5
    ):
        if not callable(getattr(semantic_retriever, "retrieve", None)):
            raise ValueError("Semantic retriever must provide retrieve().")

        if not callable(getattr(bm25_retriever, "retrieve", None)):
            raise ValueError("BM25 retriever must provide retrieve().")

        if (
            not isinstance(rrf_k, (int, float))
            or isinstance(rrf_k, bool)
            or rrf_k <= 0
        ):
            raise ValueError("rrf_k must be a positive number.")

        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k < 1
        ):
            raise ValueError("top_k must be a positive integer.")

        self.semantic_retriever = semantic_retriever
        self.bm25_retriever = bm25_retriever
        self.rrf_k = rrf_k
        self.top_k = top_k

    @staticmethod
    def _get_document_key(document):
        """Identify a document using its chunk ID or content."""
        metadata = document.get("metadata", {})

        chunk_id = (
            document.get("chunk_id")
            or document.get("id")
            or metadata.get("chunk_id")
        )

        if chunk_id is not None:
            return ("id", str(chunk_id))

        content = document.get("content")

        if isinstance(content, str) and content.strip():
            return ("content", content.strip())

        raise ValueError(
            "Every document must contain a chunk ID or non-empty content."
        )

    @staticmethod
    def _validate_results(results, retriever_name):
        if not isinstance(results, list):
            raise ValueError(
                f"{retriever_name} retriever must return a list."
            )

        for document in results:
            if not isinstance(document, dict):
                raise ValueError(
                    f"{retriever_name} results must contain dictionaries."
                )

        return results

    def _calculate_rrf(self, semantic_results, bm25_results):
        """Calculate RRF scores and combine both result lists."""
        combined = {}

        retriever_results = [
            ("semantic", semantic_results),
            ("bm25", bm25_results)
        ]

        for retriever_name, results in retriever_results:
            seen_in_retriever = set()

            for rank, document in enumerate(results, start=1):
                key = self._get_document_key(document)

                # Count a document only once per retriever.
                if key in seen_in_retriever:
                    continue

                seen_in_retriever.add(key)

                if key not in combined:
                    combined[key] = {
                        "document": document.copy(),
                        "rrf_score": 0.0,
                        "semantic_rank": None,
                        "bm25_rank": None,
                        "retrieved_by": []
                    }

                entry = combined[key]

                entry["rrf_score"] += (
                    1 / (self.rrf_k + rank)
                )

                entry[f"{retriever_name}_rank"] = rank
                entry["retrieved_by"].append(retriever_name)

        ranked_results = []

        for entry in combined.values():
            result = entry["document"].copy()

            result["rrf_score"] = entry["rrf_score"]
            result["semantic_rank"] = entry["semantic_rank"]
            result["bm25_rank"] = entry["bm25_rank"]
            result["retrieved_by"] = entry["retrieved_by"]

            ranked_results.append(result)

        ranked_results.sort(
            key=lambda item: item["rrf_score"],
            reverse=True
        )

        return ranked_results

    def retrieve(self, query, top_k=None):
        """Retrieve and combine semantic and keyword search results."""
        if not isinstance(query, str):
            raise ValueError("Query must be a string.")

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k is None:
            top_k = self.top_k

        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k < 1
        ):
            raise ValueError("top_k must be a positive integer.")

        semantic_results = self.semantic_retriever.retrieve(
            query,
            top_k=top_k
        )

        bm25_results = self.bm25_retriever.retrieve(
            query,
            top_k=top_k
        )

        semantic_results = self._validate_results(
            semantic_results,
            "Semantic"
        )

        bm25_results = self._validate_results(
            bm25_results,
            "BM25"
        )

        results = self._calculate_rrf(
            semantic_results,
            bm25_results
        )

        return {
            "query": query.strip(),
            "results": results[:top_k],
            "semantic_result_count": len(semantic_results),
            "bm25_result_count": len(bm25_results),
            "total_unique_results": len(results)
        }

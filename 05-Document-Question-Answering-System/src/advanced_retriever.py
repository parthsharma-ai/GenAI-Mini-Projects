
from rank_bm25 import BM25Okapi
import re


class AdvancedRetriever:

    def __init__(
        self,
        vector_database,
        embedding_generator,
        top_k=5,
        semantic_weight=0.6,
        keyword_weight=0.4
    ):

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        if semantic_weight < 0 or keyword_weight < 0:
            raise ValueError("Weights cannot be negative")

        if semantic_weight + keyword_weight == 0:
            raise ValueError("At least one weight must be positive")

        self.vector_database = vector_database
        self.embedding_generator = embedding_generator
        self.top_k = top_k
        self.semantic_weight = semantic_weight
        self.keyword_weight = keyword_weight

        self.documents = []
        self.bm25 = None

    def _tokenize(self, text):
        return re.findall(r"\b\w+\b", text.lower())

    def build_keyword_index(self, documents):

        if not isinstance(documents, list):
            raise TypeError("Documents must be a list")

        self.documents = []

        for document in documents:

            if not isinstance(document, dict):
                raise TypeError("Each document must be a dictionary")

            content = document.get("content", "")
            metadata = document.get("metadata", {})

            if not isinstance(content, str):
                raise TypeError("Document content must be a string")

            if not isinstance(metadata, dict):
                raise TypeError("Metadata must be a dictionary")

            if content.strip():
                self.documents.append({
                    "id": metadata.get("chunk_id"),
                    "content": content,
                    "metadata": metadata.copy()
                })

        if not self.documents:
            self.bm25 = None
            return 0

        tokenized_documents = [
            self._tokenize(document["content"])
            for document in self.documents
        ]

        self.bm25 = BM25Okapi(tokenized_documents)

        return len(self.documents)

    def semantic_search(
        self,
        query,
        top_k=None,
        metadata_filter=None
    ):

        if not isinstance(query, str):
            raise TypeError("Query must be a string")

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k is None:
            top_k = self.top_k

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        if metadata_filter is not None and not isinstance(metadata_filter, dict):
            raise TypeError("Metadata filter must be a dictionary")

        query_embedding = self.embedding_generator.generate_embeddings(
            [query]
        )[0]

        return self.vector_database.search_by_embedding(
            query_embedding,
            top_k=top_k,
            metadata_filter=metadata_filter
        )

    def keyword_search(self, query, top_k=None):

        if not isinstance(query, str):
            raise TypeError("Query must be a string")

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k is None:
            top_k = self.top_k

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        if self.bm25 is None:
            return []

        tokens = self._tokenize(query)

        if not tokens:
            return []

        # Find documents containing at least one query token.
        matching_indices = [
            index
            for index, document in enumerate(self.documents)
            if any(
                token in self._tokenize(document["content"])
                for token in tokens
            )
        ]

        if not matching_indices:
            return []

        scores = self.bm25.get_scores(tokens)

        ranked_indices = sorted(
            matching_indices,
            key=lambda index: scores[index],
            reverse=True
        )

        results = []

        for index in ranked_indices:

            document = self.documents[index]

            results.append({
                "id": document["id"],
                "content": document["content"],
                "metadata": document["metadata"],
                "keyword_score": float(scores[index])
            })

            if len(results) >= top_k:
                break

        return results

    def _apply_metadata_filter(self, results, metadata_filter):

        if not metadata_filter:
            return results

        return [
            document
            for document in results
            if all(
                document.get("metadata", {}).get(key) == value
                for key, value in metadata_filter.items()
            )
        ]

    def reciprocal_rank_fusion(
        self,
        semantic_results,
        keyword_results,
        k=60
    ):

        if k <= 0:
            raise ValueError("RRF k must be positive")

        fused_scores = {}
        document_lookup = {}

        result_groups = [
            (semantic_results, self.semantic_weight),
            (keyword_results, self.keyword_weight)
        ]

        for results, weight in result_groups:

            for rank, document in enumerate(results, start=1):

                document_id = document["id"]

                fused_scores[document_id] = (
                    fused_scores.get(document_id, 0)
                    + weight / (k + rank)
                )

                document_lookup[document_id] = document

        ranked_ids = sorted(
            fused_scores,
            key=lambda document_id: fused_scores[document_id],
            reverse=True
        )

        fused_results = []

        for document_id in ranked_ids:

            result = document_lookup[document_id].copy()
            result["rrf_score"] = fused_scores[document_id]

            fused_results.append(result)

        return fused_results

    def hybrid_search(
        self,
        query,
        top_k=None,
        metadata_filter=None
    ):

        if not isinstance(query, str):
            raise TypeError("Query must be a string")

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k is None:
            top_k = self.top_k

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        semantic_results = self.semantic_search(
            query,
            top_k=top_k,
            metadata_filter=metadata_filter
        )

        keyword_results = self.keyword_search(
            query,
            top_k=top_k
        )

        if metadata_filter:
            keyword_results = self._apply_metadata_filter(
                keyword_results,
                metadata_filter
            )

        fused_results = self.reciprocal_rank_fusion(
            semantic_results,
            keyword_results
        )

        return fused_results[:top_k]

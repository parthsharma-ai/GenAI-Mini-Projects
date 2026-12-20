
from src.embedding_generator import EmbeddingGenerator
from src.vector_store import VectorStore


class SemanticRetriever:

    def __init__(
        self,
        vector_store,
        embedding_generator=None,
        top_k=5
    ):
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")

        self.vector_store = vector_store

        self.embedding_generator = (
            embedding_generator or EmbeddingGenerator()
        )

        self.top_k = top_k

    def retrieve(self, query, top_k=None, metadata_filter=None):
        if not isinstance(query, str):
            raise TypeError("Query must be a string")

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k is None:
            top_k = self.top_k

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        if metadata_filter is not None and not isinstance(metadata_filter, dict):
            raise TypeError("metadata_filter must be a dictionary or None")

        query_embedding = self.embedding_generator.generate_embeddings(
            [query]
        )[0]

        collection = self.vector_store.collection

        if collection.count() == 0:
            return []

        search_arguments = {
            "query_embeddings": [query_embedding],
            "n_results": min(top_k, collection.count()),
            "include": ["documents", "metadatas", "distances"]
        }

        if metadata_filter:
            search_arguments["where"] = metadata_filter

        results = collection.query(**search_arguments)

        retrieved_documents = []

        if not results["ids"] or not results["ids"][0]:
            return []

        for index, document_id in enumerate(results["ids"][0]):
            distance = results["distances"][0][index]

            # ChromaDB cosine distance = 1 - cosine similarity
            similarity = 1.0 - distance

            retrieved_documents.append({
                "id": document_id,
                "content": results["documents"][0][index],
                "metadata": results["metadatas"][0][index] or {},
                "similarity_score": float(similarity),
                "distance": float(distance)
            })

        return retrieved_documents

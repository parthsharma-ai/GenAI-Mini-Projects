
from pathlib import Path
import math
import chromadb


class VectorDatabase:

    def __init__(
        self,
        persist_directory="data/chroma_db",
        collection_name="document_collection"
    ):

        if not isinstance(collection_name, str) or not collection_name.strip():
            raise ValueError("Collection name cannot be empty")

        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory)
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def _validate_embedding(self, embedding):

        if not isinstance(embedding, list) or not embedding:
            raise ValueError("Embedding must be a non-empty list")

        for value in embedding:

            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
            ):
                raise ValueError("Embedding must contain finite numbers")

    def _clean_metadata(self, metadata):

        if not isinstance(metadata, dict):
            raise TypeError("Metadata must be a dictionary")

        cleaned = {}

        for key, value in metadata.items():

            if value is None:
                continue

            if isinstance(value, (str, int, float, bool)):
                cleaned[key] = value
            else:
                cleaned[key] = str(value)

        return cleaned

    def add_documents(self, documents):

        if not isinstance(documents, list):
            raise TypeError("Documents must be a list")

        if not documents:
            return 0

        ids, contents, embeddings, metadatas = [], [], [], []

        for document in documents:

            if not isinstance(document, dict):
                raise TypeError("Each document must be a dictionary")

            content = document.get("content")
            embedding = document.get("embedding")
            metadata = document.get("metadata", {})

            if not isinstance(content, str) or not content.strip():
                raise ValueError("Document content cannot be empty")

            self._validate_embedding(embedding)

            cleaned_metadata = self._clean_metadata(metadata)
            document_id = cleaned_metadata.get("chunk_id")

            if document_id is None:
                raise ValueError("Every document must have a chunk_id")

            ids.append(str(document_id))
            contents.append(content)
            embeddings.append(embedding)
            metadatas.append(cleaned_metadata)

        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate document IDs found")

        existing = self.collection.get(ids=ids, include=[])

        if existing["ids"]:
            raise ValueError("One or more document IDs already exist")

        self.collection.add(
            ids=ids,
            documents=contents,
            embeddings=embeddings,
            metadatas=metadatas
        )

        return len(ids)

    def search_by_embedding(
        self,
        query_embedding,
        top_k=5,
        metadata_filter=None
    ):

        self._validate_embedding(query_embedding)

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        if metadata_filter is not None and not isinstance(metadata_filter, dict):
            raise TypeError("metadata_filter must be a dictionary")

        total_documents = self.collection.count()

        if total_documents == 0:
            return []

        arguments = {
            "query_embeddings": [query_embedding],
            "n_results": min(top_k, total_documents),
            "include": ["documents", "metadatas", "distances"]
        }

        if metadata_filter:
            arguments["where"] = metadata_filter

        results = self.collection.query(**arguments)

        retrieved_documents = []

        for index, document_id in enumerate(results["ids"][0]):

            distance = results["distances"][0][index]

            retrieved_documents.append({
                "id": document_id,
                "content": results["documents"][0][index],
                "metadata": results["metadatas"][0][index] or {},
                "distance": float(distance),
                "similarity_score": float(1.0 - distance)
            })

        return retrieved_documents

    def get_documents(self, ids=None):

        if ids is not None and not isinstance(ids, list):
            raise TypeError("IDs must be a list or None")

        if ids == []:
            return []

        results = self.collection.get(
            ids=ids,
            include=["documents", "metadatas", "embeddings"]
        )

        documents = []

        for index, document_id in enumerate(results["ids"]):

            documents.append({
                "id": document_id,
                "content": results["documents"][index],
                "metadata": results["metadatas"][index] or {},
                "embedding": results["embeddings"][index].tolist()
                if hasattr(results["embeddings"][index], "tolist")
                else results["embeddings"][index]
            })

        return documents

    def delete_documents(self, ids):

        if not isinstance(ids, list):
            raise TypeError("IDs must be a list")

        if not ids:
            return 0

        existing = self.collection.get(ids=ids, include=[])

        if existing["ids"]:
            self.collection.delete(ids=existing["ids"])

        return len(existing["ids"])

    def count_documents(self):
        return self.collection.count()

    def clear_database(self):

        count = self.collection.count()

        if count:
            existing = self.collection.get(include=[])
            self.collection.delete(ids=existing["ids"])

        return count

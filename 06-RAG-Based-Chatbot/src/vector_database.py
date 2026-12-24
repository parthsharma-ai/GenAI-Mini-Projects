
import chromadb
from pathlib import Path
import re


class VectorDatabase:
    """Persistent vector database using ChromaDB."""

    def __init__(
        self,
        persist_directory="./data/chroma_db",
        collection_name="rag_chatbot",
    ):
        if not isinstance(collection_name, str) or not collection_name.strip():
            raise ValueError("collection_name cannot be empty")

        if not re.match(r"^[a-zA-Z0-9_-]+$", collection_name):
            raise ValueError("Invalid collection name")

        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory)
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def _validate_embedding(self, embedding):
        if not isinstance(embedding, (list, tuple)):
            raise TypeError("Embedding must be a list or tuple")

        if not embedding:
            raise ValueError("Embedding cannot be empty")

        if not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            for value in embedding
        ):
            raise TypeError("Embedding values must be numeric")

        if not all(
            __import__("math").isfinite(value)
            for value in embedding
        ):
            raise ValueError("Embedding values must be finite")

    def _clean_metadata(self, metadata):
        if not isinstance(metadata, dict):
            raise TypeError("Metadata must be a dictionary")

        cleaned = {}

        for key, value in metadata.items():
            if not isinstance(key, str) or not key:
                raise ValueError("Metadata keys must be non-empty strings")

            if value is None:
                continue

            if isinstance(value, (str, int, float, bool)):
                if isinstance(value, float):
                    if not __import__("math").isfinite(value):
                        raise ValueError("Metadata floats must be finite")

                cleaned[key] = value

            elif isinstance(value, list):
                cleaned[key] = ", ".join(str(item) for item in value)

            else:
                cleaned[key] = str(value)

        return cleaned

    def add_documents(self, documents):
        """Add embedded document chunks to the collection."""
        if not isinstance(documents, list):
            raise TypeError("Documents must be a list")

        if not documents:
            return 0

        ids = []
        contents = []
        embeddings = []
        metadatas = []

        for document in documents:
            if not isinstance(document, dict):
                raise TypeError("Each document must be a dictionary")

            if "content" not in document:
                raise ValueError("Document must contain content")

            if "embedding" not in document:
                raise ValueError("Document must contain embedding")

            content = document["content"]

            if not isinstance(content, str):
                raise TypeError("Content must be a string")

            if not content.strip():
                raise ValueError("Content cannot be empty")

            metadata = self._clean_metadata(
                document.get("metadata", {})
            )

            if not metadata.get("chunk_id"):
                raise ValueError("Metadata must contain chunk_id")

            embedding = document["embedding"]
            self._validate_embedding(embedding)

            ids.append(str(metadata["chunk_id"]))
            contents.append(content)
            embeddings.append(list(embedding))
            metadatas.append(metadata)

        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate chunk IDs found")

        existing = self.collection.get(ids=ids)

        if existing["ids"]:
            raise ValueError("Some chunk IDs already exist")

        self.collection.add(
            ids=ids,
            documents=contents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        return len(ids)

    def search_by_embedding(
        self,
        query_embedding,
        top_k=5,
        metadata_filter=None,
    ):
        """Search using a query embedding."""
        self._validate_embedding(query_embedding)

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        if metadata_filter is not None:
            if not isinstance(metadata_filter, dict):
                raise TypeError("metadata_filter must be a dictionary")

        total = self.collection.count()

        if total == 0:
            return []

        kwargs = {
            "query_embeddings": [list(query_embedding)],
            "n_results": min(top_k, total),
        }

        if metadata_filter:
            kwargs["where"] = metadata_filter

        results = self.collection.query(**kwargs)

        documents = []

        for index in range(len(results["ids"][0])):
            documents.append({
                "id": results["ids"][0][index],
                "content": results["documents"][0][index],
                "metadata": results["metadatas"][0][index],
                "distance": results["distances"][0][index],
            })

        return documents

    def get_documents(self, ids=None, metadata_filter=None):
        """Retrieve stored documents by ID or metadata."""
        kwargs = {}

        if ids is not None:
            if not isinstance(ids, list):
                raise TypeError("ids must be a list")

            if not all(isinstance(item, str) for item in ids):
                raise TypeError("All IDs must be strings")

            kwargs["ids"] = ids

        if metadata_filter is not None:
            if not isinstance(metadata_filter, dict):
                raise TypeError("metadata_filter must be a dictionary")

            if metadata_filter:
                kwargs["where"] = metadata_filter

        results = self.collection.get(**kwargs)

        documents = []

        for index in range(len(results["ids"])):
            documents.append({
                "id": results["ids"][index],
                "content": results["documents"][index],
                "metadata": results["metadatas"][index],
            })

        return documents

    def delete_documents(self, ids):
        """Delete documents using their IDs."""
        if not isinstance(ids, list):
            raise TypeError("ids must be a list")

        if not all(isinstance(item, str) for item in ids):
            raise TypeError("All IDs must be strings")

        if not ids:
            return 0

        existing = self.collection.get(ids=ids)
        existing_ids = existing["ids"]

        if existing_ids:
            self.collection.delete(ids=existing_ids)

        return len(existing_ids)

    def count_documents(self):
        """Return the total number of stored documents."""
        return self.collection.count()

    def clear_database(self):
        """Delete all records from the collection."""
        total = self.collection.count()

        if total > 0:
            self.client.delete_collection(
                self.collection.name
            )

            self.collection = self.client.get_or_create_collection(
                name=self.collection.name,
                metadata={"hnsw:space": "cosine"},
            )

        return total


from pathlib import Path
import chromadb


class VectorStore:

    def __init__(
        self,
        persist_directory="data/chroma_db",
        collection_name="rag_documents"
    ):
        if not collection_name.strip():
            raise ValueError("collection_name cannot be empty")

        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory)
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def _clean_metadata(self, metadata):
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
            raise TypeError("documents must be a list")

        if not documents:
            return 0

        ids = []
        contents = []
        embeddings = []
        metadatas = []

        for index, document in enumerate(documents):
            content = document.get("content")
            embedding = document.get("embedding")
            metadata = document.get("metadata", {})

            if not isinstance(content, str) or not content.strip():
                raise ValueError("Every document must have non-empty content")

            if not isinstance(embedding, list) or not embedding:
                raise ValueError("Every document must have a non-empty embedding")

            if any(
                not isinstance(value, (int, float)) or isinstance(value, bool)
                for value in embedding
            ):
                raise ValueError("Embeddings must contain only numbers")

            if not isinstance(metadata, dict):
                raise TypeError("Document metadata must be a dictionary")

            document_id = metadata.get("chunk_id")

            if document_id is None:
                document_id = f"document_{index}"

            ids.append(str(document_id))
            contents.append(content)
            embeddings.append(embedding)
            metadatas.append(self._clean_metadata(metadata))

        # Upsert inserts new records and updates existing IDs
        self.collection.upsert(
            ids=ids,
            documents=contents,
            embeddings=embeddings,
            metadatas=metadatas
        )

        return len(ids)

    def get_documents(self, ids=None):
        if ids is not None and not isinstance(ids, list):
            raise TypeError("ids must be a list or None")

        if ids == []:
            return []

        result = self.collection.get(
            ids=ids,
            include=["documents", "metadatas", "embeddings"]
        )

        documents = []

        for index, document_id in enumerate(result["ids"]):
            documents.append({
                "id": document_id,
                "content": result["documents"][index],
                "metadata": result["metadatas"][index] or {},
                "embedding": result["embeddings"][index].tolist()
                if hasattr(result["embeddings"][index], "tolist")
                else result["embeddings"][index]
            })

        return documents

    def delete_documents(self, ids):
        if not isinstance(ids, list):
            raise TypeError("ids must be a list")

        if not ids:
            return 0

        existing = self.collection.get(ids=ids)

        self.collection.delete(ids=existing["ids"])

        return len(existing["ids"])

    def count_documents(self):
        return self.collection.count()

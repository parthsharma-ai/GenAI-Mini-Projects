
import re


class ParentChildRetriever:
    """Retrieve small child chunks and return their parent context."""

    def __init__(
        self,
        child_retriever,
        child_size=200,
        child_overlap=30
    ):
        if not callable(getattr(child_retriever, "retrieve", None)):
            raise ValueError("Child retriever must provide retrieve().")

        if (
            not isinstance(child_size, int)
            or isinstance(child_size, bool)
            or child_size < 1
        ):
            raise ValueError("child_size must be a positive integer.")

        if (
            not isinstance(child_overlap, int)
            or isinstance(child_overlap, bool)
            or child_overlap < 0
            or child_overlap >= child_size
        ):
            raise ValueError(
                "child_overlap must be non-negative and smaller than child_size."
            )

        self.child_retriever = child_retriever
        self.child_size = child_size
        self.child_overlap = child_overlap

        self.parents = {}
        self.children = []

    @staticmethod
    def _tokenize_words(text):
        return re.findall(r"\S+", text)

    def split_into_children(self, text):
        """Split parent text into overlapping child chunks."""
        if not isinstance(text, str):
            raise ValueError("Text must be a string.")

        words = self._tokenize_words(text)

        if not words:
            return []

        children = []
        step = self.child_size - self.child_overlap

        for start in range(0, len(words), step):
            chunk_words = words[start:start + self.child_size]

            if not chunk_words:
                break

            children.append(" ".join(chunk_words))

            if start + self.child_size >= len(words):
                break

        return children

    def add_documents(self, documents):
        """Create parent-child mappings and index child chunks."""
        if not isinstance(documents, list):
            raise ValueError("Documents must be a list.")

        self.parents = {}
        self.children = []

        for index, document in enumerate(documents):
            if not isinstance(document, dict):
                raise ValueError("Every document must be a dictionary.")

            content = document.get("content")

            if not isinstance(content, str):
                raise ValueError("Document content must be a string.")

            if not content.strip():
                continue

            parent_id = str(
                document.get("parent_id")
                or document.get("chunk_id")
                or f"parent_{index}"
            )

            if parent_id in self.parents:
                raise ValueError("Duplicate parent ID found.")

            parent_document = document.copy()
            parent_document["parent_id"] = parent_id

            self.parents[parent_id] = parent_document

            child_texts = self.split_into_children(content)

            for child_index, child_text in enumerate(child_texts):
                child_id = f"{parent_id}_child_{child_index}"

                self.children.append({
                    "chunk_id": child_id,
                    "parent_id": parent_id,
                    "content": child_text,
                    "metadata": document.get("metadata", {}).copy()
                    if isinstance(document.get("metadata", {}), dict)
                    else {}
                })

        return self.children

    def retrieve(self, query, top_k=5):
        """Retrieve children and return their parent documents."""
        if not isinstance(query, str):
            raise ValueError("Query must be a string.")

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k < 1
        ):
            raise ValueError("top_k must be a positive integer.")

        if not self.children:
            return []

        child_results = self.child_retriever.retrieve(
            query,
            top_k=top_k
        )

        if not isinstance(child_results, list):
            raise ValueError("Child retriever must return a list.")

        parent_results = []
        seen_parent_ids = set()

        for child in child_results:
            if not isinstance(child, dict):
                raise ValueError("Child results must be dictionaries.")

            parent_id = child.get("parent_id")

            if not parent_id:
                continue

            parent_id = str(parent_id)

            if parent_id in seen_parent_ids:
                continue

            parent = self.parents.get(parent_id)

            if parent is None:
                continue

            result = parent.copy()
            result["matched_child_id"] = child.get("chunk_id")
            result["child_score"] = child.get("score")

            parent_results.append(result)
            seen_parent_ids.add(parent_id)

            if len(parent_results) >= top_k:
                break

        return parent_results

    def get_parent_count(self):
        return len(self.parents)

    def get_child_count(self):
        return len(self.children)

    def clear(self):
        self.parents = {}
        self.children = []


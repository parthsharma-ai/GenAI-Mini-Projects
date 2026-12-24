
import hashlib
import re


class TextChunker:
    """Split documents into meaningful overlapping text chunks."""

    def __init__(
        self,
        chunk_size=500,
        chunk_overlap=80,
        min_chunk_size=50,
    ):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")

        if chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative")

        if chunk_overlap >= chunk_size:
            raise ValueError(
                "chunk_overlap must be smaller than chunk_size"
            )

        if min_chunk_size <= 0:
            raise ValueError("min_chunk_size must be positive")

        if min_chunk_size > chunk_size:
            raise ValueError(
                "min_chunk_size cannot exceed chunk_size"
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size

    def _normalize_text(self, text):
        text = text.replace("\r\n", "\n")
        text = text.replace("\r", "\n")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def _split_sentences(self, text):
        paragraphs = re.split(r"\n\s*\n", text)
        sentences = []

        for paragraph in paragraphs:
            paragraph = paragraph.strip()

            if not paragraph:
                continue

            parts = re.split(
                r"(?<=[.!?])\s+",
                paragraph,
            )

            sentences.extend(
                part.strip()
                for part in parts
                if part.strip()
            )

        return sentences

    def _split_long_sentence(self, sentence):
        words = sentence.split()
        pieces = []
        current = ""

        for word in words:
            if len(word) > self.chunk_size:
                if current:
                    pieces.append(current)
                    current = ""

                for start in range(0, len(word), self.chunk_size):
                    pieces.append(
                        word[start:start + self.chunk_size]
                    )

                continue

            candidate = f"{current} {word}".strip()

            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    pieces.append(current)

                current = word

        if current:
            pieces.append(current)

        return pieces

    def _create_chunks(self, sentences):
        chunks = []
        current = ""

        for sentence in sentences:
            parts = (
                self._split_long_sentence(sentence)
                if len(sentence) > self.chunk_size
                else [sentence]
            )

            for part in parts:
                candidate = f"{current} {part}".strip()

                if len(candidate) <= self.chunk_size:
                    current = candidate
                else:
                    if current:
                        chunks.append(current)

                    current = part

        if current:
            chunks.append(current)

        return chunks

    def _apply_overlap(self, chunks):
        if self.chunk_overlap == 0:
            return chunks

        result = []

        for index, chunk in enumerate(chunks):
            if index == 0:
                result.append(chunk)
                continue

            previous = chunks[index - 1]
            overlap = previous[-self.chunk_overlap:]

            combined = f"{overlap} {chunk}".strip()

            if len(combined) > self.chunk_size:
                combined = combined[-self.chunk_size:]

            result.append(combined)

        return result

    def _generate_chunk_id(self, content, metadata, index):
        source = metadata.get("source", "unknown")

        raw = f"{source}|{index}|{content}"

        return hashlib.md5(
            raw.encode("utf-8")
        ).hexdigest()

    def chunk_document(self, document):
        if not isinstance(document, dict):
            raise TypeError("document must be a dictionary")

        if "content" not in document:
            raise ValueError("document must contain content")

        content = document["content"]

        if not isinstance(content, str):
            raise TypeError("document content must be a string")

        metadata = document.get("metadata", {})

        if not isinstance(metadata, dict):
            raise TypeError("metadata must be a dictionary")

        # Ensure every chunk has a source field.
        metadata = metadata.copy()
        metadata.setdefault("source", "unknown")

        text = self._normalize_text(content)

        if not text:
            return []

        sentences = self._split_sentences(text)
        chunks = self._create_chunks(sentences)
        chunks = self._apply_overlap(chunks)

        results = []

        for index, chunk in enumerate(chunks):
            if not chunk.strip():
                continue

            chunk_metadata = metadata.copy()

            chunk_metadata.update({
                "chunk_index": index,
                "chunk_id": self._generate_chunk_id(
                    chunk,
                    metadata,
                    index,
                ),
                "chunk_size": len(chunk),
            })

            results.append({
                "content": chunk,
                "metadata": chunk_metadata,
            })

        return results

    def chunk_documents(self, documents):
        if not isinstance(documents, list):
            raise TypeError("documents must be a list")

        chunks = []

        for document in documents:
            chunks.extend(
                self.chunk_document(document)
            )

        return chunks

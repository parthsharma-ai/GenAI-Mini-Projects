
import re


class TextChunker:

    def __init__(self, chunk_size=1000, chunk_overlap=150):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0")

        if chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative")

        if chunk_overlap >= chunk_size:
            raise ValueError(
                "chunk_overlap must be smaller than chunk_size"
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def clean_text(self, text):
        if not isinstance(text, str):
            raise TypeError("Input text must be a string")

        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r" *\n *", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)

        return text.strip()

    def chunk_text(self, text):
        text = self.clean_text(text)

        if not text:
            return []

        chunks = []
        start = 0
        text_length = len(text)

        while start < text_length:
            end = min(start + self.chunk_size, text_length)

            if end < text_length:
                boundary = text.rfind(" ", start, end)

                if boundary > start + self.chunk_size // 2:
                    end = boundary

            chunk = text[start:end].strip()

            if chunk:
                chunks.append(chunk)

            if end >= text_length:
                break

            next_start = max(
                start + 1,
                end - self.chunk_overlap
            )

            while (
                next_start < text_length
                and text[next_start].isspace()
            ):
                next_start += 1

            start = next_start

        return chunks

    def chunk_documents(self, documents):
        chunked_documents = []

        for document_index, document in enumerate(documents):
            content = document.get("content", "")
            metadata = document.get("metadata", {})

            chunks = self.chunk_text(content)

            source = metadata.get("source", "document")
            page_number = metadata.get("page_number", "NA")

            for chunk_index, chunk in enumerate(chunks):

                chunk_metadata = metadata.copy()

                # Create a unique ID for every chunk.
                chunk_metadata["chunk_id"] = (
                    f"{source}_doc{document_index}"
                    f"_page{page_number}"
                    f"_chunk{chunk_index}"
                )

                chunk_metadata["chunk_index"] = chunk_index

                chunked_documents.append({
                    "content": chunk,
                    "metadata": chunk_metadata
                })

        return chunked_documents

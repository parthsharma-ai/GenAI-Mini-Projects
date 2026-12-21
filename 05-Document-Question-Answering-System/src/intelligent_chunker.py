
import re
import hashlib


class IntelligentChunker:

    def __init__(self, chunk_size=500, chunk_overlap=80):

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

    def _split_long_text(self, text):

        words = text.split()
        segments = []
        current = ""

        for word in words:

            if len(word) > self.chunk_size:

                if current:
                    segments.append(current)
                    current = ""

                for start in range(0, len(word), self.chunk_size):
                    segments.append(
                        word[start:start + self.chunk_size]
                    )

                continue

            candidate = (
                current + " " + word
                if current else word
            )

            if len(candidate) <= self.chunk_size:
                current = candidate

            else:
                if current:
                    segments.append(current)

                current = word

        if current:
            segments.append(current)

        return segments

    def _split_into_units(self, text):

        paragraphs = [
            paragraph.strip()
            for paragraph in re.split(r"\n\s*\n", text)
            if paragraph.strip()
        ]

        units = []

        for paragraph in paragraphs:

            sentences = re.split(
                r"(?<=[.!?])\s+",
                paragraph
            )

            for sentence in sentences:

                sentence = sentence.strip()

                if not sentence:
                    continue

                if len(sentence) > self.chunk_size:
                    units.extend(
                        self._split_long_text(sentence)
                    )
                else:
                    units.append(sentence)

        return units

    def chunk_text(self, text):

        if not isinstance(text, str):
            raise TypeError("Text must be a string")

        text = text.strip()

        if not text:
            return []

        units = self._split_into_units(text)

        chunks = []
        current_units = []
        current_length = 0

        for unit in units:

            separator_length = 1 if current_units else 0

            if (
                current_units
                and current_length + separator_length + len(unit)
                > self.chunk_size
            ):

                chunks.append(" ".join(current_units))

                # Retain trailing context for the next chunk.
                overlap_units = []
                overlap_length = 0

                for previous_unit in reversed(current_units):

                    required_length = (
                        len(previous_unit)
                        + (1 if overlap_units else 0)
                    )

                    if (
                        overlap_length + required_length
                        > self.chunk_overlap
                    ):
                        break

                    overlap_units.insert(0, previous_unit)
                    overlap_length += required_length

                current_units = overlap_units
                current_length = overlap_length

            if current_units:
                current_length += 1

            current_units.append(unit)
            current_length += len(unit)

        if current_units:
            chunks.append(" ".join(current_units))

        return chunks

    def chunk_table(self, table_data):

        if not isinstance(table_data, dict):
            raise TypeError("Table data must be a dictionary")

        headers = table_data.get("headers", [])
        rows = table_data.get("rows", [])

        if not isinstance(headers, list):
            raise TypeError("Table headers must be a list")

        if not isinstance(rows, list):
            raise TypeError("Table rows must be a list")

        if not headers:
            return []

        header_text = " | ".join(str(value) for value in headers)

        chunks = []
        current_rows = []
        current_length = len(header_text)

        for row in rows:

            if not isinstance(row, list):
                raise TypeError("Each table row must be a list")

            row_text = " | ".join(str(value) for value in row)

            if (
                current_rows
                and current_length + len(row_text) + 1
                > self.chunk_size
            ):

                chunks.append({
                    "headers": headers,
                    "rows": current_rows
                })

                current_rows = []
                current_length = len(header_text)

            current_rows.append(row)
            current_length += len(row_text) + 1

        if current_rows:
            chunks.append({
                "headers": headers,
                "rows": current_rows
            })

        return chunks

    def _generate_chunk_id(self, source, document_index, chunk_index):

        identifier = (
            f"{source}_{document_index}_{chunk_index}"
        )

        digest = hashlib.md5(
            identifier.encode("utf-8")
        ).hexdigest()[:10]

        return f"chunk_{digest}"

    def chunk_documents(self, documents):

        if not isinstance(documents, list):
            raise TypeError("Documents must be a list")

        chunked_documents = []

        for document_index, document in enumerate(documents):

            if not isinstance(document, dict):
                raise TypeError(
                    "Each document must be a dictionary"
                )

            content = document.get("content", "")
            metadata = document.get("metadata", {})

            if not isinstance(content, str):
                raise TypeError("Document content must be a string")

            if not isinstance(metadata, dict):
                raise TypeError("Metadata must be a dictionary")

            if not content.strip():
                continue

            source = metadata.get("source", "document")

            if metadata.get("structure_type") == "table":

                table_data = metadata.get("table_data")

                if table_data is None:
                    raise ValueError(
                        "Table metadata must contain table_data"
                    )

                generated_chunks = self.chunk_table(table_data)

                for chunk_index, table_chunk in enumerate(
                    generated_chunks
                ):

                    header_text = " | ".join(
                        str(value)
                        for value in table_chunk["headers"]
                    )

                    row_text = "\n".join(
                        " | ".join(str(value) for value in row)
                        for row in table_chunk["rows"]
                    )

                    chunk_content = (
                        "Columns: " + header_text
                        + "\n" + row_text
                    )

                    chunk_metadata = metadata.copy()
                    chunk_metadata.pop("table_data", None)

                    chunk_metadata.update({
                        "chunk_id": self._generate_chunk_id(
                            source,
                            document_index,
                            chunk_index
                        ),
                        "chunk_index": chunk_index,
                        "structure_type": "table",
                        "headers": table_chunk["headers"],
                        "row_count": len(table_chunk["rows"])
                    })

                    chunked_documents.append({
                        "content": chunk_content,
                        "metadata": chunk_metadata
                    })

            else:

                generated_chunks = self.chunk_text(content)

                for chunk_index, chunk in enumerate(
                    generated_chunks
                ):

                    chunk_metadata = metadata.copy()

                    chunk_metadata.update({
                        "chunk_id": self._generate_chunk_id(
                            source,
                            document_index,
                            chunk_index
                        ),
                        "chunk_index": chunk_index,
                        "structure_type": "text"
                    })

                    chunked_documents.append({
                        "content": chunk,
                        "metadata": chunk_metadata
                    })

        return chunked_documents

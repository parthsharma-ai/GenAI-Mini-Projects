
class ContextBuilder:
    """Builds organized LLM context from retrieved document chunks."""

    def __init__(self, max_context_chars=6000):
        if (
            not isinstance(max_context_chars, int)
            or isinstance(max_context_chars, bool)
            or max_context_chars <= 0
        ):
            raise ValueError(
                "max_context_chars must be a positive integer"
            )

        self.max_context_chars = max_context_chars

    def _validate_results(self, results):
        if not isinstance(results, list):
            raise TypeError("results must be a list")

        for result in results:
            if not isinstance(result, dict):
                raise TypeError("Each result must be a dictionary")

            if "content" not in result:
                raise ValueError("Each result must contain content")

            if not isinstance(result["content"], str):
                raise TypeError("Document content must be a string")

            metadata = result.get("metadata", {})

            if not isinstance(metadata, dict):
                raise TypeError("Document metadata must be a dictionary")

    def _get_source(self, result):
        metadata = result.get("metadata", {})
        return str(metadata.get("source") or "Unknown source")

    def _get_citation(self, result):
        metadata = result.get("metadata", {})

        citation = {
            "chunk_id": str(
                metadata.get("chunk_id") or result.get("id") or "unknown"
            ),
            "source": self._get_source(result),
        }

        for field in ("page", "sheet", "table"):
            if metadata.get(field) is not None:
                citation[field] = metadata[field]

        return citation

    def _format_chunk(self, result, index):
        citation = self._get_citation(result)
        content = result["content"].strip()

        source_details = [
            f"Source: {citation['source']}"
        ]

        if "page" in citation:
            source_details.append(f"Page: {citation['page']}")

        if "sheet" in citation:
            source_details.append(f"Sheet: {citation['sheet']}")

        if "table" in citation:
            source_details.append(f"Table: {citation['table']}")

        header = (
            f"[Document {index} | "
            f"Chunk ID: {citation['chunk_id']}]\n"
            f"[{' | '.join(source_details)}]"
        )

        return f"{header}\n{content}", citation

    def build_context(self, results, max_chars=None):
        """Build context and citations from retrieved document chunks."""

        self._validate_results(results)

        if max_chars is None:
            max_chars = self.max_context_chars

        if (
            not isinstance(max_chars, int)
            or isinstance(max_chars, bool)
            or max_chars <= 0
        ):
            raise ValueError("max_chars must be a positive integer")

        context_parts = []
        citations = []
        seen_chunks = set()
        current_length = 0

        for result in results:
            content = result["content"].strip()

            if not content:
                continue

            chunk_id = result.get("id") or result.get(
                "metadata", {}
            ).get("chunk_id")

            # Avoid duplicate chunks.
            if chunk_id is not None:
                deduplication_key = ("id", str(chunk_id))
            else:
                deduplication_key = ("content", content)

            if deduplication_key in seen_chunks:
                continue

            seen_chunks.add(deduplication_key)

            formatted_chunk, citation = self._format_chunk(
                result,
                len(context_parts) + 1,
            )

            separator = "\n\n" if context_parts else ""
            required_length = len(separator) + len(formatted_chunk)

            # Stop when the next complete chunk cannot fit.
            if current_length + required_length > max_chars:
                break

            context_parts.append(formatted_chunk)
            citations.append(citation)
            current_length += required_length

        context = "\n\n".join(context_parts)

        return {
            "context": context,
            "citations": citations,
            "chunks_used": len(context_parts),
            "context_length": len(context),
        }

    def build_prompt(self, query, results):
        """Create a question-answering prompt using retrieved context."""

        if not isinstance(query, str):
            raise TypeError("query must be a string")

        if not query.strip():
            raise ValueError("query cannot be empty")

        context_data = self.build_context(results)

        prompt = (
            "Answer the user's question using only the context below. "
            "If the context does not contain the answer, clearly say "
            "that the available documents do not provide enough "
            "information. Do not invent facts.\n\n"
            f"Context:\n{context_data['context']}\n\n"
            f"Question:\n{query.strip()}\n\n"
            "Answer:"
        )

        return {
            "prompt": prompt,
            "context": context_data["context"],
            "citations": context_data["citations"],
            "chunks_used": context_data["chunks_used"],
        }

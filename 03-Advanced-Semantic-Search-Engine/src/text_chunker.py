
class TextChunker:

    def __init__(self, chunk_size=100, chunk_overlap=20):

        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")

        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError(
                "chunk_overlap must be >= 0 and smaller than chunk_size"
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_text(self, text):

        words = text.split()

        chunks = []

        start = 0
        chunk_id = 0

        step = self.chunk_size - self.chunk_overlap

        while start < len(words):

            end = start + self.chunk_size

            chunk_words = words[start:end]

            chunk_text = " ".join(chunk_words)

            if chunk_text.strip():

                chunks.append({
                    "chunk_id": chunk_id,
                    "text": chunk_text
                })

                chunk_id += 1

            start += step

        return chunks

    def chunk_documents(self, documents):

        all_chunks = []

        for document in documents:

            text = document["content"]

            metadata = document["metadata"]

            chunks = self.split_text(text)

            for chunk in chunks:

                chunk["metadata"] = {
                    **metadata,
                    "chunk_id": chunk["chunk_id"]
                }

                all_chunks.append(chunk)

        print(f"\nTotal chunks created: {len(all_chunks)}")

        return all_chunks


if __name__ == "__main__":

    sample_text = """
    Artificial intelligence helps machines perform tasks.
    Machine learning enables computers to learn from data.
    Generative AI creates new content.
    """

    chunker = TextChunker(
        chunk_size=10,
        chunk_overlap=2
    )

    chunks = chunker.split_text(sample_text)

    for chunk in chunks:
        print(chunk)

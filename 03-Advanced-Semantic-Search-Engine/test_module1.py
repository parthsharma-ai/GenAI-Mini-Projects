
from src.document_loader import DocumentLoader
from src.text_chunker import TextChunker


def main():

    print("TESTING DOCUMENT LOADER")

    loader = DocumentLoader()

    documents = loader.load_documents()

    assert len(documents) > 0, "No documents loaded!"

    print("\nTESTING TEXT CHUNKER")

    chunker = TextChunker(
        chunk_size=100,
        chunk_overlap=20
    )

    chunks = chunker.chunk_documents(documents)

    assert len(chunks) > 0, "No chunks created!"

    print("\nTESTING METADATA")

    for chunk in chunks:

        assert "text" in chunk
        assert "metadata" in chunk
        assert "source" in chunk["metadata"]
        assert "chunk_id" in chunk["metadata"]

    print("\nAll Module 1 tests passed!")

    print("Documents:", len(documents))
    print("Chunks:", len(chunks))


if __name__ == "__main__":
    main()

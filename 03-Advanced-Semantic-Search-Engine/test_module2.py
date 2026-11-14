
import numpy as np

from src.document_loader import DocumentLoader
from src.text_chunker import TextChunker
from src.embedding_manager import EmbeddingManager


def main():

    loader = DocumentLoader()
    documents = loader.load_documents()

    chunker = TextChunker(
        chunk_size=100,
        chunk_overlap=20
    )

    chunks = chunker.chunk_documents(documents)

    manager = EmbeddingManager()

    embeddings = manager.generate_embeddings(chunks)

    # Test 1: Correct dimensions
    assert embeddings.shape[1] == 384

    # Test 2: No invalid numerical values
    assert np.isfinite(embeddings).all()

    # Test 3: Embeddings are normalized
    norms = np.linalg.norm(embeddings, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    # Test 4: Number of vectors matches chunks
    assert embeddings.shape[0] == len(chunks)

    # Test 5: Save and reload
    manager.save_embeddings(embeddings, chunks)

    loaded_embeddings, loaded_chunks = (
        manager.load_embeddings()
    )

    assert np.allclose(embeddings, loaded_embeddings)
    assert len(loaded_chunks) == len(chunks)

    print("\nALL MODULE 2 TESTS PASSED!")


if __name__ == "__main__":
    main()

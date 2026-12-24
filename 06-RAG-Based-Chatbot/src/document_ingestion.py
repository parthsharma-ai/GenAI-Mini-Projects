
class DocumentIngestionPipeline:
    """Coordinate document loading, chunking, embedding, and storage."""

    def __init__(
        self,
        document_loader,
        text_chunker,
        embedding_generator,
        vector_database,
    ):
        self.document_loader = document_loader
        self.text_chunker = text_chunker
        self.embedding_generator = embedding_generator
        self.vector_database = vector_database

    def ingest_documents(self, documents):
        """Process already-loaded document records and store their chunks."""

        if not isinstance(documents, list):
            raise TypeError("documents must be a list")

        if not documents:
            return {
                "documents_loaded": 0,
                "chunks_created": 0,
                "chunks_stored": 0,
                "sources": [],
            }

        sources = sorted({
            document.get("metadata", {}).get("source", "unknown")
            for document in documents
        })

        chunks = self.text_chunker.chunk_documents(documents)

        if not chunks:
            return {
                "documents_loaded": len(documents),
                "chunks_created": 0,
                "chunks_stored": 0,
                "sources": sources,
            }

        embedded_chunks = (
            self.embedding_generator.generate_document_embeddings(chunks)
        )

        if len(embedded_chunks) != len(chunks):
            raise ValueError(
                "Embedding generator returned an unexpected number of chunks"
            )

        stored_count = self.vector_database.add_documents(embedded_chunks)

        return {
            "documents_loaded": len(documents),
            "chunks_created": len(chunks),
            "chunks_stored": stored_count,
            "sources": sources,
        }

    def ingest_file(self, file_path):
        """Load and ingest a single supported file."""

        documents = self.document_loader.load_document(file_path)
        return self.ingest_documents(documents)

    def ingest_directory(self, directory_path):
        """Load and ingest all supported files in a directory."""

        documents = self.document_loader.load_directory(directory_path)
        return self.ingest_documents(documents)

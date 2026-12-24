import tempfile
from pathlib import Path

import streamlit as st

from src.chatbot_engine import ChatbotEngine
from src.context_builder import ContextBuilder
from src.conversation_memory import ConversationMemory
from src.document_ingestion import DocumentIngestionPipeline
from src.document_loader import DocumentLoader
from src.embedding_generator import EmbeddingGenerator
from src.gemini_client import GeminiClient
from src.history_aware_retriever import HistoryAwareRetriever
from src.query_rewriter import QueryRewriter
from src.response_validator import ResponseValidator
from src.session_manager import SessionManager
from src.streamlit_ui import render_streamlit_app
from src.text_chunker import TextChunker
from src.vector_database import VectorDatabase


@st.cache_resource
def build_application():
    """Create and cache the shared RAG application components."""

    conversation_memory = ConversationMemory(max_messages=50)

    session_manager = SessionManager(
        conversation_memory=conversation_memory
    )

    gemini_client = GeminiClient()

    embedding_generator = EmbeddingGenerator(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        batch_size=32,
    )

    vector_database = VectorDatabase(
        persist_directory="./data/chroma_db",
        collection_name="rag_chatbot",
    )

    document_loader = DocumentLoader()

    text_chunker = TextChunker(
        chunk_size=500,
        chunk_overlap=80,
        min_chunk_size=50,
    )

    ingestion_pipeline = DocumentIngestionPipeline(
        document_loader=document_loader,
        text_chunker=text_chunker,
        embedding_generator=embedding_generator,
        vector_database=vector_database,
    )

    query_rewriter = QueryRewriter(
        model=gemini_client,
        max_history_messages=10,
    )

    retriever = HistoryAwareRetriever(
        query_rewriter=query_rewriter,
        embedding_generator=embedding_generator,
        vector_database=vector_database,
        conversation_memory=conversation_memory,
    )

    context_builder = ContextBuilder(
        max_context_chars=6000
    )

    chatbot_engine = ChatbotEngine(
        retriever=retriever,
        context_builder=context_builder,
        model=gemini_client,
        conversation_memory=conversation_memory,
    )

    response_validator = ResponseValidator(
        require_citations=True
    )

    return {
        "chatbot_engine": chatbot_engine,
        "session_manager": session_manager,
        "response_validator": response_validator,
        "ingestion_pipeline": ingestion_pipeline,
        "vector_database": vector_database,
    }


def create_document_processor(ingestion_pipeline, vector_database):
    """Create the callable used by the Streamlit file uploader."""

    def process_uploaded_files(uploaded_files):
        processed_count = 0

        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_path = Path(temporary_directory)

            for uploaded_file in uploaded_files:
                original_name = Path(uploaded_file.name).name
                extension = Path(original_name).suffix.lower()

                if extension not in DocumentLoader.SUPPORTED_EXTENSIONS:
                    raise ValueError(
                        f"Unsupported file type: {original_name}"
                    )

                # Skip files whose source name is already indexed.
                existing = vector_database.get_documents(
                    metadata_filter={"source": original_name}
                )

                if existing:
                    continue

                destination = temporary_path / original_name

                destination.write_bytes(
                    uploaded_file.getvalue()
                )

                result = ingestion_pipeline.ingest_file(
                    destination
                )

                if result["chunks_stored"] > 0:
                    processed_count += 1

        return processed_count

    return process_uploaded_files


def main():
    """Start the Streamlit RAG chatbot."""

    try:
        components = build_application()

        document_processor = create_document_processor(
            components["ingestion_pipeline"],
            components["vector_database"],
        )

        render_streamlit_app(
            st=st,
            chatbot_engine=components["chatbot_engine"],
            session_manager=components["session_manager"],
            response_validator=components["response_validator"],
            document_processor=document_processor,
        )

    except Exception as error:
        st.error(f"Application startup failed: {error}")
        st.exception(error)


if __name__ == "__main__":
    main()
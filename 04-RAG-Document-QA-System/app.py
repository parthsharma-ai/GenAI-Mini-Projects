
import os
import tempfile
import uuid
from pathlib import Path

import streamlit as st

from src.document_loader import DocumentLoader
from src.text_chunker import TextChunker
from src.embedding_generator import EmbeddingGenerator
from src.vector_store import VectorStore
from src.retriever import SemanticRetriever
from src.rag_pipeline import RAGPipeline


st.set_page_config(
    page_title="RAG Document Assistant",
    page_icon="📚",
    layout="wide"
)


def initialize_session():
    if "rag_pipeline" not in st.session_state:
        st.session_state.rag_pipeline = None

    if "processed_files" not in st.session_state:
        st.session_state.processed_files = []

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []


def process_documents(uploaded_files):
    temporary_directory = tempfile.mkdtemp(
        prefix="rag_documents_"
    )

    loader = DocumentLoader()
    chunker = TextChunker(
        chunk_size=1000,
        chunk_overlap=150
    )
    embedding_generator = EmbeddingGenerator()

    all_documents = []

    for uploaded_file in uploaded_files:
        file_path = Path(temporary_directory) / uploaded_file.name

        with open(file_path, "wb") as file:
            file.write(uploaded_file.getbuffer())

        documents = loader.load_document(str(file_path))
        all_documents.extend(documents)

    chunked_documents = chunker.chunk_documents(all_documents)

    if not chunked_documents:
        raise ValueError("No usable text was found in the uploaded files.")

    embedded_documents = (
        embedding_generator.generate_document_embeddings(
            chunked_documents
        )
    )

    vector_store = VectorStore(
        persist_directory=str(
            Path(temporary_directory) / "chroma_db"
        ),
        collection_name=f"rag_{uuid.uuid4().hex[:12]}"
    )

    vector_store.add_documents(embedded_documents)

    retriever = SemanticRetriever(
        vector_store=vector_store,
        embedding_generator=embedding_generator,
        top_k=5
    )

    rag_pipeline = RAGPipeline(
        retriever=retriever,
        top_k=5
    )

    return rag_pipeline, vector_store.count_documents()


def display_sources(result):
    citations = result.get("citations", [])

    if citations:
        st.markdown("#### Sources")

        for citation in citations:
            st.markdown(
                f"**[{citation['citation_id']}]** "
                f"{citation['reference']}"
            )

    with st.expander("View retrieval details"):
        for index, document in enumerate(
            result.get("relevant_documents", []),
            start=1
        ):
            metadata = document.get("metadata", {})

            st.markdown(
                f"**Chunk {index} — "
                f"{metadata.get('source', 'Unknown source')}**"
            )

            st.caption(
                f"Similarity score: "
                f"{document.get('similarity_score', 0):.4f}"
            )

            st.write(document.get("content", ""))


def main():
    initialize_session()

    st.title("📚 RAG Document Assistant")

    st.write(
        "Upload PDF or TXT documents and ask questions "
        "based on their content."
    )

    st.divider()

    st.sidebar.header("Document Upload")

    uploaded_files = st.sidebar.file_uploader(
        "Upload your documents",
        type=["pdf", "txt"],
        accept_multiple_files=True
    )

    if st.sidebar.button(
        "Process Documents",
        type="primary",
        disabled=not uploaded_files
    ):
        try:
            with st.spinner(
                "Reading, chunking and indexing documents..."
            ):
                pipeline, total_chunks = process_documents(
                    uploaded_files
                )

                st.session_state.rag_pipeline = pipeline
                st.session_state.processed_files = [
                    file.name for file in uploaded_files
                ]
                st.session_state.chat_history = []

            st.sidebar.success(
                f"Successfully indexed {total_chunks} chunks."
            )

        except Exception as error:
            st.sidebar.error(
                f"Document processing failed: {error}"
            )

    if st.session_state.processed_files:
        st.sidebar.markdown("### Indexed documents")

        for filename in st.session_state.processed_files:
            st.sidebar.write(f"📄 {filename}")

    st.divider()

    if st.session_state.rag_pipeline is None:
        st.info(
            "Upload one or more PDF/TXT files and click "
            "'Process Documents' to get started."
        )
        return

    st.subheader("Ask your documents")

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            if message["role"] == "assistant":
                if message.get("grounding_message"):
                    st.caption(message["grounding_message"])

                if message.get("result"):
                    display_sources(message["result"])

    question = st.chat_input(
        "Ask a question about your uploaded documents..."
    )

    if question:
        st.session_state.chat_history.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching documents and generating answer..."):
                    result = st.session_state.rag_pipeline.ask(
                        question
                    )

                st.markdown(result["answer"])

                st.caption(result["grounding_message"])

                display_sources(result)

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "grounding_message": result["grounding_message"],
                    "result": result
                })

            except Exception as error:
                error_message = f"Something went wrong: {error}"

                st.error(error_message)

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": error_message
                })


if __name__ == "__main__":
    main()

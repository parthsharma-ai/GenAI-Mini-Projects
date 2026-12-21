
import streamlit as st
import tempfile
from pathlib import Path

from src.document_loader import DocumentLoader
from src.structure_extractor import DocumentStructureExtractor
from src.intelligent_chunker import IntelligentChunker
from src.embedding_generator import EmbeddingGenerator
from src.vector_database import VectorDatabase
from src.advanced_retriever import AdvancedRetriever
from src.llm_answer_generator import LLMAnswerGenerator


st.set_page_config(
    page_title="Document Q&A System",
    page_icon="📚",
    layout="wide"
)


st.title("📚 Intelligent Document Question Answering")
st.caption(
    "Upload multiple documents and ask questions "
    "using Generative AI."
)


# Initialize session state
if "processed" not in st.session_state:
    st.session_state.processed = False

if "retriever" not in st.session_state:
    st.session_state.retriever = None

if "answer_generator" not in st.session_state:
    st.session_state.answer_generator = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "workspace" not in st.session_state:
    st.session_state.workspace = tempfile.mkdtemp(
        prefix="document_qa_"
    )


def process_documents(uploaded_files):

    workspace = Path(st.session_state.workspace)

    upload_directory = workspace / "uploads"
    database_directory = workspace / "chroma_db"

    upload_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save uploaded files
    for uploaded_file in uploaded_files:

        file_path = upload_directory / uploaded_file.name

        file_path.write_bytes(
            uploaded_file.getbuffer()
        )

    # Module 1: Document loading
    loader = DocumentLoader()

    documents = loader.load_directory(
        upload_directory
    )

    # Module 2: Structure extraction
    structure_extractor = DocumentStructureExtractor()

    structured_documents = (
        structure_extractor.extract_structure(documents)
    )

    # Module 3: Intelligent chunking
    chunker = IntelligentChunker(
        chunk_size=500,
        chunk_overlap=80
    )

    chunks = chunker.chunk_documents(
        structured_documents
    )

    if not chunks:
        raise ValueError(
            "No usable document chunks were generated."
        )

    # Module 4: Embedding generation
    embedding_generator = EmbeddingGenerator()

    embedded_documents = (
        embedding_generator.generate_document_embeddings(
            chunks
        )
    )

    # Module 5: Vector database
    vector_database = VectorDatabase(
        persist_directory=str(database_directory),
        collection_name="document_collection"
    )

    vector_database.add_documents(
        embedded_documents
    )

    # Module 6: Advanced retrieval
    retriever = AdvancedRetriever(
        vector_database=vector_database,
        embedding_generator=embedding_generator,
        top_k=5
    )

    retriever.build_keyword_index(
        chunks
    )

    # Module 7 and 8: Answer generation and validation
    answer_generator = LLMAnswerGenerator()

    return {
        "retriever": retriever,
        "answer_generator": answer_generator,
        "document_count": len(documents),
        "chunk_count": len(chunks),
        "embedded_count": len(embedded_documents)
    }


# Sidebar
with st.sidebar:

    st.header("Document Upload")

    uploaded_files = st.file_uploader(
        "Upload your documents",
        type=["pdf", "txt", "docx", "csv", "xlsx"],
        accept_multiple_files=True
    )

    process_button = st.button(
        "Process Documents",
        type="primary",
        use_container_width=True
    )

    st.divider()

    st.subheader("Supported Formats")

    st.write("📄 PDF")
    st.write("📝 TXT")
    st.write("📘 DOCX")
    st.write("📊 CSV")
    st.write("📈 XLSX")


# Document processing
if process_button:

    if not uploaded_files:

        st.warning("Please upload at least one document.")

    else:

        try:

            with st.spinner(
                "Processing documents... This may take some time."
            ):

                result = process_documents(uploaded_files)

                st.session_state.retriever = result["retriever"]

                st.session_state.answer_generator = (
                    result["answer_generator"]
                )

                st.session_state.processed = True

                st.session_state.chat_history = []

            st.success("Documents processed successfully!")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Documents",
                result["document_count"]
            )

            col2.metric(
                "Chunks",
                result["chunk_count"]
            )

            col3.metric(
                "Embeddings",
                result["embedded_count"]
            )

        except Exception as error:

            st.error(f"Document processing failed: {error}")


# Question answering
st.divider()

st.header("Ask Questions")

if not st.session_state.processed:

    st.info(
        "Upload your documents and click Process Documents "
        "to start asking questions."
    )

else:

    question = st.chat_input(
        "Ask something about your documents..."
    )

    if question:

        try:

            with st.spinner("Searching documents and generating answer..."):

                result = (
                    st.session_state.answer_generator.retrieve_and_answer(
                        question,
                        st.session_state.retriever,
                        top_k=5
                    )
                )

            st.session_state.chat_history.append({
                "question": question,
                "result": result
            })

        except Exception as error:

            st.error(f"Unable to answer the question: {error}")


# Display chat history
for chat in st.session_state.chat_history:

    result = chat["result"]

    with st.chat_message("user"):
        st.write(chat["question"])

    with st.chat_message("assistant"):

        st.write(result["answer"])

        if result["is_context_available"]:

            st.caption(
                "Grounding status: "
                + result["grounding_message"]
            )

            with st.expander("View Source Citations"):

                for citation in result["citations"]:

                    st.markdown(
                        f"**{citation['citation_id']}** — "
                        f"{citation['source']}"
                    )

                    st.write(
                        f"Page: {citation['page_number']}"
                    )

                    st.write(
                        f"Section: {citation['section_title']}"
                    )

                    if "table_index" in citation:

                        st.write(
                            f"Table: {citation['table_index']}"
                        )

            with st.expander("View Retrieved Context"):

                for index, document in enumerate(
                    result["context_used"],
                    start=1
                ):

                    st.markdown(f"**Retrieved Chunk {index}**")

                    st.write(document["content"])

                    st.json(document["metadata"])

                    st.divider()


st.divider()

st.caption(
    "Powered by Python, ChromaDB, Sentence Transformers, "
    "BM25, Streamlit and Google Gemini."
)


import os
import tempfile

import streamlit as st
from dotenv import load_dotenv
from google import genai

from src.document_processor import DocumentProcessor
from src.semantic_retriever import SemanticRetriever
from src.query_expander import QueryExpander
from src.multi_query_retriever import MultiQueryRetriever
from src.bm25_retriever import BM25Retriever
from src.hybrid_retriever import HybridRetriever
from src.parent_child_retriever import ParentChildRetriever
from src.cross_encoder_reranker import CrossEncoderReranker
from src.contextual_compressor import ContextualCompressor
from src.advanced_retrieval_pipeline import AdvancedRetrievalPipeline
from src.advanced_rag_engine import AdvancedRAGEngine


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

load_dotenv()

st.set_page_config(
    page_title="Advanced RAG Chatbot",
    page_icon="🧠",
    layout="wide"
)


# --------------------------------------------------
# GEMINI ADAPTER
# --------------------------------------------------

class GeminiAdapter:
    """Maintain Gemini client and return generated text."""

    def __init__(self, api_key, model_name):
        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name

    def generate_content(self, prompt):
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt
        )

        if not response or not response.text:
            raise ValueError("Gemini returned an empty response.")

        return response.text


# --------------------------------------------------
# RETRIEVER ADAPTERS
# --------------------------------------------------

class MultiQueryAdapter:
    """Adapt MultiQueryRetriever output."""

    def __init__(self, retriever):
        self.retriever = retriever

    def retrieve(self, query, top_k=5):
        result = self.retriever.retrieve(
            query,
            top_k=top_k
        )
        return result["results"]


class HybridAdapter:
    """Adapt HybridRetriever output."""

    def __init__(self, retriever):
        self.retriever = retriever

    def retrieve(self, query, top_k=5):
        result = self.retriever.retrieve(
            query,
            top_k=top_k
        )
        return result["results"]


# --------------------------------------------------
# DOCUMENT PROCESSING
# --------------------------------------------------

def split_documents(documents, max_words=400):
    """Split extracted documents into parent chunks."""

    chunks = []

    for document in documents:
        content = document.get("content", "")

        if not isinstance(content, str) or not content.strip():
            continue

        words = content.split()

        for start in range(0, len(words), max_words):
            text = " ".join(words[start:start + max_words])

            if text.strip():
                chunks.append({
                    "content": text,
                    "metadata": document.get(
                        "metadata", {}
                    ).copy()
                })

    return chunks


def process_uploaded_files(uploaded_files):
    """Extract content from uploaded documents."""

    processor = DocumentProcessor()
    documents = []
    errors = []

    for uploaded_file in uploaded_files:
        suffix = os.path.splitext(
            uploaded_file.name
        )[1].lower()

        temporary_path = None

        try:
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix
            ) as temporary_file:

                temporary_file.write(
                    uploaded_file.getbuffer()
                )

                temporary_path = temporary_file.name

            extracted = processor.process_file(
                temporary_path
            )

            for document in extracted:
                document["metadata"]["source"] = (
                    uploaded_file.name
                )

            documents.extend(extracted)

        except Exception as error:
            errors.append({
                "source": uploaded_file.name,
                "error": str(error)
            })

        finally:
            if (
                temporary_path
                and os.path.exists(temporary_path)
            ):
                os.remove(temporary_path)

    return documents, errors


# --------------------------------------------------
# BUILD ADVANCED RAG PIPELINE
# --------------------------------------------------

def build_rag_engine(
    documents,
    api_key,
    model_name,
    use_reranker,
    top_k
):
    """Build the complete advanced RAG pipeline."""

    # 1. Gemini model adapter.
    llm = GeminiAdapter(
        api_key=api_key,
        model_name=model_name
    )

    # 2. Prepare parent documents.
    parent_documents = split_documents(documents)

    if not parent_documents:
        raise ValueError(
            "No usable text was extracted from the documents."
        )

    # 3. Semantic retrieval.
    semantic_retriever = SemanticRetriever()

    # 4. Query expansion.
    query_expander = QueryExpander(
        model=llm,
        num_queries=3,
        include_original=True
    )

    # 5. Multi-query retrieval.
    multi_query_retriever = MultiQueryRetriever(
        query_expander=query_expander,
        embedding_generator=semantic_retriever,
        vector_database=semantic_retriever,
        top_k=top_k
    )

    multi_query_adapter = MultiQueryAdapter(
        multi_query_retriever
    )

    # 6. BM25 keyword retrieval.
    bm25_retriever = BM25Retriever()

    # 7. Hybrid search using RRF.
    hybrid_retriever = HybridRetriever(
        semantic_retriever=multi_query_adapter,
        bm25_retriever=bm25_retriever,
        top_k=top_k
    )

    hybrid_adapter = HybridAdapter(
        hybrid_retriever
    )

    # 8. Parent-child retrieval.
    parent_child_retriever = ParentChildRetriever(
        child_retriever=hybrid_adapter,
        child_size=200,
        child_overlap=30
    )

    children = parent_child_retriever.add_documents(
        parent_documents
    )

    # 9. Build semantic and BM25 indexes.
    semantic_retriever.fit(children)
    bm25_retriever.fit(children)

    # 10. Optional cross-encoder reranking.
    reranker = None

    if use_reranker:
        reranker = CrossEncoderReranker()

    # 11. Contextual compression.
    compressor = ContextualCompressor(
        relevance_threshold=0.25,
        max_sentences=8
    )

    # 12. Advanced retrieval pipeline.
    retrieval_pipeline = AdvancedRetrievalPipeline(
        retriever=parent_child_retriever,
        reranker=reranker,
        compressor=compressor
    )

    # 13. Final RAG engine.
    return AdvancedRAGEngine(
        retrieval_pipeline=retrieval_pipeline,
        generation_model=llm
    )


# --------------------------------------------------
# STREAMLIT APPLICATION
# --------------------------------------------------

def main():

    st.title("🧠 Advanced RAG Chatbot")

    st.caption(
        "A multi-stage Retrieval-Augmented Generation application "
        "powered by Gemini and advanced retrieval techniques."
    )

    # Gemini configuration.
    api_key = os.getenv("GEMINI_API_KEY")

    model_name = os.getenv(
        "GEMINI_MODEL",
        "gemini-2.5-flash"
    )

    if (
        not api_key
        or api_key == "your_gemini_api_key_here"
    ):
        st.error(
            "Gemini API key not found. "
            "Please configure your .env file."
        )
        st.stop()

    # --------------------------------------------------
    # SIDEBAR
    # --------------------------------------------------

    with st.sidebar:

        st.header("Document Settings")

        uploaded_files = st.file_uploader(
            "Upload your documents",
            type=["pdf", "txt", "docx", "csv", "xlsx"],
            accept_multiple_files=True
        )

        st.divider()

        st.header("Retrieval Settings")

        top_k = st.slider(
            "Number of retrieved documents",
            min_value=1,
            max_value=15,
            value=5
        )

        use_reranker = st.checkbox(
            "Enable Cross-Encoder Reranking",
            value=False
        )

        st.caption(
            "Reranking downloads a pretrained model "
            "the first time it is used."
        )

        st.divider()

        if st.button(
            "Clear Chat",
            use_container_width=True
        ):
            st.session_state.messages = []
            st.rerun()

    # --------------------------------------------------
    # SESSION STATE
    # --------------------------------------------------

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "rag_engine" not in st.session_state:
        st.session_state.rag_engine = None

    if "indexed_files" not in st.session_state:
        st.session_state.indexed_files = []

    if "index_settings" not in st.session_state:
        st.session_state.index_settings = None

    current_files = [
        (file.name, file.size)
        for file in uploaded_files
    ] if uploaded_files else []

    current_settings = (
        top_k,
        use_reranker
    )

    # --------------------------------------------------
    # DOCUMENT INDEXING
    # --------------------------------------------------

    if uploaded_files:

        needs_indexing = (
            current_files != st.session_state.indexed_files
            or current_settings != st.session_state.index_settings
            or st.session_state.rag_engine is None
        )

        if needs_indexing:

            with st.spinner(
                "Processing documents and building retrieval index..."
            ):

                documents, errors = process_uploaded_files(
                    uploaded_files
                )

                for error in errors:
                    st.warning(
                        f"{error['source']}: {error['error']}"
                    )

                if documents:

                    try:
                        engine = build_rag_engine(
                            documents=documents,
                            api_key=api_key,
                            model_name=model_name,
                            use_reranker=use_reranker,
                            top_k=top_k
                        )

                        st.session_state.rag_engine = engine

                        st.session_state.indexed_files = (
                            current_files
                        )

                        st.session_state.index_settings = (
                            current_settings
                        )

                        st.session_state.messages = []

                        st.success(
                            f"Successfully indexed "
                            f"{len(documents)} document sections."
                        )

                    except Exception as error:

                        st.session_state.rag_engine = None

                        st.error(
                            f"Indexing failed: {error}"
                        )

                else:
                    st.session_state.rag_engine = None

                    st.warning(
                        "No usable document content was found."
                    )

    else:

        st.session_state.rag_engine = None
        st.session_state.indexed_files = []
        st.session_state.index_settings = None

    # --------------------------------------------------
    # DISPLAY CHAT HISTORY
    # --------------------------------------------------

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message.get("sources"):

                with st.expander("View retrieved sources"):

                    for source in message["sources"]:

                        st.markdown(
                            f"**{source['source']}**"
                        )

                        st.write(source["content"])

    # --------------------------------------------------
    # CHAT INPUT
    # --------------------------------------------------

    question = st.chat_input(
        "Ask a question about your uploaded documents..."
    )

    if question:

        if st.session_state.rag_engine is None:

            st.warning(
                "Please upload and index documents first."
            )

            st.stop()

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner(
                "Searching documents and generating answer..."
            ):

                try:

                    result = st.session_state.rag_engine.ask(
                        query=question,
                        top_k=top_k
                    )

                    st.markdown(result["answer"])

                    if result["sources"]:

                        with st.expander("View retrieved sources"):

                            for source in result["sources"]:

                                st.markdown(
                                    f"**{source['source']}**"
                                )

                                st.write(source["content"])

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": result["answer"],
                        "sources": result["sources"]
                    })

                except Exception as error:

                    error_message = (
                        f"Something went wrong: {error}"
                    )

                    st.error(error_message)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_message
                    })


# --------------------------------------------------
# ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    main()


import json
from pathlib import Path

import streamlit as st

from src.hybrid_search import HybridSearch
from src.metadata_filter import MetadataFilter
from src.reranker import CrossEncoderReranker


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Advanced Semantic Search Engine",
    page_icon="🔎",
    layout="wide"
)

st.title("🔎 Advanced Semantic Search Engine")

st.markdown(
    """
    Search your document collection using a combination of
    **semantic search, keyword search, hybrid ranking and reranking**.
    """
)


# --------------------------------------------------
# CHECK REQUIRED FILES
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
DOCUMENTS_DIR = BASE_DIR / "documents"

required_files = [
    OUTPUT_DIR / "document_embeddings.npy",
    OUTPUT_DIR / "chunk_metadata.json",
    OUTPUT_DIR / "faiss_index.bin",
    OUTPUT_DIR / "faiss_metadata.json"
]

missing_files = [
    str(file.name)
    for file in required_files
    if not file.exists()
]

if missing_files:
    st.error(
        "Required search files are missing: "
        + ", ".join(missing_files)
    )
    st.info(
        "Run generate_embeddings.py and "
        "build_faiss_index.py before starting the application."
    )
    st.stop()


# --------------------------------------------------
# LOAD SEARCH COMPONENTS
# --------------------------------------------------

@st.cache_resource
def load_search_components():

    hybrid_search = HybridSearch()
    hybrid_search.load_indexes()

    metadata_filter = MetadataFilter()

    reranker = CrossEncoderReranker()

    return hybrid_search, metadata_filter, reranker


try:
    with st.spinner("Loading search models and indexes..."):
        hybrid_search, metadata_filter, reranker = (
            load_search_components()
        )

    st.success("Search engine is ready!")

except Exception as error:
    st.error(f"Could not initialize search engine: {error}")
    st.stop()


# --------------------------------------------------
# SIDEBAR SETTINGS
# --------------------------------------------------

st.sidebar.header("Search Settings")

top_k = st.sidebar.slider(
    "Number of results",
    min_value=1,
    max_value=10,
    value=5
)

enable_reranking = st.sidebar.checkbox(
    "Enable Cross-Encoder Reranking",
    value=True
)

show_scores = st.sidebar.checkbox(
    "Show relevance scores",
    value=True
)

# Read available document sources
metadata_path = OUTPUT_DIR / "chunk_metadata.json"

with open(metadata_path, "r", encoding="utf-8") as file:
    all_chunks = json.load(file)

available_sources = sorted(
    {
        chunk.get("source")
        for chunk in all_chunks
        if chunk.get("source")
    }
)

selected_source = st.sidebar.selectbox(
    "Filter by document source",
    options=["All Sources"] + available_sources
)


# --------------------------------------------------
# SEARCH INPUT
# --------------------------------------------------

st.subheader("Ask your question")

query = st.text_input(
    "Enter a search query",
    placeholder="Example: What is generative artificial intelligence?"
)

search_button = st.button(
    "Search Documents",
    type="primary"
)


# --------------------------------------------------
# SEARCH PIPELINE
# --------------------------------------------------

if search_button:

    if not query.strip():
        st.warning("Please enter a search query.")

    else:

        try:

            with st.spinner("Searching relevant documents..."):

                # Step 1: Hybrid Search
                candidate_count = min(
                    len(all_chunks),
                    max(top_k * 5, 20)
                )

                results = hybrid_search.search(
                    query,
                    top_k=candidate_count
                )

                # Step 2: Metadata Filtering
                if selected_source != "All Sources":

                    results = metadata_filter.filter_results(
                        results,
                        allowed_sources=[selected_source]
                    )

                # Step 3: Rank results
                results = metadata_filter.rank_results(
                    results,
                    top_k=candidate_count
                )

                # Step 4: Cross-Encoder Reranking
                if enable_reranking and results:

                    results = reranker.rerank(
                        query,
                        results,
                        top_k=top_k
                    )

                else:
                    results = results[:top_k]

            # --------------------------------------------------
            # DISPLAY RESULTS
            # --------------------------------------------------

            st.divider()

            st.subheader("Search Results")

            st.write(
                f"Found **{len(results)}** relevant result(s)."
            )

            if not results:
                st.warning(
                    "No matching documents found. "
                    "Try another query or source filter."
                )

            for index, result in enumerate(results, start=1):

                source = result.get("source", "Unknown source")
                chunk_id = result.get("chunk_id", "N/A")
                text = result.get("text", "")

                with st.expander(
                    f"Result {index} — {source}",
                    expanded=(index == 1)
                ):

                    st.markdown("**Document Content**")
                    st.write(text)

                    st.markdown("**Metadata**")
                    st.write(f"Source: {source}")
                    st.write(f"Chunk ID: {chunk_id}")

                    if show_scores:

                        col1, col2, col3 = st.columns(3)

                        with col1:
                            st.metric(
                                "Hybrid RRF Score",
                                f"{result.get('rrf_score', 0):.4f}"
                            )

                        with col2:
                            st.metric(
                                "FAISS Score",
                                f"{result.get('faiss_score', 0):.4f}"
                            )

                        with col3:
                            st.metric(
                                "BM25 Score",
                                f"{result.get('bm25_score', 0):.4f}"
                            )

                        if "rerank_score" in result:
                            st.metric(
                                "Cross-Encoder Score",
                                f"{result['rerank_score']:.4f}"
                            )

        except Exception as error:

            st.error(f"Search failed: {error}")

            st.info(
                "Check that all previous modules are saved, "
                "their required files exist, and the indexes "
                "were generated successfully."
            )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Built with Python, Sentence Transformers, FAISS, "
    "BM25, Reciprocal Rank Fusion, Cross-Encoder and Streamlit."
)

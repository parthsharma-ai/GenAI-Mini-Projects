# Project 7: Advanced RAG

An advanced Retrieval-Augmented Generation (RAG) application that combines multiple retrieval strategies, document processing, reranking, contextual compression, and Gemini-powered answer generation.

## Overview

Traditional RAG systems often rely on a single semantic retrieval strategy. This project explores a more advanced retrieval architecture that combines semantic search, keyword-based search, query expansion, and multiple context optimization techniques.

The application allows users to upload documents and ask questions through a Streamlit interface. Retrieved document context is passed to Google's Gemini model to generate grounded answers.

## Features

- **Advanced Document Processing:** Extracts content from PDF, TXT, DOCX, CSV, and XLSX files.
- **Query Expansion:** Generates alternative search queries using Gemini.
- **Multi-Query Retrieval:** Retrieves documents using multiple query variations.
- **BM25 Keyword Retrieval:** Performs keyword-based document search.
- **Hybrid Search:** Combines semantic and BM25 results using Reciprocal Rank Fusion (RRF).
- **Cross-Encoder Reranking:** Optionally reranks retrieved documents using a pretrained cross-encoder.
- **Parent-Child Retrieval:** Retrieves smaller child chunks and returns their larger parent context.
- **Contextual Compression:** Reduces retrieved text by retaining relevant sentences.
- **Metadata Filtering:** Supports equality, inequality, membership, numeric comparison, and existence filters.
- **Gemini Answer Generation:** Generates answers using retrieved document context.
- **Streamlit Interface:** Provides document upload, chat, retrieval settings, and source display.

## Architecture

```text
                User
                 |
                 v
          Streamlit Interface
                 |
                 v
          Document Processing
                 |
                 v
          Parent-Child Chunking
                 |
        +--------+--------+
        |                 |
        v                 v
   Semantic Search     BM25 Search
        |                 |
        v                 |
   Multi-Query             |
   Retrieval               |
        |                 |
        +--------+--------+
                 |
                 v
          Hybrid Search
                 |
                 v
           RRF Fusion
                 |
                 v
        Parent-Child Retrieval
                 |
                 v
         Cross-Encoder Reranking
                 |
                 v
        Contextual Compression
                 |
                 v
        Metadata Filtering
                 |
                 v
         Advanced RAG Engine
                 |
                 v
          Gemini Generation
                 |
                 v
          Answer + Sources
```

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| Sentence Transformers | Semantic embeddings |
| NumPy | Vector similarity calculations |
| rank-bm25 | Keyword-based retrieval |
| Google Gemini API | Query expansion and answer generation |
| Cross-Encoder | Optional document reranking |
| PyMuPDF | PDF processing |
| python-docx | DOCX processing |
| OpenPyXL | XLSX processing |
| Streamlit | Web application |
| Pytest | Automated testing |

## Project Structure

```text
07-Advanced-RAG/
│
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
│
├── documents/
├── data/
│
├── src/
│   ├── __init__.py
│   ├── document_processor.py
│   ├── query_expander.py
│   ├── multi_query_retriever.py
│   ├── bm25_retriever.py
│   ├── hybrid_retriever.py
│   ├── cross_encoder_reranker.py
│   ├── parent_child_retriever.py
│   ├── contextual_compressor.py
│   ├── advanced_retrieval_pipeline.py
│   ├── semantic_retriever.py
│   └── advanced_rag_engine.py
│
└── tests/
    ├── test_module1.py
    ├── test_module2.py
    ├── test_module3.py
    ├── test_module4.py
    ├── test_module5.py
    ├── test_module6.py
    ├── test_module7.py
    ├── test_module8.py
    ├── test_module9.py
    ├── test_module10.py
    └── test_advanced_rag_engine.py
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/parthsharma-ai/GenAI-Mini-Projects.git
cd GenAI-Mini-Projects/07-Advanced-RAG
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Gemini API

Create a `.env` file in the project directory:

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash
```

Get a Gemini API key from [Google AI Studio](https://aistudio.google.com/).

### 5. Run the application

```bash
streamlit run app.py
```

## Usage

1. Launch the Streamlit application.
2. Upload one or more supported documents.
3. Wait for document processing and indexing.
4. Choose the number of retrieved documents.
5. Optionally enable Cross-Encoder Reranking.
6. Ask questions about the uploaded documents.
7. Review the generated answer and retrieved source passages.

## Running Tests

Run the complete test suite:

```bash
python -m pytest -v
```

Run an individual module's tests:

```bash
python -m pytest tests/test_module9.py -v
```

The project was tested with automated pytest suites across its individual modules. The complete test suite passed during development.

## Retrieval Techniques Explained

### 1. Query Expansion
Gemini generates alternative formulations of the user's question to improve retrieval coverage.

### 2. Multi-Query Retrieval
Multiple query variations are embedded and searched against the semantic document index. Duplicate results are merged.

### 3. BM25
BM25 retrieves documents based on keyword relevance and term frequency.

### 4. Hybrid Search with RRF
Semantic and BM25 rankings are combined using Reciprocal Rank Fusion:

\[
RRF(d)=\sum_{r \in R}\frac{1}{k+rank_r(d)}
\]

### 5. Cross-Encoder Reranking
An optional pretrained cross-encoder scores query-document pairs to improve ranking.

### 6. Parent-Child Retrieval
Smaller child chunks support focused retrieval, while their parent documents provide broader context.

### 7. Contextual Compression
A relevance-based sentence selection process reduces unnecessary context before answer generation.

## Important Implementation Notes

- Semantic embeddings and similarity search are implemented using Sentence Transformers and NumPy with an in-memory index.
- BM25 is maintained as a separate keyword index.
- Metadata filtering currently takes place after retrieval rather than being pushed into the underlying search index.
- The default contextual compressor uses query-term overlap scoring. It is not a separate LLM-based semantic compression model.
- Cross-Encoder reranking is optional and may require downloading pretrained model files on first use.
- The application uses Gemini for query expansion and final answer generation.

## Future Improvements

- Persistent vector database integration.
- Hybrid retrieval with configurable ranking weights.
- Advanced metadata filtering during vector search.
- LLM-based contextual compression.
- Conversation memory and multi-session support.
- Streaming Gemini responses.
- Retrieval evaluation using Recall@K, MRR, and NDCG.
- Improved document ingestion and incremental indexing.

## Author

**Parth Sharma**

GitHub: [parthsharma-ai](https://github.com/parthsharma-ai)

Repository: [GenAI Mini Projects](https://github.com/parthsharma-ai/GenAI-Mini-Projects)

---

*Project 7 — Advanced RAG | GenAI Mini Projects Portfolio*
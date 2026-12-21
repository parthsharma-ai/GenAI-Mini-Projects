
# Document Question Answering System

An AI-powered multi-document question-answering system that extracts information from PDF, TXT, DOCX, CSV, and XLSX files using advanced document processing, hybrid retrieval, vector databases, and Large Language Models.

## Overview

Understanding information across multiple documents, spreadsheets, and large datasets can be time-consuming.

This project addresses that challenge by building an intelligent document question-answering system that allows users to upload multiple documents and ask natural-language questions about their contents.

The system processes document structures, extracts tables, generates semantic embeddings, performs hybrid retrieval, and uses Google Gemini to generate context-aware answers with source citations.

The primary objective is to develop a complete document intelligence pipeline that combines Generative AI, semantic search, information retrieval, and structured data processing.

## Key Features

- **Multi-format Document Support:** Supports PDF, TXT, DOCX, CSV, and XLSX files.
- **Document Structure Extraction:** Identifies document sections, headings, and tables.
- **Intelligent Chunking:** Implements sentence-aware text chunking, overlap management, and table-aware chunking.
- **Semantic Embeddings:** Generates normalized vector embeddings using Sentence Transformers.
- **Vector Database:** Stores document embeddings and metadata using ChromaDB.
- **Hybrid Retrieval:** Combines semantic similarity search and BM25 keyword retrieval.
- **Reciprocal Rank Fusion:** Combines retrieval rankings using weighted RRF.
- **LLM Integration:** Uses Google Gemini for context-aware answer generation.
- **Source Citations:** Displays document names, page numbers, sections, and table references where available.
- **Answer Validation:** Filters low-relevance retrieval results and handles insufficient context.
- **Interactive Interface:** Provides a Streamlit-based document upload and chat interface.

## System Architecture

```text
             DOCUMENT UPLOAD
                    |
                    v
       MULTI-FORMAT DOCUMENT LOADER
                    |
                    v
       DOCUMENT STRUCTURE EXTRACTION
                    |
                    v
        INTELLIGENT TEXT CHUNKING
                    |
                    v
           EMBEDDING GENERATION
                    |
                    v
             CHROMADB STORAGE
                    |
                    v
          ADVANCED RETRIEVAL
             /          \
            /            \
     SEMANTIC SEARCH   BM25 SEARCH
            \            /
             \          /
                    |
                    v
       RECIPROCAL RANK FUSION
                    |
                    v
          RETRIEVED CONTEXT
                    |
                    v
        GEMINI ANSWER GENERATION
                    |
                    v
       CITATIONS AND VALIDATION
                    |
                    v
          STREAMLIT INTERFACE
```

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Document Processing | PyMuPDF, python-docx, openpyxl, CSV |
| Embeddings | Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | ChromaDB |
| Keyword Retrieval | BM25 |
| Hybrid Retrieval | Reciprocal Rank Fusion |
| LLM | Google Gemini API |
| LLM SDK | Google GenAI SDK |
| Frontend | Streamlit |
| Environment Configuration | python-dotenv |
| Testing | Pytest |
| Version Control | Git and GitHub |

## Project Structure

```text
05-Document-Question-Answering-System/
│
├── documents/
│
├── data/
│
├── src/
│   ├── __init__.py
│   ├── document_loader.py
│   ├── structure_extractor.py
│   ├── intelligent_chunker.py
│   ├── embedding_generator.py
│   ├── vector_database.py
│   ├── advanced_retriever.py
│   ├── llm_answer_generator.py
│   └── response_validator.py
│
├── tests/
│   ├── test_module1.py
│   ├── test_module2.py
│   ├── test_module3.py
│   ├── test_module4.py
│   ├── test_module5.py
│   ├── test_module6.py
│   ├── test_module7.py
│   ├── test_module8.py
│   └── test_module10.py
│
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Project Modules

| No. | Module | Description |
|---|---|---|
| 01 | Multi-format Document Loader | Extracts content from five document formats |
| 02 | Document Structure and Table Extraction | Identifies sections, headings, and table structures |
| 03 | Intelligent Text and Table Chunking | Creates context-preserving document chunks |
| 04 | Embedding Generation | Converts document chunks into numerical vectors |
| 05 | Vector Database Management | Stores and retrieves embeddings using ChromaDB |
| 06 | Advanced Retrieval Engine | Combines semantic and BM25 keyword retrieval |
| 07 | LLM-Based Answer Generation | Generates answers using Google Gemini |
| 08 | Source Citation and Answer Validation | Filters retrieval results and generates source citations |
| 09 | Application Interface | Provides document upload and interactive question answering |
| 10 | Testing and End-to-End Integration | Validates the complete document processing pipeline |

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/parthsharma-ai/GenAI-Mini-Projects.git
```

Navigate to Project 5:

```bash
cd GenAI-Mini-Projects/05-Document-Question-Answering-System
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows CMD:

```cmd
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure Gemini API

Create a `.env` file in the project root directory.

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash
```

Obtain an API key from:

https://aistudio.google.com/apikey

Never commit your actual `.env` file to GitHub.

### 5. Run the Application

```bash
streamlit run app.py
```

The Streamlit application will open in your browser.

## Usage Workflow

1. Launch the Streamlit application.
2. Upload one or multiple supported documents.
3. Click **Process Documents**.
4. Wait for document extraction, chunking, embedding generation, and indexing.
5. Enter a natural-language question in the chat interface.
6. The retrieval engine searches the indexed documents.
7. Gemini generates an answer using the retrieved context.
8. Expand the citation section to inspect source references.

## Testing

The project uses Pytest for automated testing.

Run an individual module:

```bash
python -m pytest tests/test_module1.py -v
```

Run the complete test suite:

```bash
python -m pytest -v
```

### Testing Results

**127 automated tests passed.**

Testing covers:

- Document loading and validation.
- Structure and table extraction.
- Intelligent chunking.
- Embedding generation.
- Vector database operations.
- Semantic and keyword retrieval.
- Hybrid ranking.
- Gemini integration through mocked clients.
- Citation generation and response validation.
- End-to-end pipeline integration.

Manual Streamlit testing was also performed, including DOCX and CSV document processing.

## Engineering Highlights

- Modular architecture with independently testable components.
- Separation of document ingestion, retrieval, and answer generation.
- Persistent vector storage using ChromaDB.
- Weighted Reciprocal Rank Fusion for hybrid retrieval.
- Metadata-aware document processing and filtering.
- Configurable chunk sizes, overlap, retrieval limits, and relevance thresholds.
- Automated testing with mocked external AI services.

## Limitations and Future Improvements

- OCR support for scanned PDFs.
- Improved extraction of complex tables and merged spreadsheet cells.
- Persistent user sessions and document management.
- Cross-encoder reranking.
- Claim-level factual verification and citation validation.
- Improved retrieval evaluation using Recall@K, Precision@K, and MRR.
- Support for additional document formats.
- Authentication and multi-user document isolation.

## Learning Outcomes

Through this project, I explored and implemented:

- Multi-format document processing.
- Structured information extraction.
- Semantic embeddings.
- Vector databases and similarity search.
- BM25 keyword retrieval.
- Hybrid retrieval and Reciprocal Rank Fusion.
- Retrieval-Augmented Generation concepts.
- LLM integration and prompt engineering.
- Source attribution and relevance validation.
- Modular software architecture and automated testing.

## Author

**Parth Sharma**

GitHub: https://github.com/parthsharma-ai

---

*Built as part of my hands-on Generative AI learning journey, focusing on understanding and implementing real-world LLM-powered systems.*

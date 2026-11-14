# 🔎 Advanced Semantic Search Engine

An intelligent document retrieval system that combines **Semantic Search, Keyword Search, Hybrid Retrieval, Metadata Filtering, and Cross-Encoder Reranking** to deliver more relevant search results.

## 📌 About the Project

Traditional keyword-based search systems primarily look for exact word matches. However, they can struggle to understand the meaning and context behind a user's query.

This project addresses that limitation by building an advanced search engine that understands semantic similarity while also retaining the precision of keyword-based retrieval.

It combines FAISS vector search and BM25 keyword search using Reciprocal Rank Fusion (RRF), followed by metadata filtering and Cross-Encoder reranking.

The result is a modular document retrieval pipeline that can retrieve relevant information from a collection of text documents.

## 🎯 Why I Built This Project

I built this project to understand how modern information retrieval systems work internally and how different retrieval techniques can be combined to improve search quality.

As I explore Generative AI, Retrieval-Augmented Generation (RAG), and Agentic AI, understanding efficient document retrieval is an important foundation.

Rather than relying on a single search technique, I wanted to implement an end-to-end retrieval pipeline using multiple complementary approaches.

## 🚀 Key Features

- **Document Loading:** Loads text documents and extracts their content and metadata.
- **Text Chunking:** Splits large documents into smaller, manageable chunks with overlapping context.
- **Embedding Generation:** Converts text chunks into dense semantic vectors using Sentence Transformers.
- **FAISS Vector Search:** Performs similarity search over document embeddings.
- **BM25 Keyword Search:** Retrieves documents based on keyword relevance.
- **Hybrid Search:** Combines vector and keyword rankings using Reciprocal Rank Fusion.
- **Metadata Filtering:** Filters results based on document sources and metadata.
- **Cross-Encoder Reranking:** Re-evaluates retrieved query-document pairs to improve result ordering.
- **Interactive UI:** Provides a Streamlit interface for searching and exploring retrieved documents.

## 🏗️ System Architecture

```text
                User Search Query
                        |
                        v
              Document Retrieval
                        |
             +----------+----------+
             |                     |
             v                     v
       FAISS Vector Search    BM25 Keyword Search
             |                     |
             +----------+----------+
                        |
                        v
               Hybrid Search (RRF)
                        |
                        v
               Metadata Filtering
                        |
                        v
             Cross-Encoder Reranking
                        |
                        v
                Ranked Results
                        |
                        v
                 Streamlit UI
```

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Embeddings | Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database / Index | FAISS |
| Keyword Retrieval | BM25 |
| Hybrid Retrieval | Reciprocal Rank Fusion |
| Reranking | Cross-Encoder |
| Data Processing | NumPy, Pandas |
| Dimensionality Reduction | Scikit-learn |
| Visualization | Matplotlib |
| User Interface | Streamlit |
| Testing | Pytest |

## 📂 Project Structure

```text
03-Advanced-Semantic-Search-Engine/
│
├── documents/
│   ├── artificial_intelligence.txt
│   ├── machine_learning.txt
│   └── generative_ai.txt
│
├── src/
│   ├── document_loader.py
│   ├── text_chunker.py
│   ├── embedding_manager.py
│   ├── vector_store.py
│   ├── bm25_search.py
│   ├── hybrid_search.py
│   ├── metadata_filter.py
│   └── reranker.py
│
├── outputs/
│   ├── document_embeddings.npy
│   ├── chunk_metadata.json
│   ├── faiss_index.bin
│   └── faiss_metadata.json
│
├── tests/
│
├── generate_embeddings.py
├── build_faiss_index.py
├── search_test.py
├── bm25_search_test.py
├── hybrid_search_test.py
├── filtered_search_test.py
├── reranked_search_test.py
│
├── test_module1.py
├── test_module2.py
├── test_module3.py
├── test_module4.py
├── test_module5.py
├── test_module6.py
├── test_module7.py
│
├── app.py
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/parthsharma-ai/GenAI-Mini-Projects.git
```

### 2. Navigate to the project

```bash
cd GenAI-Mini-Projects/03-Advanced-Semantic-Search-Engine
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows CMD:

```cmd
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Generate embeddings

```bash
python generate_embeddings.py
```

### 7. Build the FAISS index

```bash
python build_faiss_index.py
```

### 8. Launch the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🔍 How the Search Pipeline Works

### 1. Document Loading and Chunking

Documents are loaded from the documents directory and divided into smaller overlapping text chunks.

This makes retrieval more focused and helps preserve context between neighboring chunks.

### 2. Embedding Generation

Each chunk is converted into a 384-dimensional vector using the Sentence Transformers model:

`sentence-transformers/all-MiniLM-L6-v2`

These embeddings represent the semantic meaning of the text.

### 3. FAISS Vector Search

FAISS performs similarity search over the stored document vectors.

The implementation uses normalized embeddings with inner-product similarity, which corresponds to cosine similarity for normalized vectors.

### 4. BM25 Keyword Search

BM25 is a probabilistic keyword-ranking technique that evaluates how relevant document terms are to a search query.

It complements semantic retrieval by identifying important keyword matches.

### 5. Hybrid Search Using RRF

Reciprocal Rank Fusion combines the rankings from FAISS and BM25.

The RRF formula is:

\[
RRF(d)=\sum_{r \in R}\frac{1}{k+rank_r(d)}
\]

Where:

- \(d\) = retrieved document
- \(R\) = individual ranking systems
- \(k\) = ranking constant
- \(rank_r(d)\) = rank of document in a retrieval system

This allows multiple retrieval systems to contribute to a combined ranking.

### 6. Metadata Filtering

Retrieved chunks can be filtered based on their document source and other available metadata.

### 7. Cross-Encoder Reranking

A Cross-Encoder evaluates the query and retrieved text together to produce a relevance score.

Unlike bi-encoder embeddings, it jointly processes the query-document pair, allowing more detailed relevance evaluation.

## 🌍 Real-World Applications

This retrieval architecture can serve as a foundation for:

- **Retrieval-Augmented Generation (RAG):** Retrieve relevant context before passing it to an LLM.
- **Enterprise Document Search:** Search across company reports, manuals, and internal documentation.
- **Knowledge Management Systems:** Find relevant information from large collections of documents.
- **AI Research Assistants:** Retrieve relevant research material based on natural-language queries.
- **Customer Support Systems:** Find relevant solutions from product documentation and FAQs.
- **Agentic AI Systems:** Provide retrieval capabilities to AI agents that need access to external knowledge.

## 🧪 Testing

The project includes individual test modules for its core components.

Run the available module tests using:

```bash
python -m pytest -v
```

The tests cover document loading, chunking, embedding generation, vector retrieval, keyword retrieval, hybrid ranking, filtering, and reranking.

## ⚠️ Limitations

- The current implementation primarily supports text documents.
- Search quality depends on document quality, chunking strategy, and embedding model selection.
- Cross-Encoder reranking introduces additional computational cost and latency.
- The current FAISS `IndexFlatIP` implementation performs exact similarity search rather than approximate nearest-neighbor search.
- The system is a retrieval engine, not a complete RAG application; it does not generate answers using an LLM.

## 🔮 Future Improvements

- Add PDF, DOCX, and web-page ingestion.
- Integrate the retrieval pipeline with an LLM to build a complete RAG system.
- Add conversational memory and multi-turn retrieval.
- Implement advanced metadata and date-based filtering.
- Experiment with different embedding and reranking models.
- Add persistent and incremental document indexing.
- Evaluate retrieval quality using Precision@K, Recall@K, MRR, and NDCG.
- Explore scalable approximate-nearest-neighbor indexing.

## 💡 Key Learnings

Through this project, I explored:

- How text is transformed into semantic embeddings.
- How vector databases and similarity search work.
- How BM25 differs from semantic retrieval.
- How hybrid retrieval combines complementary ranking approaches.
- How Reciprocal Rank Fusion works.
- How metadata filtering improves retrieval control.
- How Cross-Encoders improve the ordering of retrieved results.
- How to integrate multiple AI/ML components into an interactive application.

## 👨‍💻 Author

**Parth Sharma**

B.E. – Information Science and Engineering

Interests: Artificial Intelligence, Machine Learning, Generative AI, Agentic AI, and Retrieval-Augmented Generation.

GitHub: https://github.com/parthsharma-ai

---

⭐ If you find this project interesting, feel free to explore the repository and share your feedback!
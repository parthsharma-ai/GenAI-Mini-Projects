# 💬 RAG-Based Conversational Chatbot

A conversational Retrieval-Augmented Generation (RAG) chatbot that allows users to upload documents and ask questions about their content using Google's Gemini models. It combines semantic search, vector databases, intelligent document processing and conversation memory to deliver context-aware, document-grounded responses.

The system supports multiple document formats, maintains independent chat sessions, understands follow-up questions and provides source citations for retrieved information.

---

## 🚀 Project Overview

Large Language Models can generate useful responses, but they may lack access to private, domain-specific or recently updated information.

This project addresses that limitation through Retrieval-Augmented Generation (RAG).

Users can upload their own documents, which are processed, divided into smaller chunks, converted into vector embeddings and stored in ChromaDB. When a question is asked, the system retrieves relevant document chunks and provides them as context to Gemini for generating an answer.

Unlike a basic document question-answering system, this chatbot also maintains conversational history and rewrites follow-up questions to make retrieval more context-aware.

## ✨ Key Features

- **Multi-format Document Support:** Upload PDF, TXT, DOCX, CSV and XLSX files.
- **Intelligent Text Chunking:** Splits documents into manageable chunks while preserving metadata and contextual overlap.
- **Semantic Search:** Uses Sentence Transformers to generate embeddings and retrieve semantically relevant document content.
- **Vector Database:** Stores and retrieves document embeddings using ChromaDB.
- **Conversational Memory:** Maintains conversation history separately for each chat session.
- **Follow-up Query Rewriting:** Converts context-dependent follow-up questions into standalone queries using Gemini.
- **History-Aware Retrieval:** Uses conversational context when retrieving relevant document information.
- **Context Building:** Combines retrieved chunks into structured prompts while respecting context limits.
- **Source Citations:** Provides references to the source documents and available document metadata.
- **Response Validation:** Checks answer and citation structure against retrieved document sources.
- **Multiple Chat Sessions:** Create, rename, switch between and delete independent conversations.
- **Interactive Interface:** Built using Streamlit.

## 🏗️ System Architecture

```text
              USER
                |
                v
        STREAMLIT CHAT UI
                |
                v
        CONVERSATION MEMORY
                |
                v
          QUERY REWRITER
                |
                v
       HISTORY-AWARE RETRIEVER
                |
                v
         QUERY EMBEDD
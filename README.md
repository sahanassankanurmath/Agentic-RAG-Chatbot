# Agentic-RAG-Chatbot : Open Knowledge assistant
Agentic RAG chatbot for PDF question answering with LangChain, FAISS, Gemini/OpenAI, source citations, reasoning trace, and Streamlit UI.
# Open Knowledge Assistant
An enterprise-style Agentic RAG chatbot that allows users to upload PDF documents, build a semantic knowledge base, and ask natural-language questions with source citations.

## Features
- Multi-PDF upload and indexing
- PDF text extraction with page-level metadata
- Overlapping document chunking
- Semantic embeddings using sentence-transformers/all-MiniLM-L6-v2
- FAISS vector database for similarity search
- LangChain-powered retrieval workflow
- Gemini and OpenAI LLM support
- Multi-key Gemini API rotation
- Source citations with PDF name and page number
- Reasoning trace panel
- Optional DuckDuckGo web fallback
- Production-style Streamlit interface

## Tech Stack
- Python
- Streamlit
- LangChain
- FAISS
- SentenceTransformers
- PyPDF2
- Gemini API
- OpenAI API
- DuckDuckGo Search

## Architecture
PDF Upload → Text Extraction → Chunking → Embeddings → FAISS Vector Store → LangChain Retriever → LLM Answer Generation → Citations + Reasoning Trace

## Setup

```
git clone https://github.com/your-username/open-knowledge-assistant.git
cd open-knowledge-assistant
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env

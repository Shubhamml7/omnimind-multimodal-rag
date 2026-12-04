# OmniMind: Multimodal RAG Assistant

Ask questions across PDFs, text notes, voice recordings and videos. Every answer cites its source (page number or timestamp).

## Features
- PDF, text, voice and video ingestion
- Timestamped transcription with Gemini
- Semantic search with BGE embeddings and ChromaDB
- Grounded answers with source citations and an "I don't know" fallback
- Streamlit interface with dashboard, chat and library

## Tech stack
Python, Streamlit, ChromaDB, Sentence-Transformers (BGE), PyMuPDF, Gemini API

## Run locally
1. `git clone https://github.com/Shubhamml7/omnimind-multimodal-rag.git`
2. `python -m venv venv` then `venv\Scripts\activate`
3. `pip install -r requirements.txt`
4. Create a `.env` file with `GEMINI_API_KEY=your_key`
5. `streamlit run app.py`

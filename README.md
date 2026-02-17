# RAG-QnA-System

A Retrieval-Augmented Generation (RAG) based question answering system that allows users to upload documents (PDF/TXT) and ask questions. The system retrieves relevant document chunks using FAISS vector search and generates grounded answers using a locally hosted Large Language Model (Qwen2-7B) via llama.cpp. A Flask web interface is provided for interaction.

## Features

- Upload and process PDF/TXT documents  
- Automatic chunking and embedding generation  
- Semantic search using FAISS  
- Local LLM inference using Qwen2-7B (llama.cpp)  
- Web interface for document-based Q&A  
- Optional web search fallback  
- Query logging using SQLite  

## Architecture Overview

1. Load and chunk documents  
2. Generate embeddings for chunks  
3. Store and retrieve vectors using FAISS  
4. Retrieve relevant context for a user query  
5. Generate answer using a local LLM  

## Tech Stack

- Python, Flask  
- LangChain  
- FAISS  
- HuggingFace MiniLM embeddings  
- llama.cpp with Qwen2-7B-Instruct  
- SQLite  

## Project Structure


RAG-QnA-System/
├── app.py
├── rag_system.py
├── templates/
│ └── index.html
├── .gitignore
└── README.md


## Running Locally

```bash
python -m venv rag_env
rag_env\Scripts\activate
pip install -r requirements.txt
python app.py 
```

Open http://127.0.0.1:5000 in your browser.


## Use Cases

- Document-based question answering  
- Personal knowledge base  
- Learning RAG pipelines and vector search  
- Experimenting with local LLM deployment  

## Future Improvements

- Source citations in responses  
- Better retrieval filtering  
- Chat history support  
- Improved UI  
- Containerization with Docker  


# Mini Agentic RAG System

A domain knowledge QA system using Retrieval-Augmented Generation with agent-based reasoning and self-reflection.

## Features

- 📚 Document chunking and embedding with Sentence Transformers
- 🔍 Local FAISS vector store for efficient retrieval
- 🤖 Agentic workflow with tool calling using Agno framework
- 🧠 Self-reflection and critique for accurate answers
- 🎯 Retrieval-based grounding to minimize hallucination
- 🚀 FastAPI REST API and CLI interface

## Installation

1. Clone the repository
2. Ensure you have Python 3.10+ installed
3. Create a virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

4. Install dependencies:
```bash
pip install -r requirements.txt
```

5. Set up environment variables:
```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

## Quick Start

### 1. Add Documents
Place your PDF, DOCX, or TXT files in the `documents/` folder.

### 2. Index Documents
```bash
python main.py index
```

### 3. Start CLI Chat
```bash
python main.py chat
```

### 4. Start API Server
```bash
python main.py serve
```

Then test the API:
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the main topic of the documents?"}'
```

## Architecture

- **Document Processor**: Chunks and embeds documents
- **FAISS Vector Store**: Stores and retrieves document embeddings
- **Retriever Tool**: Fetches relevant context
- **Critic Agent**: Reviews and validates answers
- **Main Agent**: Orchestrates retrieval and generation
- **API/CLI**: User interfaces

## Project Structure

```
AgenticRag/
├── src/
│   ├── document_processor.py  # Document chunking & embedding
│   ├── vector_store.py        # FAISS vector store
│   ├── retriever.py            # Retrieval logic
│   ├── agent.py                # Agentic RAG with Agno
│   ├── critic.py               # Self-reflection critic
│   └── config.py               # Configuration
├── api/
│   └── server.py               # FastAPI server
├── cli/
│   └── chat.py                 # CLI interface
├── documents/                  # Place your documents here
├── main.py                     # Entry point
└── requirements.txt
```

## License

MIT

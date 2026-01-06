# RAG Project ✅

A minimal Retrieval-Augmented Generation (RAG) example using local PDF files, Ollama embeddings & LLM, and Chroma vector store. This repository ingests PDFs from `Data/`, splits text into chunks, embeds them, stores vectors in Chroma, and runs a simple retrieval + answer pipeline.

---

## 🔧 Features

- Load PDF files (uses `UnstructuredPDFLoader`, falls back to `PyPDFLoader` when needed)
- Split documents with `RecursiveCharacterTextSplitter`
- Produce embeddings with Ollama (`nomic-embed-text`)
- Store vectors with Chroma
- Retrieve using `MultiQueryRetriever` + `ChatOllama` LLM

---

## ⚙️ Requirements

- Python 3.11+ recommended
- Dependencies: listed in `requirements.txt`
  - Example: `pip install -r requirements.txt`
- Optional / external:
  - Poppler (required by Unstructured on some systems for PDF partitioning)
  - Ollama (daemon/service for embeddings & LLMs)

---

## 🚀 Quick start

1. Install Python dependencies:

```bash
pip install -r requirements.txt
```

2. Ensure Ollama is available and running (if you plan to use Ollama embeddings/LLM):

- Install ollama from https://ollama.com/
- Start Ollama (if needed) and pull the embedding model used in the script:

```bash
ollama pull nomic-embed-text
```

3. Put PDFs into `Data/` (the script will pick the first `*.pdf` found by default).

4. Run the script:

```bash
python rag.py
```

The script will:
- Locate a PDF inside `Data/`,
- Try `UnstructuredPDFLoader` (if Poppler is available), otherwise fall back to `PyPDFLoader`,
- Split into chunks, create embeddings and build a Chroma vector store, and
- Run a sample RAG retrieval and print an example answer.

---



## 💡 Usage (simple)

- Put PDFs in `Data/` (script picks the first `*.pdf`) or set `doc_path` to a specific file.
- Run the script: `python rag.py` (ensure Ollama is running if using embeddings/LLM).
- For quick testing, call `ask("your question")` in the script or edit the example query.

---


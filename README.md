# Local RAG Assistant (LangChain + ChromaDB + Gemini / Ollama)

A local Retrieval-Augmented Generation (RAG) web app built with **Streamlit**, **LangChain**, and **ChromaDB**. It supports ingesting folders of mixed documents (`.pdf`, `.txt`, `.md`, `.docx`) and switching between **Google Gemini API** and **100% local Ollama** models.

## Project Structure

- `app.py` — Streamlit web UI (upload files, switch Gemini/Ollama, rebuild index, chat with source citations)
- `rag_pipeline.py` — Document loaders, chunking, embeddings, ChromaDB vector store, and retrieval/generation chain
- `config.py` — Environment-based configuration (`RAGConfig`)
- `ingest.py` — Optional CLI script to index `./documents` into `./chroma_db`
- `documents/` — Drop your `.pdf`, `.txt`, `.md`, and `.docx` files here (includes `sample_rag_guide.md` to test right away)

## Setup

1. Activate the virtual environment:
   ```bash
   source .venv/bin/activate
   ```
2. Copy `.env.example` to `.env` and fill in your settings:
   ```bash
   cp .env.example .env
   ```
   - **For Gemini**: Set `GEMINI_API_KEY` from [Google AI Studio](https://aistudio.google.com/).
   - **For Ollama (100% offline)**: Install [Ollama](https://ollama.com/), start it, and pull the default models:
     ```bash
     ollama pull llama3.2
     ollama pull nomic-embed-text
     ```

## Run the Web UI

```bash
streamlit run app.py
```

Then in the sidebar:
1. Choose **Google Gemini API** or **Ollama (100% Local)**.
2. Upload additional documents (or use the files already in `./documents`).
3. Click **Index / Rebuild Knowledge Base**.
4. Ask questions in the chat box!

## Optional CLI Indexing

You can also index `./documents` from the command line:

```bash
python ingest.py --provider gemini
# or
python ingest.py --provider ollama
```

> Note: Gemini and Ollama store their vector indexes separately in `./chroma_db/gemini` and `./chroma_db/ollama` so their embedding dimensions never conflict.

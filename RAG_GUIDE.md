# Understanding Your Local RAG System

This guide explains how **Retrieval-Augmented Generation (RAG)** works, what each tool in your project does, and how all the files in `/Users/dickinson/RAG` connect together.

---

## 1. What is RAG? (The Open-Book Exam Analogy)

Normally, an AI model like Llama or Gemini answers questions from **memory** (what it learned during training) — like taking a **closed-book exam**. It doesn't know about your private PDFs, notes, or Word docs.

**RAG turns it into an open-book exam:**
1. Before you ask anything, your documents are broken into small paragraphs and indexed in a searchable database.
2. When you ask a question, the system **looks up the most relevant paragraphs** from your documents.
3. It hands those paragraphs + your question to the AI model and says: *"Answer using ONLY this text."*

You don't have to retrain the model, and your private files stay on your computer.

---

## 2. How the Pipeline Works (Visual Overview)

```mermaid
flowchart LR
    subgraph Indexing["Phase 1: Indexing (Run when docs change)"]
        D["Your Files (PDF, TXT, MD, DOCX)"] --> L["1. Load Text"]
        L --> S["2. Split into Chunks (1000 chars, 200 overlap)"]
        S --> E1["3. Embedding Model (nomic-embed-text)"]
        E1 --> DB[("4. ChromaDB (./chroma_db)")]
    end

    subgraph Querying["Phase 2: Asking a Question"]
        Q["Your Question"] --> E2["Embedding Model (nomic-embed-text)"]
        E2 --> R["Search ChromaDB (Top-K closest chunks)"]
        DB -.-> R
        R --> P["Prompt: Context + Question"]
        Q --> P
        P --> LLM["Chat Model (llama3.2 or Gemini)"]
        LLM --> A["Grounded Answer + Source Citations"]
    end
```

---

## 3. Why You Need TWO Different Models

When using Ollama (or Gemini), you'll notice two model names in `.env`:

| Role | Ollama Default | Gemini Default | What It Does |
| :--- | :--- | :--- | :--- |
| **Embedding Model** | `nomic-embed-text` | `models/gemini-embedding-001` | Turns text into a list of numbers (a **vector**) representing its *meaning*. Used to **search** for relevant chunks. Does **not** chat. |
| **Chat / LLM Model** | `llama3.2` | `gemini-2.5-flash` | Reads the retrieved chunks and your question, then **writes the answer** in plain English. |

> **Why separate `chroma_db/ollama` and `chroma_db/gemini`?**
> Different embedding models output vectors of different lengths (dimensions). Keeping each provider's database in its own folder prevents errors when you switch between Gemini and Ollama.

---

## 4. What Each Tool in Your Stack Does

- **Ollama** — A local model runner on your Mac (`http://localhost:11434`). It is **not** a model itself; it's the engine that downloads and runs open-source models like `llama3.2` and `nomic-embed-text` 100% offline.
- **ChromaDB** — A lightweight, local **vector database** saved in `./chroma_db`. Instead of matching exact keywords like Ctrl+F, it matches **meaning** (e.g., searching *"cost"* can find chunks about *"pricing"*).
- **LangChain** — The glue code in Python that connects document loaders (`pypdf`, `docx2txt`), text splitters, ChromaDB, and the AI model into a clean pipeline.
- **Streamlit** — Turns your Python script (`app.py`) into a local web app with a chat box, file uploader, and sidebar controls.

---

## 5. How Your Project Files Map Together

| File / Folder | Purpose |
| :--- | :--- |
| `documents/` | Drop your `.pdf`, `.txt`, `.md`, and `.docx` files here (or upload them in the web UI). |
| `.env` | Stores your active settings (`RAG_PROVIDER=ollama`, model names, chunk sizes, API key if using Gemini). |
| `config.py` | Reads `.env` and packages all settings into a `RAGConfig` object. |
| `rag_pipeline.py` | The core engine: `load_documents()` reads files, `ingest_documents()` chunks & embeds them into ChromaDB, and `query_rag()` retrieves top chunks and asks the LLM. |
| `app.py` | The Streamlit web UI. Calls `ingest_documents()` when you click **Index / Rebuild** and `query_rag()` when you send a chat message. |
| `ingest.py` | Optional command-line tool to index `./documents` without opening the web UI. |
| `chroma_db/` | Auto-created folder where ChromaDB stores your vector index on disk so you don't have to re-index every time you restart the app. |
| `.venv/` | Isolated Python environment containing all installed libraries from `requirements.txt`. |

---

## 6. What the Settings in the Sidebar Mean

- **Chunk Size (`1000`)**: How many characters go into each piece of text.
  - *Smaller (300–500)* → Better for short, specific facts (dates, names, definitions).
  - *Larger (1000–2000)* → Better for summaries and topics that need surrounding context.
- **Chunk Overlap (`200`)**: How many characters are repeated between adjacent chunks so a sentence or idea isn't cut in half at a boundary.
- **Top-K Chunks (`4`)**: How many matching chunks ChromaDB hands to the LLM for each question. More chunks = more context, but slower responses.
- **Temperature (`0.2`)**: Controls creativity (`0.0` = strictly factual and deterministic, `1.0` = more creative). Low values like `0.0–0.3` are best for RAG so the model sticks to your documents.

---

## 7. Quick Workflow Recap

1. **Add files** to `documents/` (or upload in the Streamlit sidebar).
2. **Click "Index / Rebuild Knowledge Base"** → runs Phase 1 (Load → Split → Embed → Save to `chroma_db/`).
3. **Ask a question in chat** → runs Phase 2 (Embed question → Find Top-K chunks → Ask `llama3.2` → Show answer + expandable **Sources**).
4. **Only re-index** when you add/remove documents, change chunk settings, or switch between Ollama and Gemini.

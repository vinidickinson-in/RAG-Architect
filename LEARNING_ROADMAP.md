# RAG Learning Roadmap (Hands-On Progression)

A step-by-step path from **Basic RAG** to **Production / Agentic RAG**. We'll go through these one by one — understanding the concept first, then implementing it directly in this project.

## Roadmap Overview

```mermaid
flowchart LR
    S0["0. Basic RAG (Done)"] --> S1["1. Conversational Memory"]
    S1 --> S2["2. Hybrid Search (Vector + BM25)"]
    S2 --> S3["3. Reranking"]
    S3 --> S4["4. Smarter Chunking & Metadata"]
    S4 --> S5["5. RAG Evaluation"]
    S5 --> S6["6. Agentic RAG (LangGraph)"]
```

---

## Stage 0: Basic RAG Foundation ✅
- [x] Understand Indexing vs. Retrieval & Generation
- [x] Load mixed document formats (`.pdf`, `.txt`, `.md`, `.docx`)
- [x] Split text with `chunk_size` and `chunk_overlap`
- [x] Embed chunks into local ChromaDB (`nomic-embed-text` / Gemini)
- [x] Retrieve Top-K chunks and generate grounded answers with citations

---

## Stage 1: Conversational Memory & Query Rewriting
- [ ] **Problem it solves:** Follow-up questions like *"What are its limitations?"* fail in vector search because ChromaDB doesn't know what *"it"* refers to.
- [ ] **Concepts to learn:** Chat history injection, standalone query condensation / rewriting, token-window management.
- [ ] **Hands-on upgrade:** Update `query_rag()` in `rag_pipeline.py` to accept recent chat history from `app.py` and rewrite follow-up questions before searching ChromaDB.

---

## Stage 2: Hybrid Search (Vector + Keyword / BM25)
- [ ] **Problem it solves:** Vector search captures meaning (*"pricing"* ↔ *"cost"*), but can miss exact strings like error codes (`ERR_402`), part numbers, or proper nouns.
- [ ] **Concepts to learn:** Sparse retrieval (BM25 / TF-IDF), dense retrieval (embeddings), Reciprocal Rank Fusion (RRF) for merging results.
- [ ] **Hands-on upgrade:** Combine ChromaDB vector search with a BM25 keyword retriever and tune the weighting slider in the sidebar.

---

## Stage 3: Reranking (Two-Stage Retrieval)
- [ ] **Problem it solves:** Fast vector search can rank loosely related chunks above the exact answer.
- [ ] **Concepts to learn:** Bi-encoders (fast embedding search) vs. Cross-encoders (deep pair scoring), recall vs. precision tradeoff.
- [ ] **Hands-on upgrade:** Retrieve Top-15 candidates first, then rerank them down to the best Top-4 before passing context to the LLM.

---

## Stage 4: Smarter Chunking, Metadata & Complex Docs
- [ ] **Problem it solves:** Fixed character splits break tables, code blocks, and headings in half; searching all files mixes unrelated topics.
- [ ] **Concepts to learn:** Markdown/header-aware splitting, semantic chunking, Parent-Document Retrieval (small chunks for search, larger parent chunks for LLM), metadata filtering (filter by filename/folder/date).
- [ ] **Hands-on upgrade:** Add a file/source filter in the Streamlit sidebar and structure-aware splitting for Markdown/PDFs.

---

## Stage 5: RAG Evaluation (Measuring Quality)
- [ ] **Problem it solves:** Without metrics, you're guessing whether changing chunk size, Top-K, or models actually improved answers.
- [ ] **Concepts to learn:**
  - *Retrieval metrics:* Context Precision, Context Recall
  - *Generation metrics:* Faithfulness (hallucination check), Answer Relevance
  - LLM-as-a-Judge & evaluation frameworks (`RAGAS`, `DeepEval`)
- [ ] **Hands-on upgrade:** Create a small Q&A test set (`eval_dataset.json`) and an `evaluate.py` script that scores your pipeline automatically.

---

## Stage 6: Agentic RAG (with LangGraph)
- [ ] **Problem it solves:** Basic RAG always runs the exact same 1-shot search, even when the retrieved chunks are irrelevant or the question needs multiple lookups.
- [ ] **Concepts to learn:** Corrective RAG (grade retrieved docs → rewrite query & retry if poor), Self-RAG (verify answer against context), routing between tools/collections.
- [ ] **Hands-on upgrade:** Replace the linear chain with a stateful **LangGraph** workflow that grades relevance and retries weak searches automatically.

---

## Progress Log

| Stage | Status | Notes |
| :--- | :--- | :--- |
| 0. Basic RAG | ✅ Complete | Built `rag_pipeline.py`, `app.py`, `config.py`, `ingest.py`, and `RAG_GUIDE.md` |
| 1. Conversational Memory | ⬜ Next | — |
| 2. Hybrid Search | ⬜ Pending | — |
| 3. Reranking | ⬜ Pending | — |
| 4. Smarter Chunking & Metadata | ⬜ Pending | — |
| 5. RAG Evaluation | ⬜ Pending | — |
| 6. Agentic RAG | ⬜ Pending | — |

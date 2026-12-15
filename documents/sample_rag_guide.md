# Basic RAG System Overview

Retrieval-Augmented Generation (RAG) allows an AI model to answer questions using your specific documents without retraining the model.

## Two Main Phases

1. **Indexing (Ingestion)**: Load documents (PDF, TXT, Markdown, DOCX), split them into overlapping chunks, convert those chunks into numerical vector embeddings, and store them in a local ChromaDB vector database.
2. **Retrieval & Generation**: Convert the user's question into an embedding, retrieve the top-K most relevant chunks from ChromaDB, and pass both the retrieved context and the question to the LLM to generate a grounded answer.

## Key Tuning Tips

- **Chunk size**: Larger chunks (1000–2000 characters) provide more surrounding context, while smaller chunks (300–500 characters) improve precision for specific fact lookups.
- **Chunk overlap**: Setting overlap (e.g., 200 characters) preserves context across chunk boundaries.
- **Persistent storage**: Storing embeddings on disk (`./chroma_db`) means you only need to re-index when your documents change.

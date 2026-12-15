"""CLI helper to ingest documents from ./documents into ChromaDB."""

from __future__ import annotations

import argparse

from config import DOCUMENTS_DIR, RAGConfig
from rag_pipeline import ingest_documents


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents into the local ChromaDB vector store.")
    parser.add_argument(
        "--provider",
        choices=["gemini", "ollama"],
        default=None,
        help="Embedding provider to use (defaults to RAG_PROVIDER in .env or 'gemini').",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="Chunk size in characters.",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=None,
        help="Chunk overlap in characters.",
    )
    args = parser.parse_args()

    config = RAGConfig()
    if args.provider:
        config.provider = args.provider
    if args.chunk_size:
        config.chunk_size = args.chunk_size
    if args.chunk_overlap:
        config.chunk_overlap = args.chunk_overlap

    print(f"Ingesting documents from {DOCUMENTS_DIR} using provider '{config.provider}'...")
    result = ingest_documents(config, rebuild=True)
    print(f"Loaded {len(result.files_loaded)} file(s): {', '.join(result.files_loaded)}")
    if result.files_failed:
        print("Failed files:")
        for name, err in result.files_failed:
            print(f"  - {name}: {err}")
    print(f"Indexed {result.total_chunks} chunks into {result.persist_directory}")


if __name__ == "__main__":
    main()

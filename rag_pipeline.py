from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from langchain_chroma import Chroma
from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import DOCUMENTS_DIR, RAGConfig, SUPPORTED_EXTENSIONS

SYSTEM_PROMPT = """Answer the user's question based ONLY on the following context.
If the answer is not in the context, say "I don't have enough information in the provided documents."
Be concise and accurate, and cite the source filenames when helpful.

Context:
{context}

Question:
{question}
"""


@dataclass
class IngestResult:
    files_loaded: list[str]
    files_failed: list[tuple[str, str]]
    total_documents: int
    total_chunks: int
    persist_directory: Path


@dataclass
class QueryResult:
    answer: str
    sources: list[Document]


def _load_single_file(file_path: Path) -> list[Document]:
    ext = file_path.suffix.lower()
    if ext == ".pdf":
        loader = PyPDFLoader(str(file_path))
    elif ext in {".txt", ".md"}:
        loader = TextLoader(str(file_path), encoding="utf-8", autodetect_encoding=True)
    elif ext == ".docx":
        loader = Docx2txtLoader(str(file_path))
    else:
        raise ValueError(f"Unsupported file extension: {ext}")

    docs = loader.load()
    for doc in docs:
        doc.metadata["source_name"] = file_path.name
        doc.metadata["source_path"] = str(file_path)
    return docs


def list_supported_files(documents_dir: Path = DOCUMENTS_DIR) -> list[Path]:
    if not documents_dir.exists():
        return []
    return sorted(
        p
        for p in documents_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS and not p.name.startswith(".")
    )


def load_documents(documents_dir: Path = DOCUMENTS_DIR) -> tuple[list[Document], list[str], list[tuple[str, str]]]:
    files = list_supported_files(documents_dir)
    all_docs: list[Document] = []
    loaded: list[str] = []
    failed: list[tuple[str, str]] = []

    for file_path in files:
        try:
            docs = _load_single_file(file_path)
            all_docs.extend(docs)
            loaded.append(file_path.name)
        except Exception as exc:
            failed.append((file_path.name, str(exc)))

    return all_docs, loaded, failed


def get_embeddings(config: RAGConfig):
    if config.provider == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(
            model=config.ollama_embed_model,
            base_url=config.ollama_base_url,
        )

    if not config.gemini_api_key:
        raise ValueError(
            "GEMINI_API_KEY is not set. Add it to your .env file or enter it in the sidebar."
        )

    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    return GoogleGenerativeAIEmbeddings(
        model=config.gemini_embed_model,
        google_api_key=config.gemini_api_key,
    )


def get_llm(config: RAGConfig):
    if config.provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=config.ollama_llm_model,
            base_url=config.ollama_base_url,
            temperature=config.temperature,
        )

    if not config.gemini_api_key:
        raise ValueError(
            "GEMINI_API_KEY is not set. Add it to your .env file or enter it in the sidebar."
        )

    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=config.gemini_llm_model,
        google_api_key=config.gemini_api_key,
        temperature=config.temperature,
    )


def index_exists(config: RAGConfig) -> bool:
    persist_dir = config.persist_directory
    return persist_dir.exists() and any(persist_dir.iterdir())


def ingest_documents(
    config: RAGConfig,
    documents_dir: Path = DOCUMENTS_DIR,
    rebuild: bool = True,
) -> IngestResult:
    docs, loaded, failed = load_documents(documents_dir)
    if not docs:
        raise ValueError(
            f"No supported documents found in {documents_dir}. "
            f"Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
    )
    splits = splitter.split_documents(docs)

    persist_dir = config.persist_directory
    if rebuild and persist_dir.exists():
        shutil.rmtree(persist_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)

    embeddings = get_embeddings(config)
    Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory=str(persist_dir),
    )

    return IngestResult(
        files_loaded=loaded,
        files_failed=failed,
        total_documents=len(docs),
        total_chunks=len(splits),
        persist_directory=persist_dir,
    )


def _format_docs(docs: Iterable[Document]) -> str:
    formatted = []
    for doc in docs:
        source = doc.metadata.get("source_name") or doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page")
        header = f"[Source: {source}, Page {page + 1}]" if isinstance(page, int) else f"[Source: {source}]"
        formatted.append(f"{header}\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted)


def query_rag(question: str, config: RAGConfig) -> QueryResult:
    if not index_exists(config):
        raise ValueError(
            f"No vector index found for provider '{config.provider}'. "
            "Please index your documents first."
        )

    embeddings = get_embeddings(config)
    vectorstore = Chroma(
        persist_directory=str(config.persist_directory),
        embedding_function=embeddings,
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": config.top_k})
    retrieved_docs = retriever.invoke(question)

    llm = get_llm(config)
    prompt = ChatPromptTemplate.from_template(SYSTEM_PROMPT)
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke(
        {
            "context": _format_docs(retrieved_docs),
            "question": question,
        }
    )

    return QueryResult(answer=answer, sources=retrieved_docs)

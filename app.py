from __future__ import annotations

from pathlib import Path

import streamlit as st

from config import DOCUMENTS_DIR, RAGConfig, SUPPORTED_EXTENSIONS
from rag_pipeline import index_exists, ingest_documents, list_supported_files, query_rag

st.set_page_config(page_title="Local RAG Assistant", page_icon="📚", layout="wide")
st.title("📚 Local RAG Assistant")
st.caption("Ask questions across your PDF, TXT, Markdown, and Word documents using Gemini or local Ollama.")

DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
defaults = RAGConfig()

# --- Sidebar: Model & Ingestion Controls ---
with st.sidebar:
    st.header("1. Model Backend")
    provider = st.radio(
        "Provider",
        options=["gemini", "ollama"],
        index=0 if defaults.provider != "ollama" else 1,
        format_func=lambda x: "Google Gemini API" if x == "gemini" else "Ollama (100% Local)",
        horizontal=True,
    )

    if provider == "gemini":
        gemini_api_key = st.text_input(
            "Gemini API Key",
            value=defaults.gemini_api_key,
            type="password",
            help="Loaded from GEMINI_API_KEY in .env, or paste here for this session.",
        )
        gemini_llm_model = st.text_input("LLM Model", value=defaults.gemini_llm_model)
        gemini_embed_model = st.text_input("Embedding Model", value=defaults.gemini_embed_model)
        ollama_base_url = defaults.ollama_base_url
        ollama_llm_model = defaults.ollama_llm_model
        ollama_embed_model = defaults.ollama_embed_model
    else:
        gemini_api_key = defaults.gemini_api_key
        gemini_llm_model = defaults.gemini_llm_model
        gemini_embed_model = defaults.gemini_embed_model
        ollama_base_url = st.text_input("Ollama Base URL", value=defaults.ollama_base_url)
        ollama_llm_model = st.text_input("LLM Model", value=defaults.ollama_llm_model)
        ollama_embed_model = st.text_input("Embedding Model", value=defaults.ollama_embed_model)

    with st.expander("Retrieval & Generation Settings"):
        chunk_size = st.slider("Chunk Size (chars)", 300, 2000, defaults.chunk_size, step=100)
        chunk_overlap = st.slider("Chunk Overlap (chars)", 0, 500, defaults.chunk_overlap, step=50)
        top_k = st.slider("Top-K Chunks", 1, 10, defaults.top_k)
        temperature = st.slider("Temperature", 0.0, 1.0, defaults.temperature, step=0.05)

    config = RAGConfig(
        provider=provider,
        gemini_api_key=gemini_api_key,
        gemini_llm_model=gemini_llm_model,
        gemini_embed_model=gemini_embed_model,
        ollama_base_url=ollama_base_url,
        ollama_llm_model=ollama_llm_model,
        ollama_embed_model=ollama_embed_model,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        top_k=top_k,
        temperature=temperature,
    )

    st.divider()
    st.header("2. Documents")
    uploaded_files = st.file_uploader(
        "Upload documents to ./documents",
        type=[ext.lstrip(".") for ext in sorted(SUPPORTED_EXTENSIONS)],
        accept_multiple_files=True,
    )
    if uploaded_files:
        saved = []
        for uploaded in uploaded_files:
            target = DOCUMENTS_DIR / Path(uploaded.name).name
            target.write_bytes(uploaded.getvalue())
            saved.append(target.name)
        st.success(f"Saved {len(saved)} file(s): {', '.join(saved)}")

    existing_files = list_supported_files(DOCUMENTS_DIR)
    st.write(f"**Files in `./documents` ({len(existing_files)}):**")
    if existing_files:
        for file_path in existing_files:
            rel = file_path.relative_to(DOCUMENTS_DIR)
            st.caption(f"• {rel}")
    else:
        st.info("No supported files yet. Upload files above or drop them into `./documents`.")

    if st.button("🔄 Index / Rebuild Knowledge Base", type="primary", use_container_width=True):
        with st.spinner(f"Indexing documents with {provider}..."):
            try:
                result = ingest_documents(config, rebuild=True)
                st.success(
                    f"Indexed {len(result.files_loaded)} file(s) into {result.total_chunks} chunks."
                )
                if result.files_failed:
                    for fname, err in result.files_failed:
                        st.warning(f"Skipped `{fname}`: {err}")
            except Exception as exc:
                st.error(f"Indexing failed: {exc}")

    if index_exists(config):
        st.caption(f"✅ Index ready for **{provider}** (`{config.persist_directory.name}`)")
    else:
        st.caption(f"⚠️ No index yet for **{provider}**. Click **Index / Rebuild Knowledge Base**.")

    st.divider()
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- Main Area: Chat Interface ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"Sources ({len(msg['sources'])})"):
                for idx, src in enumerate(msg["sources"], start=1):
                    st.markdown(f"**{idx}. {src['label']}**")
                    st.caption(src["snippet"])

if prompt := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating answer..."):
            try:
                result = query_rag(prompt, config)
                st.markdown(result.answer)

                formatted_sources = []
                for doc in result.sources:
                    source_name = doc.metadata.get("source_name") or doc.metadata.get("source", "Unknown")
                    page = doc.metadata.get("page")
                    label = f"{source_name} (Page {page + 1})" if isinstance(page, int) else str(source_name)
                    snippet = doc.page_content.strip()
                    if len(snippet) > 400:
                        snippet = snippet[:400] + "..."
                    formatted_sources.append({"label": label, "snippet": snippet})

                if formatted_sources:
                    with st.expander(f"Sources ({len(formatted_sources)})"):
                        for idx, src in enumerate(formatted_sources, start=1):
                            st.markdown(f"**{idx}. {src['label']}**")
                            st.caption(src["snippet"])

                st.session_state.messages.append(
                    {"role": "assistant", "content": result.answer, "sources": formatted_sources}
                )
            except Exception as exc:
                error_msg = f"Error: {exc}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})

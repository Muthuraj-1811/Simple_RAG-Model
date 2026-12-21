"""
app.py
------
Simple Streamlit web UI for the Simple RAG Assistant.
Run with:
    streamlit run app.py
"""

import os
import sys
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# Ensure src/ is importable
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag import SimpleRAG  # noqa: E402

load_dotenv(PROJECT_ROOT / ".env")

st.set_page_config(page_title="Simple RAG Assistant", page_icon="📄", layout="centered")
st.title("📄 Simple RAG Assistant")
st.caption("Ask questions grounded in your documents using Google Gemini & ChromaDB.")

# Sidebar configuration
with st.sidebar:
    st.header("Settings")
    api_key = st.text_input(
        "Gemini API Key",
        value=os.getenv("GEMINI_API_KEY", ""),
        type="password",
        help="Loaded from .env if set. Get a free key from Google AI Studio.",
    )
    top_k = st.slider("Top-K Chunks to Retrieve", min_value=1, max_value=5, value=3)
    chunk_size = st.slider("Chunk Size (chars)", min_value=300, max_value=1200, value=600, step=50)
    chunk_overlap = st.slider("Chunk Overlap (chars)", min_value=0, max_value=200, value=80, step=10)
    force_reindex = st.checkbox("Force Re-index", value=False)

    st.divider()
    st.subheader("Document")
    uploaded_file = st.file_uploader("Upload a .txt file", type=["txt"])
    use_sample = st.checkbox("Use default sample.txt", value=uploaded_file is None)
    index_btn = st.button("Index Document", type="primary", use_container_width=True)


def get_rag(key: str) -> SimpleRAG:
    return SimpleRAG(
        api_key=key,
        persist_directory=str(PROJECT_ROOT / "data" / "chroma"),
        collection_name="rag_knowledge_base",
    )


if "rag_ready" not in st.session_state:
    st.session_state.rag_ready = False
if "indexed_doc" not in st.session_state:
    st.session_state.indexed_doc = None
if "messages" not in st.session_state:
    st.session_state.messages = []

# Handle indexing
if index_btn:
    if not api_key or api_key.strip() in ("", "your_api_key_here"):
        st.error("Please enter a valid GEMINI_API_KEY in the sidebar or your .env file.")
    else:
        target_path = None
        tmp_path = None
        doc_label = None

        if uploaded_file is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".txt", prefix="upload_") as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name
                target_path = tmp_path
                doc_label = uploaded_file.name
        elif use_sample:
            sample_path = PROJECT_ROOT / "documents" / "sample.txt"
            if sample_path.exists():
                target_path = str(sample_path)
                doc_label = sample_path.name
            else:
                st.error(f"Default sample document not found at {sample_path}")

        if target_path:
            with st.spinner(f"Indexing '{doc_label}' into ChromaDB..."):
                try:
                    rag = get_rag(api_key.strip())
                    count, reindexed = rag.index_document(
                        file_path=target_path,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                        force_reindex=force_reindex,
                    )
                    st.session_state.rag_ready = True
                    st.session_state.indexed_doc = doc_label
                    if reindexed:
                        st.success(f"Indexed {count} chunks from '{doc_label}' into ChromaDB.")
                    else:
                        st.info(f"'{doc_label}' is already indexed ({count} chunks loaded from cache).")
                except Exception as e:
                    st.error(f"Failed to index document: {e}")
                finally:
                    if tmp_path and os.path.exists(tmp_path):
                        os.remove(tmp_path)

# Status banner
if st.session_state.indexed_doc:
    st.caption(f"Active document: **{st.session_state.indexed_doc}**")
else:
    st.info("Click **Index Document** in the sidebar to load `sample.txt` or upload your own `.txt` file.")

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("chunks"):
            with st.expander("Retrieved Context Chunks"):
                for i, chunk in enumerate(msg["chunks"], 1):
                    sim = chunk.get("similarity")
                    dist = chunk.get("distance")
                    meta = f"Chunk {i}"
                    if sim is not None:
                        meta += f" — Similarity: {sim:.1%}"
                    if dist is not None:
                        meta += f" | Distance: {dist:.4f}"
                    st.markdown(f"**{meta}**")
                    st.text(chunk.get("text", "").strip())

# Chat input
if question := st.chat_input("Ask a question about your document..."):
    if not api_key or api_key.strip() in ("", "your_api_key_here"):
        st.error("Please enter a valid GEMINI_API_KEY in the sidebar or your .env file.")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching ChromaDB & generating answer..."):
                try:
                    rag = get_rag(api_key.strip())
                    chunks, answer = rag.ask(question, top_k=top_k)
                    st.markdown(answer)
                    with st.expander("Retrieved Context Chunks"):
                        for i, chunk in enumerate(chunks, 1):
                            sim = chunk.get("similarity")
                            dist = chunk.get("distance")
                            meta = f"Chunk {i}"
                            if sim is not None:
                                meta += f" — Similarity: {sim:.1%}"
                            if dist is not None:
                                meta += f" | Distance: {dist:.4f}"
                            st.markdown(f"**{meta}**")
                            st.text(chunk.get("text", "").strip())
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer, "chunks": chunks}
                    )
                except Exception as e:
                    err = f"Error: {e}"
                    st.error(err)
                    st.session_state.messages.append({"role": "assistant", "content": err})

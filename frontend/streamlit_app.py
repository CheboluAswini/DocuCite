"""Minimal Streamlit frontend for DocuCite RAG."""

import json
import os

import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="DocuCite RAG", page_icon="📚", layout="wide")
st.title("📚 DocuCite RAG")
st.caption("Hybrid Search (ChromaDB + BM25) Document Q&A with Grounded Citations")

# Sidebar: Document Upload & Indexed Files
with st.sidebar:
    st.header("📄 Document Management")
    uploaded_files = st.file_uploader(
        "Upload technical docs (.md, .txt, .pdf)",
        type=["md", "txt", "pdf"],
        accept_multiple_files=True,
    )

    if st.button("Index Documents", type="primary", use_container_width=True):
        if not uploaded_files:
            st.warning("Please select at least one file to upload.")
        else:
            files_payload = [
                ("files", (f.name, f.getvalue(), f.type or "application/octet-stream"))
                for f in uploaded_files
            ]
            with st.spinner("Ingesting and indexing documents..."):
                try:
                    resp = requests.post(f"{API_BASE_URL}/ingest", files=files_payload, timeout=120)
                    resp.raise_for_status()
                    data = resp.json()
                    st.success(
                        f"Indexed {len(data['files_processed'])} file(s), "
                        f"added {data['chunks_added']} chunks (total: {data['total_chunks']})."
                    )
                except requests.RequestException as exc:
                    st.error(f"Ingestion failed: {exc}")

    st.divider()
    st.subheader("Indexed Documents")
    try:
        docs_resp = requests.get(f"{API_BASE_URL}/docs-list", timeout=10)
        docs_resp.raise_for_status()
        docs = docs_resp.json().get("documents", [])
        if docs:
            for doc in docs:
                st.markdown(f"- `{doc}`")
        else:
            st.info("No documents indexed yet.")
    except requests.RequestException:
        st.warning("Backend API is unreachable. Start FastAPI with `uvicorn app.main:app --reload`.")

# Main Pane: Q&A
question = st.text_input(
    "Ask a question about your technical documentation:",
    placeholder="e.g., How does FastAPI handle dependency injection?",
)

top_k = st.slider("Retrieved chunks (Top-K)", min_value=1, max_value=10, value=4)

if st.button("Ask", type="primary") and question.strip():
    st.markdown("### Answer")
    answer_placeholder = st.empty()
    streamed_text = ""
    citations = []
    latency_ms = 0.0

    try:
        with requests.post(
            f"{API_BASE_URL}/query/stream",
            json={"question": question.strip(), "top_k": top_k},
            stream=True,
            timeout=60,
        ) as resp:
            resp.raise_for_status()
            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line or not raw_line.startswith("data: "):
                    continue
                payload = json.loads(raw_line[6:])
                if payload["type"] == "token":
                    streamed_text += payload["content"]
                    answer_placeholder.markdown(streamed_text + "▌")
                elif payload["type"] == "done":
                    answer_placeholder.markdown(streamed_text)
                    citations = payload.get("citations", [])
                    latency_ms = payload.get("latency_ms", 0.0)

        st.caption(f"⏱️ Latency: **{latency_ms} ms**")
        if citations:
            st.markdown("### Sources & Citations")
            for cit in citations:
                page_info = f" | Page {cit['page']}" if cit.get("page") else ""
                label = f"[{cit['index']}] {cit['source']}{page_info} (`{cit['chunk_id']}`)"
                with st.expander(label):
                    st.markdown(cit["snippet"])
    except requests.RequestException as exc:
        st.error(f"Query failed: {exc}")

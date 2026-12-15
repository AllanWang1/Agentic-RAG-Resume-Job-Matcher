import os

import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
st.set_page_config(page_title="Document RAG", layout="wide")
st.title("Ask your documents")
token = os.getenv("RAG_API_TOKEN")
if not token:
    st.error("Set RAG_API_TOKEN in .env and restart Streamlit and FastAPI.")
    st.stop()

base = os.getenv("RAG_API_URL", "http://127.0.0.1:8000").rstrip("/") + "/api"
history = st.session_state.setdefault("history", [])


def request(method, path, *, timeout=35, **kwargs):
    try:
        response = httpx.request(method, base + path, timeout=timeout,
                                 headers={"Authorization": f"Bearer {token}"}, **kwargs)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        try:
            detail = exc.response.json()["detail"]
            if isinstance(detail, list):
                detail = detail[0]["msg"]
        except (ValueError, KeyError, IndexError, TypeError):
            detail = "Check the FastAPI and Qdrant logs."
        st.error(f"HTTP {exc.response.status_code} · {detail}")
    except httpx.TimeoutException:
        st.error("Timed out waiting for FastAPI.")
    except httpx.RequestError:
        st.error("Cannot reach FastAPI. Check RAG_API_URL and the server.")


def index_document(path, filename, **kwargs):
    with st.spinner(f"Indexing {filename}"):
        result = request("POST", path, timeout=120, **kwargs)
    if result:
        st.success(f"Indexed {filename} · {result['upserted']} chunks")


with st.sidebar:
    st.header("Index documents")
    with st.form("pdf", clear_on_submit=True):
        files = st.file_uploader("PDFs · 20 MiB each", type="pdf", accept_multiple_files=True)
        if st.form_submit_button("Index PDFs"):
            for file in files:
                index_document("/ingest/pdf", file.name, files={"file": (file.name, file.getvalue(), "application/pdf")})
    with st.form("text"):
        name = st.text_input("Document name", "Pasted text")
        raw = st.text_area("Paste text")
        if st.form_submit_button("Index text"):
            index_document("/ingest/text", name, json={"filename": name, "raw_text": raw})
    st.button("Refresh documents")


docs = request("GET", "/sources") or []
names = {doc["source_id"]: doc["filename"] for doc in docs}
if docs:
    with st.expander(f"Indexed documents ({len(docs)})"):
        st.dataframe([{"Document": d["filename"], "Chunks": d["chunks"]} for d in docs])
        with st.form("delete"):
            selected = st.multiselect("Remove documents", list(names),
                                      format_func=lambda key: f"{names[key]} · {key[:8]}")
            confirmed = st.checkbox("Permanently delete selected chunks from Qdrant")
            if st.form_submit_button("Delete selected"):
                if not selected or not confirmed:
                    st.warning("Select documents and confirm deletion.")
                elif request("DELETE", "/sources", json={"source_ids": selected}):
                    history.clear()
                    st.rerun()
else:
    st.info("Index a PDF or paste text to get started.")

with st.form("ask"):
    mode = st.radio(
        "Retrieval mode",
        ["standard", "agentic"],
        format_func=lambda option: f"{option.title()} RAG",
        horizontal=True,
    )
    top_k = st.slider("Retrieved chunks per search", 1, 20, 5)
    question = st.text_area("Question")
    if st.form_submit_button("Ask", disabled=not docs, type="primary"):
        with st.spinner("Searching documents and generating an answer"):
            result = request(
                "POST", "/query",
                timeout=150 if mode == "agentic" else 90,
                json={"question": question, "top_k": top_k, "mode": mode},
            )
        if result:
            history.insert(0, (question, {**result, "mode": mode}))
            del history[10:]


for label, result in history:
    st.subheader(label)
    st.caption(f"{result.get('mode', 'standard').title()} RAG")
    st.markdown(result["answer"])
    if result.get("search_queries"):
        with st.expander("Agent searches"):
            for search_query in result["search_queries"]:
                st.text(search_query)
    if result["sources"]:
        st.caption("Retrieved from " + ", ".join(names.get(s, s) for s in result["sources"]))
    if result["contexts"]:
        with st.expander("Retrieved text"):
            for chunk in result["contexts"]:
                st.text(chunk)

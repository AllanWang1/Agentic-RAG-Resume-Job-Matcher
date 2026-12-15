import os

import httpx
import streamlit as st
from dotenv import load_dotenv

from rag_types import MAX_RESUME_TOKENS

load_dotenv()
st.set_page_config(page_title="Document RAG", layout="wide")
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


job_mode = st.sidebar.radio("Task", ["Document Q&A", "Job matching"]) == "Job matching"
st.title("Find matching jobs" if job_mode else "Ask your documents")

with st.sidebar:
    st.header("Index job descriptions" if job_mode else "Index documents")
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
    st.info("Index a job description to get started." if job_mode else "Index a PDF or paste text to get started.")

if job_mode:
    st.caption("Matching searches all indexed documents. Save resumes here to keep them out of the results.")
    with st.expander("Save a resume"):
        st.caption(f"Resume limit · {MAX_RESUME_TOKENS:,} tokens for PDF or pasted text")
        with st.form("resume"):
            resume_file = st.file_uploader("Resume PDF · 20 MiB maximum", type="pdf")
            resume_name = st.text_input("Name for pasted resume", "My resume")
            resume_text = st.text_area("Or paste resume text")
            save = st.form_submit_button("Save resume")

    saved = None
    if save:
        if bool(resume_file) == bool(resume_text.strip()):
            st.warning("Choose a PDF or paste resume text, one at a time.")
        elif resume_file:
            saved = request("POST", "/resumes/pdf", timeout=120,
                            files={"file": (resume_file.name, resume_file.getvalue(), "application/pdf")})
        else:
            saved = request("POST", "/resumes/text", timeout=120,
                            json={"filename": resume_name, "raw_text": resume_text})
    if saved:
        st.session_state["selected_resume"] = saved["resume_id"]
        st.success(f"Saved {saved['filename']}")

    resumes = request("GET", "/resumes") or []
    if not resumes:
        st.info("Save a resume to use for matching.")
        st.stop()
    labels = {item["resume_id"]: item["filename"] for item in resumes}
    if st.session_state.get("selected_resume") not in labels:
        st.session_state["selected_resume"] = next(iter(labels))
    resume_id = st.selectbox("Saved resume", list(labels), key="selected_resume",
                             format_func=lambda key: f"{labels[key]} · {key[:8]}")
    with st.expander("Remove saved resume"):
        if st.checkbox("Permanently delete this resume", key=f"confirm-{resume_id}"):
            if st.button("Delete resume") and request("DELETE", f"/resumes/{resume_id}"):
                st.rerun()

    with st.form("shortlist"):
        top_k = st.slider("Maximum jobs", 1, 20, 20)
        submitted = st.form_submit_button("Find jobs", disabled=not docs, type="primary")
    if submitted:
        result = request("POST", "/jobs/shortlist", json={"resume_id": resume_id, "top_k": top_k})
        if result:
            for rank, job in enumerate(result["shortlist"], start=1):
                st.subheader(f"{rank}. {job['filename']}")
                st.caption(f"Cosine similarity · {job['score']:.3f}")
                st.text(job["excerpt"])
    st.stop()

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

import tempfile
import uuid

import tiktoken
from openai import BadRequestError

from data_loader import EMBED_MODEL, embed_texts, load_pdf_pages
from rag_types import MAX_RESUME_TOKENS
from vector_db import QdrantStorage


class ResumeNotFound(LookupError):
    pass


def get_resume(resume_id: uuid.UUID):
    resume = QdrantStorage(collection="resumes").get_point(str(resume_id))
    if resume is None:
        raise ResumeNotFound("Saved resume not found")
    return resume


def save_pdf(filename: str, pdf: bytes):
    with tempfile.NamedTemporaryFile(suffix=".pdf") as file:
        file.write(pdf)
        file.flush()
        # Save the entire resume PDF as text without chunking since we want to preserve all formatting and content.
        pages = load_pdf_pages(file.name)
    return save(filename, "\n\n".join(pages))


def save(filename: str, text: str):
    text = text.strip()
    if not text:
        raise ValueError("No readable resume text found")

    encoding = tiktoken.encoding_for_model(EMBED_MODEL)
    token_count = len(encoding.encode_ordinary(text))
    if token_count > MAX_RESUME_TOKENS:
        raise ValueError(
            f"Resume contains {token_count:,} tokens. Shorten it to {MAX_RESUME_TOKENS:,} tokens or fewer."
        )

    resume_id = str(uuid.uuid5(uuid.NAMESPACE_URL, text))
    store = QdrantStorage(collection="resumes")
    existing = store.get_point(resume_id)
    if existing:
        return {"resume_id": resume_id, "filename": existing.payload["filename"]}

    try:
        vectors = embed_texts([text])
    # Handle the case where the entire resume is too long for the embedding model's context window
    except BadRequestError as exc:
        if exc.code == "context_length_exceeded":
            raise ValueError("Resume exceeds the embedding model's input limit") from exc
        raise
    payload = {"source": resume_id, "filename": filename, "text": text}
    store.upsert([resume_id], vectors, [payload])
    return {"resume_id": resume_id, "filename": filename}

import os
import secrets
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, UploadFile
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from starlette.concurrency import run_in_threadpool

from rag_types import Query, Selection, TextInput
from services import agentic_rag, rag
from vector_db import QdrantStorage


def authorize(credentials: HTTPAuthorizationCredentials = Depends(HTTPBearer())):
    expected = os.getenv("RAG_API_TOKEN")
    if not expected:
        raise HTTPException(503, "Set RAG_API_TOKEN in .env and restart FastAPI.")
    if not secrets.compare_digest(credentials.credentials.encode(), expected.encode()):
        raise HTTPException(401, "Invalid API token")


router = APIRouter(prefix="/api", dependencies=[Depends(authorize)])


def index_document(document, pdf=None):
    try:
        parsed_document = rag.chunk(document, pdf)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return rag.index_in_vector_db(parsed_document)


@router.post("/ingest/pdf")
async def ingest_pdf(file: UploadFile):
    limit = 20 * 1024 * 1024
    pdf = await file.read(limit + 1)
    if len(pdf) > limit:
        raise HTTPException(413, "PDF exceeds 20 MiB")
    if not pdf.startswith(b"%PDF-"):
        raise HTTPException(422, "Expected a PDF")
    filename = Path(file.filename or "upload.pdf").name
    return await run_in_threadpool(index_document, {"filename": filename}, pdf)


@router.post("/ingest/text")
def ingest_text(body: TextInput):
    return index_document(body.model_dump())


@router.post("/query")
def query(body: Query):
    if body.mode == "agentic":
        return agentic_rag.answer_question(body.question, body.top_k)
    return rag.answer_question(body.question, body.top_k)


@router.get("/sources")
def sources():
    return QdrantStorage().list_sources()


@router.delete("/sources")
def delete(body: Selection):
    QdrantStorage().delete_sources(body.source_ids)
    return {"deleted": body.source_ids}

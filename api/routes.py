import logging
import os
import secrets
from pathlib import Path

import inngest
from fastapi import APIRouter, Depends, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from rag_types import Query, Selection, TextInput

from services import rag, uploads
from vector_db import QdrantStorage
from rag_workflows.rag import client


def authorize(credentials: HTTPAuthorizationCredentials = Depends(HTTPBearer())):
    expected = os.getenv("RAG_API_TOKEN")
    if not expected:
        raise HTTPException(503, "Set RAG_API_TOKEN in .env and restart FastAPI.")
    if not secrets.compare_digest(credentials.credentials.encode(), expected.encode()):
        raise HTTPException(401, "Invalid API token")


router = APIRouter(prefix="/api", dependencies=[Depends(authorize)])


async def submit(kind, filename, content):
    upload_id = await run_in_threadpool(uploads.stage, content)
    try:
        ids = await client.send(inngest.Event(
            name=kind, id=upload_id, data={"upload_id": upload_id, "filename": filename}
        ))
    except Exception as exc:
        # A transport failure can occur after the server accepts the event.
        logging.exception("Could not confirm dispatch of upload %s", upload_id)
        raise HTTPException(503, "Could not confirm submission. Check Inngest before retrying.") from exc
    return {"event_ids": ids}


@router.post("/ingest/pdf", status_code=202)
async def ingest_pdf(file: UploadFile):
    limit = 20 * 1024 * 1024
    pdf = await file.read(limit + 1)
    if len(pdf) > limit:
        raise HTTPException(413, "PDF exceeds 20 MiB")
    if not pdf.startswith(b"%PDF-"):
        raise HTTPException(422, "Expected a PDF")
    return await submit("rag/ingest_pdf", Path(file.filename or "upload.pdf").name, pdf)


@router.post("/ingest/text", status_code=202)
async def ingest_text(body: TextInput):
    return await submit("rag/ingest_text", body.filename, body.raw_text.encode("utf-8"))


@router.post("/query")
def query(body: Query):
    return rag.answer_question(body.question, body.top_k)


@router.get("/sources")
def sources():
    return QdrantStorage().list_sources()


@router.delete("/sources")
def delete(body: Selection):
    QdrantStorage().delete_sources(body.source_ids)
    return {"deleted": body.source_ids}

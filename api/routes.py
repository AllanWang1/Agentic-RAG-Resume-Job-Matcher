import os
import secrets
from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, UploadFile
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from starlette.concurrency import run_in_threadpool

from rag_types import Query, Selection, TextInput
from services import ingestion, resumes
from services.rag import STRATEGIES
from services.rag.multi_agent.agents.shortlist import shortlist_agent
from services.rag.multi_agent.orchestrator import orchestrator
from services.rag.multi_agent.schemas import ShortlistRequest
from vector_db import QdrantStorage


def authorize(credentials: HTTPAuthorizationCredentials = Depends(HTTPBearer())):
    expected = os.getenv("RAG_API_TOKEN")
    if not expected:
        raise HTTPException(503, "Set RAG_API_TOKEN in .env and restart FastAPI.")
    if not secrets.compare_digest(credentials.credentials.encode(), expected.encode()):
        raise HTTPException(401, "Invalid API token")


router = APIRouter(prefix="/api", dependencies=[Depends(authorize)])


async def read_pdf(file: UploadFile):
    limit = 20 * 1024 * 1024
    pdf = await file.read(limit + 1)
    if len(pdf) > limit:
        raise HTTPException(413, "PDF exceeds 20 MiB")
    if not pdf.startswith(b"%PDF-"):
        raise HTTPException(422, "Expected a PDF")
    filename = Path(file.filename or "upload.pdf").name
    return {"filename": filename}, pdf


def index_document(document, pdf=None):
    try:
        parsed_document = ingestion.chunk(document, pdf)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return ingestion.index_in_vector_db(parsed_document)


@router.post("/ingest/pdf")
async def ingest_pdf(file: UploadFile):
    document, pdf = await read_pdf(file)
    return await run_in_threadpool(index_document, document, pdf)


@router.post("/ingest/text")
def ingest_text(body: TextInput):
    return index_document(body.model_dump())


@router.post("/resumes/pdf")
async def save_resume_pdf(file: UploadFile):
    document, pdf = await read_pdf(file)
    try:
        return await run_in_threadpool(resumes.save_pdf, document["filename"], pdf)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/resumes/text")
def save_resume_text(body: TextInput):
    try:
        return resumes.save(body.filename, body.raw_text)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/resumes")
def list_resumes():
    return [
        {"resume_id": item["source_id"], "filename": item["filename"]}
        for item in QdrantStorage(collection="resumes").list_sources()
    ]


@router.delete("/resumes/{resume_id}")
def delete_resume(resume_id: UUID):
    QdrantStorage(collection="resumes").delete_sources([str(resume_id)])
    return {"deleted": str(resume_id)}


@router.post("/query")
def query(body: Query):
    resume_text = None
    if body.resume_id:
        try:
            resume = resumes.get_resume(body.resume_id)
        except resumes.ResumeNotFound as exc:
            raise HTTPException(404, str(exc)) from exc
        resume_text = resume.payload["text"]

    answer_question = STRATEGIES[body.mode]
    return answer_question(body.question, body.top_k, resume_text)


@router.post("/jobs/shortlist")
def shortlist(body: ShortlistRequest):
    try:
        return {"shortlist": shortlist_agent(body)["shortlist"]}
    except resumes.ResumeNotFound as exc:
        raise HTTPException(404, str(exc)) from exc


@router.post("/jobs/analyze")
def analyze(body: ShortlistRequest):
    try:
        # Invoking the orchestrator entails that we go from START to END
        # This means the API endpoint will also produce a shortlist before analyzing
        return orchestrator.invoke(body.model_dump())
    except resumes.ResumeNotFound as exc:
        raise HTTPException(404, str(exc)) from exc


@router.get("/sources")
def sources():
    return QdrantStorage().list_sources()


@router.delete("/sources")
def delete(body: Selection):
    QdrantStorage().delete_sources(body.source_ids)
    return {"deleted": body.source_ids}

from dotenv import load_dotenv
from fastapi import FastAPI
import inngest.fast_api

load_dotenv()

from api.routes import router
from rag_workflows.rag import client, rag_ingest_pdf, rag_ingest_text

app = FastAPI(title="Document RAG")
# Register the API endpoints
app.include_router(router)
# Register Inngest communications endpoint
inngest.fast_api.serve(app, client, [rag_ingest_pdf, rag_ingest_text])

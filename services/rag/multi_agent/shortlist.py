from data_loader import embed_texts
from services.resumes import get_resume
from vector_db import QdrantStorage

from .schemas import OrchestratorState, ShortlistRequest, ShortlistResult


def prepare_retrieval(request: ShortlistRequest):
    """Use the saved embedding for resume matching and retain the question for assessment."""
    if request.resume_id is not None:
        resume = get_resume(request.resume_id)
        return {"query_vector": resume.vector, "resume_text": resume.payload["text"]}

    return {"query_vector": embed_texts([request.question])[0], "resume_text": None}


def retrieve_shortlist(state: OrchestratorState) -> ShortlistResult:
    matches = QdrantStorage().search_sources(state["query_vector"], state["top_k"])
    return {"shortlist": matches}

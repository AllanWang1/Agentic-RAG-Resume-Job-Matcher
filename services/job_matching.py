from typing import TypedDict
from uuid import UUID

from langgraph.graph import END, START, StateGraph

from rag_types import ShortlistRequest
from vector_db import QdrantStorage


class ResumeNotFound(LookupError):
    pass


class JobMatch(TypedDict):
    source_id: str
    filename: str
    score: float
    excerpt: str


class ShortlistResult(TypedDict):
    shortlist: list[JobMatch]


class MatchingState(ShortlistResult):
    resume_id: UUID
    top_k: int


def retrieve_shortlist(request: ShortlistRequest) -> ShortlistResult:
    resume = QdrantStorage(collection="resumes").get_point(str(request.resume_id))
    if resume is None:
        raise ResumeNotFound("Saved resume not found")
    matches = QdrantStorage().search_sources(resume.vector, request.top_k)
    return {"shortlist": matches}


builder = StateGraph(MatchingState, input_schema=ShortlistRequest, output_schema=ShortlistResult)
builder.add_node("retrieve_shortlist", retrieve_shortlist)
builder.add_edge(START, "retrieve_shortlist")
builder.add_edge("retrieve_shortlist", END)
shortlist_graph = builder.compile(name="job_shortlist")

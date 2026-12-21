from typing import Literal, NotRequired, TypedDict
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class ShortlistRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=10000)
    resume_id: UUID | None = None
    top_k: int = Field(default=20, ge=1, le=20)



class JobMatch(TypedDict):
    source_id: str
    filename: str
    score: float
    excerpt: str


class RequirementAssessment(BaseModel):
    category: Literal["technical_skills", "experience", "education"]
    priority: Literal["required", "preferred", "unspecified"]
    job_quote: str
    resume_quote: str | None
    status: Literal["met", "partial", "unmet", "unknown"]
    explanation: str


class JobAnalysis(TypedDict):
    source_id: str
    filename: str
    requirements: list[RequirementAssessment]
    complete: bool
    issues: list[str]


class ShortlistResult(TypedDict):
    shortlist: list[JobMatch]


class AnalysisResult(ShortlistResult):
    analyses: list[JobAnalysis]


class OrchestratorState(TypedDict):
    question: str
    resume_id: UUID | None
    top_k: int
    resume_text: NotRequired[str | None]
    search_queries: NotRequired[list[str]]
    shortlist: NotRequired[list[JobMatch]]
    analyses: NotRequired[list[JobAnalysis]]

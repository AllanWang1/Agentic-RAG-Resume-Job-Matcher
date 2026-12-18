from typing import NotRequired, TypedDict
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ShortlistRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    question: str | None = Field(default=None, min_length=1, max_length=10000)
    resume_id: UUID | None = None
    top_k: int = Field(default=20, ge=1, le=20)

    @model_validator(mode="after")
    def require_retrieval_input(self):
        if self.resume_id is None and self.question is None:
            raise ValueError("Provide a question or a saved resume.")
        return self


class JobMatch(TypedDict):
    source_id: str
    filename: str
    score: float
    excerpt: str


class ShortlistResult(TypedDict):
    shortlist: list[JobMatch]


class OrchestratorState(TypedDict):
    question: str | None
    resume_id: UUID | None
    top_k: int
    resume_text: NotRequired[str | None]
    search_queries: NotRequired[list[str]]
    shortlist: NotRequired[list[JobMatch]]

from typing import Literal, NotRequired, TypedDict
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

MAX_RESUME_TOKENS = 2048


class TextInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    raw_text: str = Field(min_length=1, max_length=500_000)
    filename: str = Field(default="Pasted text", min_length=1, max_length=255)


RAGMode = Literal["standard", "agentic"]


class RAGResult(TypedDict):
    answer: str
    contexts: list[str]
    sources: list[str]
    num_contexts: int
    search_queries: NotRequired[list[str]]


class Query(BaseModel):
    # Pydantic configuration.
    model_config = ConfigDict(str_strip_whitespace=True)
    # The question to answer; will be embedded and used to retrieve relevant chunks.
    question: str = Field(min_length=1, max_length=10000)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: RAGMode = "standard"
    resume_id: UUID | None = None


class ShortlistRequest(BaseModel):
    # Pydantic configuration.
    model_config = ConfigDict(str_strip_whitespace=True)
    resume_id: UUID
    top_k: int = Field(default=20, ge=1, le=20)


class Selection(BaseModel):
    source_ids: list[str] = Field(min_length=1)

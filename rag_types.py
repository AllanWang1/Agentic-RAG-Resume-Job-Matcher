from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class TextInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    raw_text: str = Field(min_length=1, max_length=500_000)
    filename: str = Field(default="Pasted text", min_length=1, max_length=255)


class Query(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=10000)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: Literal["standard", "agentic"] = "standard"


class Selection(BaseModel):
    source_ids: list[str] = Field(min_length=1)

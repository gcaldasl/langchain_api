from typing import Literal
from pydantic import BaseModel


class AnswerResponse(BaseModel):
    answer: str
    confidence: Literal["high", "medium", "low"]
    source_pages: list[int]


class ErrorResponse(BaseModel):
    error: str
    detail: str | None = None


class IngestResponse(BaseModel):
    doc_id: str
    status: Literal["processing", "ready", "error"]


class DocumentStatus(BaseModel):
    doc_id: str
    status: Literal["processing", "ready", "error"]
    filename: str | None = None

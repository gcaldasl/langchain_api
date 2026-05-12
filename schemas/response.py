from typing import Literal
from pydantic import BaseModel


class AnswerResponse(BaseModel):
    answer: str
    confidence: Literal["high", "medium", "low"]
    source_pages: list[int]


class ErrorResponse(BaseModel):
    error: str
    detail: str | None = None

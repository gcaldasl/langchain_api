from pydantic import BaseModel


class AnswerResponse(BaseModel):
    answer: str


class ErrorResponse(BaseModel):
    error: str
    detail: str | None = None

from pydantic import BaseModel


class QuestionRequest(BaseModel):
    question: str


class ChatRequest(BaseModel):
    session_id: str
    message: str
    file_id: str | None = None

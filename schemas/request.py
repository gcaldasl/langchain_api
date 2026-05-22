from pydantic import BaseModel


class QuestionRequest(BaseModel):
    doc_id: str
    question: str


class ChatRequest(BaseModel):
    session_id: str
    message: str
    file_id: str | None = None

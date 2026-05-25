import asyncio

from fastapi import APIRouter, HTTPException, Depends
from config import Settings
from schemas.request import QuestionRequest
from schemas.response import AnswerResponse, ErrorResponse
from services.ingest import get_status
from services.vectorstore import build_chroma_retriever
from services.chain import build_qa_chain, answer_parser

router = APIRouter(prefix="/qa", tags=["qa"])


def get_settings() -> Settings:
    return Settings()


@router.post("/ask", response_model=AnswerResponse, responses={404: {"model": ErrorResponse}, 500: {"model": ErrorResponse}})
async def ask(
    request: QuestionRequest,
    settings: Settings = Depends(get_settings),
) -> AnswerResponse:
    record = get_status(request.doc_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"doc_id '{request.doc_id}' not found")
    if record["status"] != "ready":
        raise HTTPException(status_code=409, detail=f"Document is not ready yet (status: {record['status']})")

    try:
        retriever = await asyncio.to_thread(build_chroma_retriever, request.doc_id, settings)
        chain = build_qa_chain(retriever, settings.openai_model, settings.openai_api_key)
        raw = await asyncio.to_thread(chain.invoke, request.question)
        try:
            return answer_parser.parse(raw)
        except Exception:
            return AnswerResponse(answer=raw, confidence="low", source_pages=[])

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

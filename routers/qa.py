import asyncio
import tempfile
import os

from fastapi import APIRouter, Form, UploadFile, File, HTTPException, Depends
from config import Settings
from schemas.response import AnswerResponse, ErrorResponse
from services.loader import load_and_split
from services.vectorstore import build_faiss_retriever
from services.chain import build_qa_chain, answer_parser

router = APIRouter(prefix="/qa", tags=["qa"])


def get_settings() -> Settings:
    return Settings()


@router.post("/ask", response_model=AnswerResponse, responses={500: {"model": ErrorResponse}})
async def ask(
    file: UploadFile = File(...),
    question: str = Form(...),
    settings: Settings = Depends(get_settings),
) -> AnswerResponse:
    tmp_path = None
    try:
        suffix = os.path.splitext(file.filename or "upload")[1] or ".pdf"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        docs = await asyncio.to_thread(
            load_and_split, tmp_path, settings.chunk_size, settings.chunk_overlap
        )
        retriever = await asyncio.to_thread(
            build_faiss_retriever,
            docs,
            settings.openai_embedding_model,
            settings.openai_api_key,
            settings.retriever_k,
        )
        chain = build_qa_chain(retriever, settings.openai_model, settings.openai_api_key)
        raw = await asyncio.to_thread(chain.invoke, question)
        try:
            return answer_parser.parse(raw)
        except Exception:
            return AnswerResponse(answer=raw, confidence="low", source_pages=[])

    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

import asyncio

from fastapi import APIRouter, HTTPException, Depends
from schemas.request import ChatRequest
from schemas.response import ErrorResponse
from services.agent import build_agent, session_config, delete_session
from config import Settings

router = APIRouter(prefix="/agent", tags=["agent"])


def get_settings() -> Settings:
    return Settings()


@router.post("/chat", responses={500: {"model": ErrorResponse}})
async def chat(
    request: ChatRequest,
    settings: Settings = Depends(get_settings),
) -> dict:
    try:
        agent = build_agent(settings.openai_model, settings.openai_api_key)
        config = session_config(request.session_id)
        result = await asyncio.to_thread(
            agent.invoke,
            {"messages": [{"role": "user", "content": request.message}]},
            config,
        )
        return {"reply": result["messages"][-1].content, "session_id": request.session_id}

    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.delete("/session/{session_id}", status_code=204)
async def clear_session(session_id: str) -> None:
    delete_session(session_id)

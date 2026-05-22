from fastapi import FastAPI
from routers import qa, agent

app = FastAPI(title="LangChain Q&A API", version="0.1.0")

app.include_router(qa.router)
app.include_router(agent.router)


@app.get("/")
def health():
    return {"status": "ok"}

from fastapi import FastAPI
from routers import qa

app = FastAPI(title="LangChain Q&A API", version="0.1.0")

app.include_router(qa.router)


@app.get("/")
def health():
    return {"status": "ok"}

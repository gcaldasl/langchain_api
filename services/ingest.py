import uuid
from typing import Literal

from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

from config import Settings
from services.loader import load_and_split

DocStatus = Literal["processing", "ready", "error"]

# In-memory status store: doc_id → {status, filename}
# Replace with Redis or SQLite for production multi-worker deployments.
_status_store: dict[str, dict] = {}


def new_doc_id() -> str:
    return str(uuid.uuid4())


def get_status(doc_id: str) -> dict | None:
    return _status_store.get(doc_id)


def _embeddings(settings: Settings) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=settings.openai_embedding_model,
        api_key=settings.openai_api_key,
    )


def _chroma(settings: Settings) -> Chroma:
    return Chroma(
        collection_name="documents",
        embedding_function=_embeddings(settings),
        persist_directory=settings.chroma_path,
    )


def run_ingestion(path: str, doc_id: str, filename: str, settings: Settings) -> None:
    """Called inside a BackgroundTask — loads, splits, embeds, and stores the document."""
    _status_store[doc_id] = {"status": "processing", "filename": filename}
    try:
        docs = load_and_split(path, settings.chunk_size, settings.chunk_overlap)
        for doc in docs:
            doc.metadata.update({"doc_id": doc_id, "filename": filename})

        vectorstore = _chroma(settings)
        vectorstore.add_documents(docs)

        _status_store[doc_id]["status"] = "ready"
    except Exception as exc:
        _status_store[doc_id]["status"] = "error"
        _status_store[doc_id]["error"] = str(exc)
        raise


def delete_document(doc_id: str, settings: Settings) -> None:
    vectorstore = _chroma(settings)
    existing = vectorstore.get(where={"doc_id": doc_id})
    if existing["ids"]:
        vectorstore.delete(ids=existing["ids"])
    _status_store.pop(doc_id, None)

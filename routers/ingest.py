import os
import tempfile

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile

from config import Settings
from schemas.response import DocumentStatus, ErrorResponse, IngestResponse
from services.ingest import delete_document, get_status, new_doc_id, run_ingestion

router = APIRouter(prefix="/ingest", tags=["ingest"])


def get_settings() -> Settings:
    return Settings()


@router.post("/document", response_model=IngestResponse, status_code=202)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings),
) -> IngestResponse:
    doc_id = new_doc_id()
    filename = file.filename or "upload.pdf"

    suffix = os.path.splitext(filename)[1] or ".pdf"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    background_tasks.add_task(run_ingestion, tmp_path, doc_id, filename, settings)
    return IngestResponse(doc_id=doc_id, status="processing")


@router.get("/document/{doc_id}", response_model=DocumentStatus, responses={404: {"model": ErrorResponse}})
async def document_status(
    doc_id: str,
    settings: Settings = Depends(get_settings),
) -> DocumentStatus:
    record = get_status(doc_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"doc_id '{doc_id}' not found")
    return DocumentStatus(doc_id=doc_id, status=record["status"], filename=record.get("filename"))


@router.delete("/document/{doc_id}", status_code=204)
async def remove_document(
    doc_id: str,
    settings: Settings = Depends(get_settings),
) -> None:
    record = get_status(doc_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"doc_id '{doc_id}' not found")
    delete_document(doc_id, settings)

"""HTTP API and web interface."""

import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, StringConstraints

from app.config import Settings, get_settings
from app.generation.generator import GenerationError
from app.ingestion.parser import UnreadableFileError, UnsupportedFileError
from app.models import Answer, DocumentInfo, IngestResult, RetrievedChunk
from app.pipeline import RagPipeline

INDEX_PAGE = Path(__file__).parent / "static" / "index.html"

Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=1000)]


class AskRequest(BaseModel):
    question: Question


class SearchRequest(BaseModel):
    question: Question
    top_k: int = Field(default=5, ge=1, le=20)


def get_pipeline(request: Request) -> RagPipeline:
    return request.app.state.pipeline


Pipeline = Annotated[RagPipeline, Depends(get_pipeline)]


def require_key(pipeline: Pipeline, x_api_key: Annotated[str | None, Header()] = None) -> None:
    expected = pipeline.settings.api_key
    if expected and not secrets.compare_digest(expected.encode(), (x_api_key or "").encode()):
        raise HTTPException(401, "Missing or invalid X-API-Key header.")


# Handlers are plain functions on purpose: the models are CPU-bound, so FastAPI runs each request
# in a worker thread instead of blocking the event loop.
api = APIRouter(prefix="/api", dependencies=[Depends(require_key)])


@api.post("/ask")
def ask(body: AskRequest, pipeline: Pipeline) -> Answer:
    try:
        return pipeline.ask(body.question)
    except GenerationError as exc:
        raise HTTPException(502, str(exc)) from exc


@api.post("/search")
def search(body: SearchRequest, pipeline: Pipeline) -> list[RetrievedChunk]:
    return pipeline.search(body.question, body.top_k)


@api.post("/documents", status_code=201)
def upload(file: UploadFile, pipeline: Pipeline) -> IngestResult:
    limit = pipeline.settings.max_upload_mb
    data = file.file.read(limit * 1024 * 1024 + 1)
    if len(data) > limit * 1024 * 1024:
        raise HTTPException(413, f"The file is larger than {limit} MB.")
    try:
        return pipeline.ingest(file.filename or "", data)
    except UnsupportedFileError as exc:
        raise HTTPException(415, str(exc)) from exc
    except UnreadableFileError as exc:
        raise HTTPException(422, str(exc)) from exc


@api.get("/documents")
def list_documents(pipeline: Pipeline) -> list[DocumentInfo]:
    return pipeline.list_documents()


@api.delete("/documents/{doc_id}", status_code=204)
def delete_document(doc_id: str, pipeline: Pipeline) -> None:
    if not pipeline.delete_document(doc_id):
        raise HTTPException(404, "Document not found.")


def create_app(settings: Settings | None = None, pipeline: RagPipeline | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Models load before the first request, so a broken setup fails at startup.
        app.state.pipeline = pipeline or RagPipeline(settings or get_settings())
        yield
        if pipeline is None:
            app.state.pipeline.close()

    app = FastAPI(title="RAG Pipeline with Hybrid Search", version="1.0.0", lifespan=lifespan)
    app.include_router(api)

    @app.get("/api/health")
    def health(pipeline: Pipeline) -> dict[str, str]:
        return {"status": "ok", "mode": pipeline.generator.mode}

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(INDEX_PAGE)

    return app


app = create_app()

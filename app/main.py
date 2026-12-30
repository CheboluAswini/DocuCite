"""FastAPI backend for DocuCite RAG."""

import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from app.ingestion import SUPPORTED_EXTENSIONS, ingest_files
from app.rag_chain import RAGChain
from app.schemas import IngestResponse, QueryRequest, QueryResponse
from app.vector_store import HybridVectorStore

app = FastAPI(
    title="DocuCite RAG API",
    description="Hybrid Search (ChromaDB + BM25) Document Q&A with Grounded Citations",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

vector_store = HybridVectorStore()
rag_chain = RAGChain(vector_store=vector_store)


@app.get("/health")
def health_check() -> dict:
    """Return service health and total indexed chunk count."""
    return {
        "status": "ok",
        "indexed_chunks": vector_store.count(),
    }


@app.get("/docs-list")
def list_documents() -> dict:
    """Return the list of currently indexed document filenames."""
    return {"documents": vector_store.list_sources()}


@app.post("/ingest", response_model=IngestResponse)
async def ingest_documents(files: list[UploadFile] = File(...)) -> IngestResponse:  # noqa: B008
    """Upload and index one or more .md, .txt, or .pdf files."""
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    tmp_dir = Path(tempfile.mkdtemp(prefix="docucite_"))
    saved_paths: list[Path] = []

    try:
        for upload in files:
            filename = Path(upload.filename or "untitled").name
            ext = Path(filename).suffix.lower()
            if ext not in SUPPORTED_EXTENSIONS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file '{filename}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}",
                )
            dest = tmp_dir / filename
            with dest.open("wb") as buffer:
                shutil.copyfileobj(upload.file, buffer)
            saved_paths.append(dest)

        chunks, processed_files = ingest_files(saved_paths)
        chunks_added = vector_store.add_documents(chunks)

        return IngestResponse(
            status="success",
            files_processed=processed_files,
            chunks_added=chunks_added,
            total_chunks=vector_store.count(),
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.post("/query", response_model=QueryResponse)
def query_documents(request: QueryRequest) -> QueryResponse:
    """Run hybrid search and RAG generation for a user question."""
    result = rag_chain.run(question=request.question, top_k=request.top_k)
    return QueryResponse(**result)


@app.post("/query/stream")
def query_documents_stream(request: QueryRequest) -> StreamingResponse:
    """Stream grounded RAG tokens and final citations via Server-Sent Events (SSE)."""
    return StreamingResponse(
        rag_chain.stream(question=request.question, top_k=request.top_k),
        media_type="text/event-stream",
    )

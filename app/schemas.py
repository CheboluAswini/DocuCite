"""Pydantic schemas for API requests and responses."""


from pydantic import BaseModel, Field


class IngestResponse(BaseModel):
    """Response returned after ingesting one or more documents."""

    status: str = "success"
    files_processed: list[str]
    chunks_added: int
    total_chunks: int


class QueryRequest(BaseModel):
    """Request payload for querying the RAG pipeline."""

    question: str = Field(..., min_length=1, description="User question about the indexed docs.")
    top_k: int | None = Field(default=None, ge=1, le=20, description="Number of chunks to retrieve.")


class Citation(BaseModel):
    """A single grounded citation mapping back to a retrieved chunk."""

    index: int
    source: str
    chunk_id: str
    page: int | None = None
    snippet: str


class QueryResponse(BaseModel):
    """Response payload containing the grounded answer, citations, and latency."""

    answer: str
    citations: list[Citation]
    latency_ms: float

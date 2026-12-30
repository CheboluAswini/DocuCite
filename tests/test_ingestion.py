"""Unit tests for document loading, chunking, and citation parsing."""

from pathlib import Path

import pytest

from app.ingestion import chunk_documents, load_file
from app.rag_chain import _extract_cited_indices, format_sources


def test_load_markdown_file(tmp_path: Path) -> None:
    md_file = tmp_path / "sample.md"
    md_file.write_text("# Title\n\nSome technical content.", encoding="utf-8")

    docs = load_file(md_file)
    assert len(docs) == 1
    assert docs[0].metadata["source"] == "sample.md"
    assert "Some technical content." in docs[0].page_content


def test_load_unsupported_extension(tmp_path: Path) -> None:
    bad_file = tmp_path / "image.png"
    bad_file.write_bytes(b"fake")

    with pytest.raises(ValueError, match="Unsupported file type"):
        load_file(bad_file)


def test_chunk_documents_preserves_metadata(tmp_path: Path) -> None:
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("Word " * 400, encoding="utf-8")

    docs = load_file(txt_file)
    chunks = chunk_documents(docs, chunk_size=200, chunk_overlap=40)

    assert len(chunks) > 1
    for idx, chunk in enumerate(chunks):
        assert chunk.metadata["source"] == "notes.txt"
        assert chunk.metadata["chunk_id"] == f"notes.txt::chunk_{idx}"


def test_format_sources_and_extract_citations() -> None:
    chunks = [
        {"id": "a::chunk_0", "text": "FastAPI uses Pydantic.", "metadata": {"source": "a.md", "chunk_id": "a::chunk_0"}},
        {"id": "b::chunk_0", "text": "Docker uses images.", "metadata": {"source": "b.md", "chunk_id": "b::chunk_0"}},
    ]
    formatted = format_sources(chunks)
    assert "[1] (source: a.md, chunk_id: a::chunk_0)" in formatted
    assert "[2] (source: b.md, chunk_id: b::chunk_0)" in formatted

    indices = _extract_cited_indices("FastAPI uses Pydantic [1] and Docker [2][99][1].", max_idx=2)
    assert indices == [1, 2]

"""Integration tests for FastAPI endpoints using TestClient."""

from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_endpoint() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert isinstance(data["indexed_chunks"], int)


def test_docs_list_endpoint() -> None:
    resp = client.get("/docs-list")
    assert resp.status_code == 200
    assert "documents" in resp.json()


def test_ingest_rejects_unsupported_file() -> None:
    resp = client.post(
        "/ingest",
        files={"files": ("bad.exe", b"binary", "application/octet-stream")},
    )
    assert resp.status_code == 400
    assert "Unsupported file" in resp.json()["detail"]


def test_query_endpoint_with_mocked_rag() -> None:
    mock_result = {
        "answer": "FastAPI returns 422 on validation errors [1].",
        "citations": [
            {
                "index": 1,
                "source": "fastapi_guide.md",
                "chunk_id": "fastapi_guide.md::chunk_0",
                "page": None,
                "snippet": "FastAPI returns an HTTP 422 Unprocessable Entity response.",
            }
        ],
        "latency_ms": 12.5,
    }
    with patch("app.main.rag_chain.run", return_value=mock_result):
        resp = client.post("/query", json={"question": "What status code on validation error?"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["answer"] == mock_result["answer"]
        assert len(body["citations"]) == 1
        assert body["citations"][0]["source"] == "fastapi_guide.md"


def test_query_stream_endpoint() -> None:
    def fake_stream(question: str, top_k=None):
        yield 'data: {"type": "token", "content": "Hello "}\n\n'
        yield 'data: {"type": "done", "citations": [], "latency_ms": 5.0}\n\n'

    with patch("app.main.rag_chain.stream", side_effect=fake_stream):
        resp = client.post("/query/stream", json={"question": "Hi?"})
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        assert '"type": "token"' in resp.text
        assert '"type": "done"' in resp.text

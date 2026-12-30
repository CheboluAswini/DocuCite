"""RAG chain with grounded inline citations and strict abstention."""

import json
import re
import time
from collections.abc import Iterator
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import get_settings
from app.schemas import Citation
from app.vector_store import HybridVectorStore

ABSTENTION_TEXT = "I could not find this information in the provided documentation."

SYSTEM_PROMPT = f"""You are DocuCite RAG, a precise technical documentation assistant.
Answer the user's question strictly using ONLY the numbered sources provided below.

Rules:
1. Every factual claim must include inline citations like [1] or [2] matching the source numbers.
2. Do NOT use outside knowledge or make assumptions beyond the provided text.
3. If the provided sources do not contain enough information to answer the question, respond EXACTLY with:
{ABSTENTION_TEXT}
"""


def format_sources(chunks: list[dict[str, Any]]) -> str:
    """Format retrieved chunks as numbered sources for the LLM prompt."""
    formatted = []
    for idx, chunk in enumerate(chunks, start=1):
        meta = chunk.get("metadata", {})
        source = meta.get("source", "unknown")
        chunk_id = meta.get("chunk_id", chunk.get("id", "unknown"))
        formatted.append(f"[{idx}] (source: {source}, chunk_id: {chunk_id})\n{chunk['text']}")
    return "\n\n---\n\n".join(formatted)


def _extract_cited_indices(answer: str, max_idx: int) -> list[int]:
    """Extract unique 1-based citation indices like [1], [2] from the answer."""
    matches = re.findall(r"\[(\d+)\]", answer)
    seen = set()
    indices = []
    for m in matches:
        idx = int(m)
        if 1 <= idx <= max_idx and idx not in seen:
            seen.add(idx)
            indices.append(idx)
    return indices


class RAGChain:
    """Orchestrates hybrid retrieval and grounded LLM generation."""

    def __init__(self, vector_store: HybridVectorStore) -> None:
        self.vector_store = vector_store
        self.settings = get_settings()

    def _get_llm(self) -> ChatGoogleGenerativeAI:
        api_key = self.settings.google_api_key.strip()
        if not api_key or api_key == "your_google_api_key_here":
            raise ValueError(
                "GOOGLE_API_KEY is not configured. Please set a valid key in your .env file."
            )
        return ChatGoogleGenerativeAI(
            model=self.settings.model_name,
            google_api_key=api_key,
            temperature=0.0,
        )

    def run(self, question: str, top_k: int | None = None) -> dict[str, Any]:
        """Run hybrid search and generate a grounded answer with citations."""
        start_time = time.perf_counter()
        k = top_k or self.settings.top_k

        retrieved = self.vector_store.hybrid_search(question, top_k=k)
        if not retrieved:
            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            return {
                "answer": ABSTENTION_TEXT,
                "citations": [],
                "latency_ms": latency_ms,
            }

        context_str = format_sources(retrieved)
        user_prompt = f"Sources:\n{context_str}\n\nQuestion: {question}"

        try:
            llm = self._get_llm()
            response = llm.invoke(
                [
                    SystemMessage(content=SYSTEM_PROMPT),
                    HumanMessage(content=user_prompt),
                ]
            )
            answer = response.content if isinstance(response.content, str) else str(response.content)
            answer = answer.strip()
        except ValueError as exc:
            answer = f"Configuration Error: {exc}"
        except Exception as exc:  # noqa: BLE001
            answer = f"LLM Error: Failed to generate response ({exc})."

        citations: list[Citation] = []
        if answer != ABSTENTION_TEXT and not answer.startswith(("Configuration Error:", "LLM Error:")):
            cited_indices = _extract_cited_indices(answer, len(retrieved))
            if not cited_indices:
                cited_indices = list(range(1, len(retrieved) + 1))

            for idx in cited_indices:
                chunk = retrieved[idx - 1]
                meta = chunk.get("metadata", {})
                citations.append(
                    Citation(
                        index=idx,
                        source=meta.get("source", "unknown"),
                        chunk_id=meta.get("chunk_id", chunk.get("id", "unknown")),
                        page=meta.get("page"),
                        snippet=chunk["text"],
                    )
                )

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        return {
            "answer": answer,
            "citations": citations,
            "latency_ms": latency_ms,
        }

    def stream(self, question: str, top_k: int | None = None) -> Iterator[str]:
        """Stream SSE events: token chunks followed by final citations & latency."""
        start_time = time.perf_counter()
        k = top_k or self.settings.top_k
        retrieved = self.vector_store.hybrid_search(question, top_k=k)

        if not retrieved:
            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            yield f"data: {json.dumps({'type': 'token', 'content': ABSTENTION_TEXT})}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'citations': [], 'latency_ms': latency_ms})}\n\n"
            return

        context_str = format_sources(retrieved)
        user_prompt = f"Sources:\n{context_str}\n\nQuestion: {question}"
        full_answer = []

        try:
            llm = self._get_llm()
            for chunk in llm.stream(
                [
                    SystemMessage(content=SYSTEM_PROMPT),
                    HumanMessage(content=user_prompt),
                ]
            ):
                token = chunk.content if isinstance(chunk.content, str) else str(chunk.content)
                if token:
                    full_answer.append(token)
                    yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"
        except Exception as exc:  # noqa: BLE001
            err_msg = f"LLM Error: Failed to generate response ({exc})."
            full_answer = [err_msg]
            yield f"data: {json.dumps({'type': 'token', 'content': err_msg})}\n\n"

        answer_text = "".join(full_answer).strip()
        citations: list[dict[str, Any]] = []
        if answer_text != ABSTENTION_TEXT and not answer_text.startswith(("Configuration Error:", "LLM Error:")):
            cited_indices = _extract_cited_indices(answer_text, len(retrieved))
            if not cited_indices:
                cited_indices = list(range(1, len(retrieved) + 1))
            for idx in cited_indices:
                c = retrieved[idx - 1]
                meta = c.get("metadata", {})
                citations.append(
                    Citation(
                        index=idx,
                        source=meta.get("source", "unknown"),
                        chunk_id=meta.get("chunk_id", c.get("id", "unknown")),
                        page=meta.get("page"),
                        snippet=c["text"],
                    ).model_dump()
                )

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        yield f"data: {json.dumps({'type': 'done', 'citations': citations, 'latency_ms': latency_ms})}\n\n"

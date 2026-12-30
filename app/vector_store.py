"""Hybrid vector store combining ChromaDB (semantic) and BM25Okapi (lexical) via RRF."""

import re
from pathlib import Path
from typing import Any

import chromadb
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from app.config import get_settings


def _tokenize(text: str) -> list[str]:
    """Simple lowercase alphanumeric tokenizer for BM25."""
    return re.findall(r"\w+", text.lower())


class HybridVectorStore:
    """Manages ChromaDB persistence and an in-memory BM25Okapi index."""

    COLLECTION_NAME = "docucite_chunks"

    def __init__(self, persist_dir: str | None = None, embedding_model: str | None = None) -> None:
        settings = get_settings()
        self.persist_dir = persist_dir or settings.chroma_dir
        Path(self.persist_dir).mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(path=self.persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        self.embedder = SentenceTransformer(embedding_model or settings.embedding_model)
        self.reranker = (
            CrossEncoder(settings.reranker_model) if settings.use_reranker else None
        )

        self._bm25: BM25Okapi | None = None
        self._bm25_docs: list[dict[str, Any]] = []
        self._rebuild_bm25()

    def _rebuild_bm25(self) -> None:
        """Rebuild the BM25 index from all documents currently in ChromaDB."""
        data = self.collection.get(include=["documents", "metadatas"])
        ids = data.get("ids") or []
        docs = data.get("documents") or []
        metas = data.get("metadatas") or []

        self._bm25_docs = [
            {"id": doc_id, "text": text, "metadata": meta or {}}
            for doc_id, text, meta in zip(ids, docs, metas)
        ]

        if self._bm25_docs:
            tokenized_corpus = [_tokenize(item["text"]) for item in self._bm25_docs]
            self._bm25 = BM25Okapi(tokenized_corpus)
        else:
            self._bm25 = None

    def add_documents(self, chunks: list[Document]) -> int:
        """Add chunks to ChromaDB, deduplicating by source filename first."""
        if not chunks:
            return 0

        # Deduplicate: remove existing chunks for any source being re-ingested
        sources = {c.metadata.get("source") for c in chunks if c.metadata.get("source")}
        for source in sources:
            self.collection.delete(where={"source": source})

        texts = [c.page_content for c in chunks]
        metadatas = [dict(c.metadata) for c in chunks]
        ids = [c.metadata["chunk_id"] for c in chunks]
        embeddings = self.embedder.encode(texts, show_progress_bar=False).tolist()

        self.collection.upsert(
            ids=ids,
            documents=texts,
            metadatas=metadatas,
            embeddings=embeddings,
        )
        self._rebuild_bm25()
        return len(chunks)

    def reset(self) -> None:
        """Clear all indexed documents from ChromaDB and BM25."""
        self.client.delete_collection(name=self.COLLECTION_NAME)
        self.collection = self.client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        self._bm25 = None
        self._bm25_docs = []

    def count(self) -> int:
        """Return total number of indexed chunks."""
        return self.collection.count()

    def list_sources(self) -> list[str]:
        """Return sorted list of unique indexed document filenames."""
        data = self.collection.get(include=["metadatas"])
        metas = data.get("metadatas") or []
        sources = {m["source"] for m in metas if m and "source" in m}
        return sorted(sources)

    def hybrid_search(self, query: str, top_k: int = 4, rrf_k: int = 60) -> list[dict[str, Any]]:
        """Combine ChromaDB semantic search and BM25 lexical search using Reciprocal Rank Fusion."""
        total = self.count()
        if total == 0:
            return []

        fetch_k = min(max(top_k * 3, 10), total)

        # 1. Semantic search via ChromaDB
        query_embedding = self.embedder.encode([query], show_progress_bar=False).tolist()
        chroma_res = self.collection.query(
            query_embeddings=query_embedding,
            n_results=fetch_k,
            include=["documents", "metadatas"],
        )
        chroma_ids = (chroma_res.get("ids") or [[]])[0]
        chroma_docs = (chroma_res.get("documents") or [[]])[0]
        chroma_metas = (chroma_res.get("metadatas") or [[]])[0]

        doc_map: dict[str, dict[str, Any]] = {}
        rrf_scores: dict[str, float] = {}

        for rank, (doc_id, text, meta) in enumerate(zip(chroma_ids, chroma_docs, chroma_metas), start=1):
            doc_map[doc_id] = {"id": doc_id, "text": text, "metadata": meta or {}}
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)

        # 2. Lexical search via BM25Okapi
        if self._bm25 is not None and self._bm25_docs:
            tokens = _tokenize(query)
            scores = self._bm25.get_scores(tokens)
            ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:fetch_k]
            for rank, idx in enumerate(ranked_indices, start=1):
                if scores[idx] <= 0:
                    continue
                item = self._bm25_docs[idx]
                doc_id = item["id"]
                doc_map.setdefault(doc_id, item)
                rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)

        # 3. Sort by fused RRF score (keep wider pool if reranking)
        candidate_k = min(max(top_k * 3, 12), total) if self.reranker else top_k
        sorted_ids = sorted(rrf_scores.keys(), key=lambda d: rrf_scores[d], reverse=True)[:candidate_k]
        candidates = [
            {
                "id": doc_id,
                "text": doc_map[doc_id]["text"],
                "metadata": doc_map[doc_id]["metadata"],
                "rrf_score": round(rrf_scores[doc_id], 6),
            }
            for doc_id in sorted_ids
        ]

        # 4. Cross-Encoder Reranking (Two-Stage Retrieval)
        if self.reranker and len(candidates) > 1:
            pairs = [(query, c["text"]) for c in candidates]
            ce_scores = self.reranker.predict(pairs)
            for c, score in zip(candidates, ce_scores):
                c["rerank_score"] = round(float(score), 6)
            candidates.sort(key=lambda c: c["rerank_score"], reverse=True)

        return candidates[:top_k]

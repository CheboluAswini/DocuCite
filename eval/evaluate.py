"""Automated evaluation harness for DocuCite RAG (Hit Rate@4, Abstention, Latency)."""

import json
import sys
import time
from pathlib import Path

# Ensure project root is on sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import get_settings
from app.ingestion import ingest_files
from app.rag_chain import ABSTENTION_TEXT, RAGChain, format_sources
from app.vector_store import HybridVectorStore

JUDGE_PROMPT = """You are a strict RAG faithfulness judge.
Given a Context and an Answer, determine if EVERY factual claim in the Answer is directly supported by the Context.
Respond with ONLY a JSON object: {"faithful": true} or {"faithful": false}."""


def judge_faithfulness(llm: ChatGoogleGenerativeAI, answer: str, context: str) -> bool:
    """Use LLM-as-a-Judge to verify if an answer is strictly faithful to retrieved context."""
    try:
        resp = llm.invoke(
            [
                SystemMessage(content=JUDGE_PROMPT),
                HumanMessage(content=f"Context:\n{context}\n\nAnswer:\n{answer}"),
            ]
        )
        text = resp.content if isinstance(resp.content, str) else str(resp.content)
        return '"faithful": true' in text.lower() or "'faithful': true" in text.lower()
    except Exception:  # noqa: BLE001
        return False


def main() -> None:
    settings = get_settings()
    sample_dir = ROOT_DIR / "sample_docs"
    eval_file = ROOT_DIR / "eval" / "test_questions.json"

    questions = json.loads(eval_file.read_text(encoding="utf-8"))
    sample_files = sorted(sample_dir.glob("*"))

    print(f"Indexing {len(sample_files)} sample documents...")
    store = HybridVectorStore(persist_dir=str(ROOT_DIR / "data" / "eval_chroma_db"))
    store.reset()
    chunks, _ = ingest_files(sample_files)
    store.add_documents(chunks)
    print(f"Indexed {store.count()} chunks.\n")

    has_api_key = bool(
        settings.google_api_key.strip()
        and settings.google_api_key.strip() != "your_google_api_key_here"
    )
    chain = RAGChain(vector_store=store) if has_api_key else None

    answerable_qs = [q for q in questions if q["answerable"]]
    unanswerable_qs = [q for q in questions if not q["answerable"]]

    hits = 0
    latencies = []

    for q in answerable_qs:
        start = time.perf_counter()
        results = store.hybrid_search(q["question"], top_k=4)
        elapsed_ms = (time.perf_counter() - start) * 1000
        latencies.append(elapsed_ms)

        sources = [r["metadata"].get("source") for r in results]
        combined_text = " ".join(r["text"] for r in results)

        source_hit = q["expected_source"] in sources
        keyword_hit = (
            q["expected_keyword"].lower() in combined_text.lower()
            if q["expected_keyword"]
            else True
        )
        if source_hit and keyword_hit:
            hits += 1

    hit_rate = (hits / len(answerable_qs)) * 100 if answerable_qs else 0.0
    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0

    abstention_str = "N/A (no GOOGLE_API_KEY)"
    citation_prec_str = "N/A (no GOOGLE_API_KEY)"
    groundedness_str = "N/A (no GOOGLE_API_KEY)"
    faithfulness_str = "N/A (no GOOGLE_API_KEY)"

    if chain is not None:
        judge_llm = chain._get_llm()
        abstained = 0
        for q in unanswerable_qs:
            res = chain.run(q["question"], top_k=4)
            latencies.append(res["latency_ms"])
            if res["answer"].strip() == ABSTENTION_TEXT:
                abstained += 1
        abstention_acc = (abstained / len(unanswerable_qs)) * 100 if unanswerable_qs else 0.0
        abstention_str = f"{abstention_acc:.1f}% ({abstained}/{len(unanswerable_qs)})"

        cited_expected = 0
        grounded_answers = 0
        faithful_answers = 0
        for q in answerable_qs:
            res = chain.run(q["question"], top_k=4)
            latencies.append(res["latency_ms"])
            cits = res.get("citations", [])
            if cits and res["answer"].strip() != ABSTENTION_TEXT:
                grounded_answers += 1
                if any(c.source == q["expected_source"] for c in cits):
                    cited_expected += 1
                retrieved = store.hybrid_search(q["question"], top_k=4)
                if judge_faithfulness(judge_llm, res["answer"], format_sources(retrieved)):
                    faithful_answers += 1

        cit_prec = (cited_expected / len(answerable_qs)) * 100 if answerable_qs else 0.0
        ground_rate = (grounded_answers / len(answerable_qs)) * 100 if answerable_qs else 0.0
        faith_rate = (faithful_answers / len(answerable_qs)) * 100 if answerable_qs else 0.0
        citation_prec_str = f"{cit_prec:.1f}% ({cited_expected}/{len(answerable_qs)})"
        groundedness_str = f"{ground_rate:.1f}% ({grounded_answers}/{len(answerable_qs)})"
        faithfulness_str = f"{faith_rate:.1f}% ({faithful_answers}/{len(answerable_qs)})"
        avg_latency = sum(latencies) / len(latencies)

    print("| Metric | Result |")
    print("| :--- | :--- |")
    print(f"| **Hit Rate@4** | {hit_rate:.1f}% ({hits}/{len(answerable_qs)}) |")
    print(f"| **Citation Precision** | {citation_prec_str} |")
    print(f"| **Groundedness Rate** | {groundedness_str} |")
    print(f"| **Faithfulness (LLM-as-a-Judge)** | {faithfulness_str} |")
    print(f"| **Abstention Accuracy** | {abstention_str} |")
    print(f"| **Average Latency (ms)** | {avg_latency:.2f} ms |")


if __name__ == "__main__":
    main()

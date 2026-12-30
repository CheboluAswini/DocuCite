# DocuCite RAG

**DocuCite RAG** is a production-ready **Retrieval-Augmented Generation (RAG)** Document Q&A application scoped to technical documentation (`.md`, `.txt`, `.pdf`). It combines **two-stage hybrid search** (ChromaDB semantic vectors + `BM25Okapi` lexical search merged via Reciprocal Rank Fusion, followed by Cross-Encoder reranking), **grounded inline citations**, **strict abstention**, **SSE token streaming**, and an **automated evaluation harness**.

---

## Why This Project Exists

Standard LLMs hallucinate or lack knowledge of private, internal, or fast-changing technical documentation. Meanwhile, naive vector-only RAG pipelines frequently miss exact technical identifiers—such as HTTP status codes (`422`), CLI flags (`--reload`), or SQL commands (`EXPLAIN (ANALYZE, BUFFERS)`).

**DocuCite RAG** solves both problems:
1. **Zero-Quota Local Retrieval**: Uses local `sentence-transformers` (`all-MiniLM-L6-v2`) and `BM25Okapi` so document ingestion, indexing, and retrieval cost **\$0** and require no paid embedding APIs.
2. **High-Precision Two-Stage Retrieval**: Combines dense semantic search + sparse keyword search via Reciprocal Rank Fusion (RRF), then reranks candidates with `cross-encoder/ms-marco-MiniLM-L-6-v2`.
3. **Verifiable Trust**: Every factual claim is backed by inline `[1]`, `[2]` citations mapped to exact source filenames, `chunk_id`s, and text snippets—or strict abstention when the answer is not in the docs.

---

## Architecture & Execution Flow

```mermaid
flowchart LR
    U[User / Streamlit UI] -->|POST /ingest| API[FastAPI Backend]
    U -->|POST /query or /query/stream| API
    API --> ING[Ingestion & Chunking<br/>pypdf + RecursiveCharacterTextSplitter]
    ING --> VS[(Hybrid Vector Store<br/>ChromaDB + BM25Okapi)]
    API --> VS
    VS -->|RRF Candidate Pool| CE[Cross-Encoder Reranker<br/>ms-marco-MiniLM-L-6-v2]
    CE -->|Top-K Chunks| RAG[RAG Chain<br/>Gemini + Strict Citations]
    RAG -->|SSE Tokens + Citations + Latency| API
    API --> U
```

### Step-by-Step Execution Flow
1. **Startup**: FastAPI (`app/main.py`) initializes `HybridVectorStore` (`./data/chroma_db`) and rebuilds the in-memory `BM25Okapi` index from persisted ChromaDB chunks.
2. **Ingestion (`POST /ingest`)**: Uploaded `.md`, `.txt`, and `.pdf` files are parsed (`pypdf` for PDFs), split into overlapping chunks (`chunk_size=700`, `chunk_overlap=120`) with Markdown/code-friendly separators, deduplicated by `source` filename, embedded with `all-MiniLM-L6-v2`, and stored in ChromaDB.
3. **Two-Stage Hybrid Retrieval**:
   - **Stage 1 (Recall)**: Queries ChromaDB (semantic) and `BM25Okapi` (lexical) in parallel, merging ranks via Reciprocal Rank Fusion ($\text{score} = \sum \frac{1}{60 + \text{rank}}$).
   - **Stage 2 (Precision)**: Reranks the RRF candidate pool using `cross-encoder/ms-marco-MiniLM-L-6-v2` down to `top_k`.
4. **Grounded Generation (`POST /query` & `POST /query/stream`)**: Formats top-K chunks as `[1] (source: ..., chunk_id: ...)` and prompts Gemini (`temperature=0.0`) to cite inline `[1]` or abstain with `"I could not find this information in the provided documentation."`.
5. **UI Rendering**: Streamlit (`frontend/streamlit_app.py`) streams tokens live via SSE, displays latency in milliseconds, and renders expandable **Sources & Citations** cards.

---

## Tech Stack (What, Where, How, Why)

| Technology | Where Used | How & Why It Is Used |
| :--- | :--- | :--- |
| **FastAPI + Uvicorn** | `app/main.py` | High-performance async REST & SSE streaming backend with automatic OpenAPI docs (`/docs`). |
| **Pydantic v2** | `app/config.py`, `app/schemas.py` | Strict request/response validation and `.env` configuration management. |
| **LangChain Core & Splitters** | `app/ingestion.py`, `app/rag_chain.py` | Document abstraction and `RecursiveCharacterTextSplitter` with Markdown/code-aware separators. |
| **ChromaDB** | `app/vector_store.py` | Local persistent vector database (`PersistentClient`) with zero external DB hosting cost. |
| **rank-bm25** | `app/vector_store.py` | Fast lexical keyword scoring (`BM25Okapi`) for exact CLI flags, error codes, and identifiers. |
| **Sentence-Transformers** | `app/vector_store.py` | Local `all-MiniLM-L6-v2` bi-encoder for embeddings + `ms-marco-MiniLM-L-6-v2` cross-encoder for reranking. |
| **Google Gemini (`langchain-google-genai`)** | `app/rag_chain.py` | Fast, low-cost/free-tier LLM generation with token streaming. |
| **Streamlit** | `frontend/streamlit_app.py` | Interactive UI for document uploads, live SSE streaming answers, and expandable citation cards. |
| **Pytest + Ruff + GitHub Actions** | `tests/`, `.github/workflows/ci.yml` | Automated unit/integration testing, linting, and CI on every push/PR. |

---

## Distinctions vs. Existing Open-Source RAG Projects

While open-source repositories like `ShashankS1011/advanced-hybrid-rag`, `sumit-sngh/rag-doc-tool`, `SAMithila/rag-document-intelligence`, and `Himanshu-Sheta/hybrid-rag-chatbot` also implement hybrid RAG, **DocuCite RAG** stands out in three ways:
1. **Built-in Quantitative Evaluation Harness**: Ships with `eval/evaluate.py` and `eval/test_questions.json` to benchmark **Hit Rate@4**, **Citation Precision**, **Groundedness Rate**, **Abstention Accuracy**, and **Average Latency (ms)** out of the box.
2. **Zero-Cost Local Two-Stage Retrieval**: Combines local `all-MiniLM-L6-v2` + `BM25Okapi` + `ms-marco-MiniLM-L-6-v2` reranking with zero embedding API costs, paired with a clean modular FastAPI + SSE streaming architecture.
3. **Production Engineering Rigor**: Includes `pytest` unit/integration tests with mocked LLM responses, `ruff` linting, and a ready-to-run GitHub Actions CI pipeline.

---

## Advantages & Use Cases
- **Zero Hallucination Tolerance**: Strict system prompt + abstention rule ensures the assistant never fabricates answers outside your docs.
- **Developer & DevOps Knowledge Base**: Ideal for querying internal runbooks, API guides, Docker/Kubernetes configs, and database manuals.
- **Full Auditability**: Every answer links directly to the exact source file, chunk ID, and text snippet.

---

## Quickstart (Run Locally)

### 1. Clone & Install Dependencies

**Windows (PowerShell):**
```powershell
git clone https://github.com/CheboluAswini/DocuCite.git
cd DocuCite
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

**macOS / Linux:**
```bash
git clone https://github.com/CheboluAswini/DocuCite.git
cd DocuCite
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and set your `GOOGLE_API_KEY` (get a free key from Google AI Studio).

### 2. Start the FastAPI Backend
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 3. Start the Streamlit Frontend
In a new terminal (with `.venv` activated):
```bash
streamlit run frontend/streamlit_app.py
```

### 4. How to Use the Application
1. Open the Streamlit URL shown in your terminal (usually `http://localhost:8501`).
2. In the **sidebar**, upload `.md`, `.txt`, or `.pdf` files (or try the files in `sample_docs/`) and click **Index Documents**.
3. Type a technical question in the main input box and click **Ask** to watch the grounded answer stream live with expandable **Sources & Citations** cards.

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Health check and total indexed chunk count |
| `GET` | `/docs-list` | List currently indexed document filenames |
| `POST` | `/ingest` | Upload and index `.md`, `.txt`, or `.pdf` files |
| `POST` | `/query` | Query indexed docs and receive grounded answer + citations |
| `POST` | `/query/stream` | Stream grounded tokens and final citations via SSE |

---

## Evaluation Results & Testing

Run the automated evaluation harness against `sample_docs/`:
```bash
python eval/evaluate.py
```

| Metric | Result |
| :--- | :--- |
| **Hit Rate@4** | 100.0% (12/12) |
| **Citation Precision** | Requires `GOOGLE_API_KEY` |
| **Groundedness Rate** | Requires `GOOGLE_API_KEY` |
| **Abstention Accuracy** | Requires `GOOGLE_API_KEY` |
| **Average Latency (ms)** | 174.78 ms |

Run unit & integration tests and linting:
```bash
ruff check app/ frontend/ eval/ tests/
pytest -v tests/
```

---

## Further Extensions & Roadmap
- **Multi-Tenant Workspaces**: Isolate ChromaDB collections per user or project.
- **Persistent Lexical Engine**: Replace in-memory `BM25Okapi` with Tantivy or SQLite FTS5 for million-scale document corpora.
- **Conversational Memory**: Add multi-turn chat history with query contextualization.
- **RAGAS / LLM-as-a-Judge**: Automate faithfulness scoring in CI.

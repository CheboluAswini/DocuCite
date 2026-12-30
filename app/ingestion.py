"""Document loading and chunking for .md, .txt, and .pdf files."""

from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.config import get_settings

SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf"}

MARKDOWN_CODE_SEPARATORS = [
    "\n## ",
    "\n### ",
    "\n#### ",
    "\n```",
    "\n\n",
    "\n",
    " ",
    "",
]


def load_file(file_path: Path) -> list[Document]:
    """Load a .md, .txt, or .pdf file into LangChain Document objects."""
    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}")

    filename = file_path.name

    if ext in {".md", ".txt"}:
        text = file_path.read_text(encoding="utf-8", errors="replace")
        if not text.strip():
            return []
        return [Document(page_content=text, metadata={"source": filename})]

    # PDF loading via pypdf
    reader = PdfReader(str(file_path))
    docs: list[Document] = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            docs.append(
                Document(
                    page_content=text,
                    metadata={"source": filename, "page": page_num},
                )
            )
    return docs


def chunk_documents(
    docs: list[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    """Split documents into overlapping chunks with deterministic chunk_ids."""
    settings = get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or settings.chunk_size,
        chunk_overlap=chunk_overlap or settings.chunk_overlap,
        separators=MARKDOWN_CODE_SEPARATORS,
        length_function=len,
    )
    chunks = splitter.split_documents(docs)

    for idx, chunk in enumerate(chunks):
        source = chunk.metadata.get("source", "unknown")
        chunk.metadata["chunk_id"] = f"{source}::chunk_{idx}"

    return chunks


def ingest_files(file_paths: list[Path]) -> tuple[list[Document], list[str]]:
    """Load and chunk multiple files, returning (all_chunks, processed_filenames)."""
    all_chunks: list[Document] = []
    processed_files: list[str] = []

    for path in file_paths:
        raw_docs = load_file(path)
        if not raw_docs:
            continue
        chunks = chunk_documents(raw_docs)
        all_chunks.extend(chunks)
        processed_files.append(path.name)

    return all_chunks, processed_files

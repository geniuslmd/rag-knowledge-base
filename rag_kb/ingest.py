"""Ingest documents into a local Chroma index.

Usage:
    python -m rag_kb.ingest [data_dir] [--index-dir DIR]

Loads .txt / .md / .pdf files, splits them into chunks, embeds them with
the configured local embedding model and stores them in a persistent
Chroma collection on disk (via the official langchain-chroma package).
Rebuilding replaces the previous index wholesale.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config
from .embeddings import get_embeddings

SUPPORTED = {".txt", ".md", ".pdf"}


def _load_pdf(path: Path) -> list[Document]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return [
        Document(
            page_content=page.extract_text() or "",
            metadata={"source": path.name, "page": page_number},
        )
        for page_number, page in enumerate(reader.pages)
    ]


def load_documents(data_dir: Path) -> list[Document]:
    """Load every supported file under data_dir (recursively)."""
    docs: list[Document] = []
    for path in sorted(data_dir.rglob("*")):
        if path.suffix.lower() not in SUPPORTED or not path.is_file():
            continue
        if path.suffix.lower() == ".pdf":
            docs.extend(_load_pdf(path))
        else:
            text = path.read_text(encoding="utf-8")
            docs.append(Document(page_content=text, metadata={"source": path.name}))
    return docs


def split_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(docs)
    # Record a per-source chunk number for citations.
    counters: dict[str, int] = {}
    for chunk in chunks:
        source = chunk.metadata.get("source", "?")
        counters[source] = counters.get(source, 0) + 1
        chunk.metadata["chunk"] = counters[source]
    return chunks


def build_index(data_dir: Path, index_dir: Path) -> int:
    docs = load_documents(data_dir)
    if not docs:
        raise SystemExit(f"No .txt/.md/.pdf documents found in {data_dir}")
    chunks = split_documents(docs)
    embeddings = get_embeddings()
    # Rebuild is all-or-nothing: drop any previous persisted index first so
    # re-ingesting never appends duplicates to the collection.
    if index_dir.exists():
        shutil.rmtree(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    Chroma.from_documents(
        chunks,
        embeddings,
        collection_name=config.COLLECTION_NAME,
        persist_directory=str(index_dir),
    )
    return len(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the Chroma index.")
    parser.add_argument(
        "data_dir",
        nargs="?",
        default=str(config.DEFAULT_DATA_DIR),
        help="Directory with .txt/.md/.pdf documents (default: ./data)",
    )
    parser.add_argument("--index-dir", default=str(config.INDEX_DIR))
    args = parser.parse_args()
    n = build_index(Path(args.data_dir), Path(args.index_dir))
    print(f"Indexed {n} chunks -> {args.index_dir}")


if __name__ == "__main__":
    main()

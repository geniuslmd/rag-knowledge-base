"""Ingest documents into a local Chroma index.

Usage:
    python -m rag_kb.ingest [data_dir] [--index-dir DIR]

Loads .txt / .md / .pdf files, splits them into chunks, embeds them with
the configured local embedding model and stores them in a persistent
Chroma collection on disk (via the official langchain-chroma package).

Rebuilding replaces the previous index wholesale, but safely: the new
index is built in a temporary sibling directory and only swapped in once
it is complete, so a failed rebuild leaves the old index untouched. An
existing directory is only ever replaced if it is empty or carries the
marker file written by a previous build; anything else is refused.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import uuid
from pathlib import Path

from chromadb.api.shared_system_client import SharedSystemClient
from langchain_chroma import Chroma
from langchain_core.documents import Document
from . import config
from .chunking import make_chunker
from .embeddings import get_embeddings
from .store import MARKER

SUPPORTED = {".txt", ".md", ".pdf"}


def _load_pdf(path: Path, source: str) -> list[Document]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return [
        Document(
            page_content=page.extract_text() or "",
            metadata={"source": source, "page": page_number},
        )
        for page_number, page in enumerate(reader.pages)
    ]


def load_documents(data_dir: Path) -> list[Document]:
    """Load every supported file under data_dir (recursively).

    ``source`` is the path relative to data_dir (POSIX style), so files with
    the same name in different folders stay distinguishable in citations.
    """
    docs: list[Document] = []
    for path in sorted(data_dir.rglob("*")):
        if path.suffix.lower() not in SUPPORTED or not path.is_file():
            continue
        source = path.relative_to(data_dir).as_posix()
        if path.suffix.lower() == ".pdf":
            docs.extend(_load_pdf(path, source))
        else:
            text = path.read_text(encoding="utf-8")
            docs.append(Document(page_content=text, metadata={"source": source}))
    return docs


def split_documents(docs: list[Document]) -> list[Document]:
    """Split into chunks that fit the embedding model (see chunking.py).

    Chunk sizes are counted with EMBEDDING_MODEL's tokenizer for every
    backend, so the hf and hashing backends index identical chunks.
    """
    split = make_chunker(
        config.EMBEDDING_MODEL, config.CHUNK_TOKENS, config.CHUNK_OVERLAP_SENTENCES
    )
    chunks: list[Document] = []
    counters: dict[str, int] = {}
    for doc in docs:
        for text in split(doc.page_content):
            source = doc.metadata.get("source", "?")
            # Per-source chunk number for citations.
            counters[source] = counters.get(source, 0) + 1
            metadata = {**doc.metadata, "chunk": counters[source]}
            chunks.append(Document(page_content=text, metadata=metadata))
    return chunks


def check_replaceable(index_dir: Path) -> None:
    """Refuse to touch anything that is not recognisably a rag_kb index."""
    if not index_dir.exists():
        return
    if not index_dir.is_dir():
        raise SystemExit(f"Refusing to replace {index_dir}: it is not a directory.")
    if (index_dir / MARKER).is_file() or not any(index_dir.iterdir()):
        return
    raise SystemExit(
        f"Refusing to replace {index_dir}: it is not empty and has no {MARKER} "
        "marker, so it does not look like an index built by rag_kb. Choose "
        "another --index-dir, or delete the directory yourself."
    )


def _swap_in(new_dir: Path, index_dir: Path) -> None:
    """Replace index_dir with new_dir; restore the old index if that fails."""
    if not index_dir.exists():
        new_dir.rename(index_dir)
        return
    old_dir = index_dir.with_name(f".{index_dir.name}.old-{uuid.uuid4().hex[:8]}")
    index_dir.rename(old_dir)
    try:
        new_dir.rename(index_dir)
    except BaseException:
        old_dir.rename(index_dir)
        raise
    shutil.rmtree(old_dir)


def build_index(data_dir: Path, index_dir: Path, backend: str | None = None) -> int:
    backend = backend or config.EMBEDDING_BACKEND
    index_dir = Path(index_dir).resolve()
    check_replaceable(index_dir)
    docs = load_documents(Path(data_dir))
    if not docs:
        raise SystemExit(f"No .txt/.md/.pdf documents found in {data_dir}")
    chunks = split_documents(docs)
    embeddings = get_embeddings(backend)
    index_dir.parent.mkdir(parents=True, exist_ok=True)
    # Same parent directory, so the final rename stays on one filesystem.
    build_dir = Path(
        tempfile.mkdtemp(prefix=f".{index_dir.name}.building-", dir=index_dir.parent)
    )
    try:
        store = Chroma.from_documents(
            chunks,
            embeddings,
            # Stable ids: rebuilding the same data gives the same index.
            ids=[f"{c.metadata['source']}#{c.metadata['chunk']}" for c in chunks],
            collection_name=config.COLLECTION_NAME,
            persist_directory=str(build_dir),
        )
        store._client.close()
        # The marker goes in last: a half-built directory never carries it.
        (build_dir / MARKER).write_text(
            json.dumps(
                {
                    "backend": backend,
                    "model": config.EMBEDDING_MODEL if backend == "hf" else None,
                    "collection": config.COLLECTION_NAME,
                    "chunks": len(chunks),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        _swap_in(build_dir, index_dir)
    except BaseException:
        shutil.rmtree(build_dir, ignore_errors=True)
        raise
    # Chroma caches one client per path for the life of the process; drop the
    # cache so a later load in this process reads the new index, not the old.
    SharedSystemClient.clear_system_cache()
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

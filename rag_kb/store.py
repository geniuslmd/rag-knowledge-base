"""Load a previously built Chroma index."""

from __future__ import annotations

from pathlib import Path

from langchain_chroma import Chroma

from . import config
from .embeddings import get_embeddings


def load_store(index_dir: Path | None = None) -> Chroma:
    index_dir = index_dir or config.INDEX_DIR
    if not Path(index_dir).exists():
        raise SystemExit(
            f"Index not found at {index_dir}. Run `python -m rag_kb.ingest` first."
        )
    store = Chroma(
        collection_name=config.COLLECTION_NAME,
        persist_directory=str(index_dir),
        embedding_function=get_embeddings(),
    )
    if store._collection.count() == 0:
        raise SystemExit(
            f"Index at {index_dir} is empty. Run `python -m rag_kb.ingest` first."
        )
    return store

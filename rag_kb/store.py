"""Load a previously built Chroma index."""

from __future__ import annotations

import json
from pathlib import Path

from langchain_chroma import Chroma

from . import config
from .embeddings import get_embeddings

# Written by ingest.build_index into every index directory. It records how
# the index was embedded, so queries always use the same backend and model,
# and it marks the directory as safe for a later rebuild to replace.
MARKER = ".rag_kb_index.json"


def read_marker(index_dir: Path) -> dict:
    marker = Path(index_dir) / MARKER
    if not marker.is_file():
        raise SystemExit(
            f"No rag_kb index at {index_dir}. Run `python -m rag_kb.ingest` first."
        )
    return json.loads(marker.read_text(encoding="utf-8"))


def load_store(index_dir: Path | None = None) -> Chroma:
    index_dir = Path(index_dir or config.INDEX_DIR)
    meta = read_marker(index_dir)
    store = Chroma(
        collection_name=meta["collection"],
        persist_directory=str(index_dir),
        embedding_function=get_embeddings(meta["backend"], meta.get("model")),
    )
    if store._collection.count() == 0:
        raise SystemExit(
            f"Index at {index_dir} is empty. Run `python -m rag_kb.ingest` first."
        )
    return store

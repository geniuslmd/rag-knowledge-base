"""Load a previously built Chroma index."""

from __future__ import annotations

import json
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document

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


def retrieve(store: Chroma, query: str, k: int) -> list[Document]:
    """Top-k chunks, nearest first; equal distances are ordered by chunk id.

    Chroma returns tied results in arbitrary order, which made rankings
    (and eval scores) change between rebuilds. The query is embedded once;
    if the k-th distance ties with the farthest result fetched, more are
    fetched until every tied candidate is in hand.
    """
    total = store._collection.count()
    k = min(k, total)
    if k <= 0:
        return []
    embedding = store.embeddings.embed_query(query)
    fetch = min(total, 2 * k)
    while True:
        hits = store.similarity_search_by_vector_with_relevance_scores(embedding, k=fetch)
        hits = sorted(((round(dist, 6), doc.id or "", doc) for doc, dist in hits),
                      key=lambda h: (h[0], h[1]))
        if fetch >= total or hits[k - 1][0] < hits[-1][0]:
            return [doc for _, _, doc in hits[:k]]
        fetch = min(total, 2 * fetch)

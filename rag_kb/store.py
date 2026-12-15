"""The built index: the only module that talks to Chroma.

It uses chromadb's public client API (PersistentClient, get_collection,
count, get, close) and hands the client to langchain-chroma's Chroma
wrapper. The one reach into chromadb internals is isolated in
``forget_cached_clients`` below.
"""

from __future__ import annotations

import json
from pathlib import Path

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from .bm25 import BM25, reciprocal_rank_fusion
from .config import IndexSettings, check_k, check_retriever
from .embeddings import get_embeddings
from .errors import ConfigError, IndexNotFoundError

# Written by ingest.build_index into every index directory. It records the
# settings the index was built with, so queries always embed with the same
# backend, model and revision, and it marks the directory as safe for a
# later rebuild to replace.
MARKER = ".rag_kb_index.json"
MARKER_FORMAT = 2


def chunk_id(doc: Document) -> str:
    return f"{doc.metadata['source']}#{doc.metadata['chunk']}"


def read_marker(index_dir: Path) -> dict:
    marker = Path(index_dir) / MARKER
    if not marker.is_file():
        raise IndexNotFoundError(
            f"No rag_kb index at {index_dir}. Run `python -m rag_kb.ingest` first."
        )
    meta = json.loads(marker.read_text(encoding="utf-8"))
    if meta.get("format") != MARKER_FORMAT:
        raise IndexNotFoundError(
            f"The index at {index_dir} was built by an older version. "
            "Rebuild it with `python -m rag_kb.ingest`."
        )
    return meta


def write_marker(index_dir: Path, settings: IndexSettings, n_chunks: int) -> None:
    meta = {"format": MARKER_FORMAT, "settings": settings.to_dict(), "chunks": n_chunks}
    (Path(index_dir) / MARKER).write_text(json.dumps(meta, indent=2), encoding="utf-8")


def write_collection(
    directory: Path, chunks: list[Document], embeddings: Embeddings, collection: str
) -> None:
    client = chromadb.PersistentClient(path=str(directory))
    try:
        Chroma.from_documents(
            chunks,
            embeddings,
            # Stable ids: rebuilding the same data gives the same index.
            ids=[chunk_id(c) for c in chunks],
            collection_name=collection,
            client=client,
        )
    finally:
        client.close()


def forget_cached_clients() -> None:
    """Drop chromadb's per-path client cache after an index was replaced.

    chromadb keeps one shared "system" per path for the life of the process,
    so a PersistentClient opened later for the same path would reuse the one
    that points at the replaced files. ``clear_system_cache`` is chromadb's
    own way to drop it, but it lives in a module that is not part of the
    documented API, hence this single, isolated call.
    """
    from chromadb.api.shared_system_client import SharedSystemClient

    SharedSystemClient.clear_system_cache()


class Index:
    """A built index opened for search. Use as a context manager or close()."""

    def __init__(self, index_dir: Path):
        self.path = Path(index_dir)
        meta = read_marker(self.path)
        self.settings = IndexSettings(**meta["settings"])
        self.embeddings = get_embeddings(self.settings)
        self._client = chromadb.PersistentClient(path=str(self.path))
        self._collection = self._client.get_collection(self.settings.collection)
        self._store = Chroma(
            collection_name=self.settings.collection,
            embedding_function=self.embeddings,
            client=self._client,
        )
        self._bm25: BM25 | None = None
        self._by_id: dict[str, Document] | None = None
        if self.count() == 0:
            self.close()
            raise IndexNotFoundError(
                f"Index at {index_dir} is empty. Run `python -m rag_kb.ingest` first."
            )

    def __enter__(self) -> Index:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def count(self) -> int:
        return self._collection.count()

    def chunks(self) -> list[Document]:
        """Every chunk in the index, in id order."""
        data = self._collection.get(include=["documents", "metadatas"])
        docs = [
            Document(id=i, page_content=d, metadata=m or {})
            for i, d, m in zip(data["ids"], data["documents"], data["metadatas"], strict=True)
        ]
        return sorted(docs, key=lambda doc: doc.id)

    def dense(self, query: str, k: int) -> list[Document]:
        """Top-k chunks by embedding distance; ties are ordered by chunk id.

        Chroma returns tied results in arbitrary order, which made rankings
        change between rebuilds. The query is embedded once; if the k-th
        distance ties with the farthest result fetched, more are fetched
        until every tied candidate is in hand.
        """
        total = self.count()
        k = min(check_k(k), total)
        embedding = self.embeddings.embed_query(query)
        fetch = min(total, 2 * k)
        while True:
            hits = self._store.similarity_search_by_vector_with_relevance_scores(
                embedding, k=fetch
            )
            ranked = sorted(
                ((round(dist, 6), doc.id or "", doc) for doc, dist in hits),
                key=lambda h: (h[0], h[1]),
            )
            if fetch >= total or ranked[k - 1][0] < ranked[-1][0]:
                return [doc for _, _, doc in ranked[:k]]
            fetch = min(total, 2 * fetch)


    def bm25(self, query: str, k: int) -> list[Document]:
        """Top-k chunks by BM25 (only chunks sharing a term with the query)."""
        if self._bm25 is None:
            chunks = self.chunks()
            self._by_id = {c.id: c for c in chunks}
            self._bm25 = BM25([c.id for c in chunks], [c.page_content for c in chunks])
        return [self._by_id[i] for i in self._bm25.search(query, check_k(k))]

    def hybrid(self, query: str, k: int, depth: int | None = None) -> list[Document]:
        """Reciprocal rank fusion (c=60) of the dense and BM25 top-``depth`` lists.

        The depth defaults to k: each retriever contributes the list it would
        return on its own, and fusion re-ranks their union. Both lists then
        have the same length (BM25's is shorter only if fewer chunks match),
        so a chunk cannot win just by being in the list that stops early. A
        dense list as long as the corpus has no such cut-off: every chunk is
        in it, and any BM25 match outranks every chunk only dense found.
        """
        k = check_k(k)
        depth = k if depth is None else check_k(depth)
        if depth < k:
            raise ConfigError(f"The fusion depth ({depth}) must be at least k ({k}).")
        dense = self.dense(query, depth)
        lexical = self.bm25(query, depth)
        by_id = {d.id: d for d in dense + lexical}
        fused = reciprocal_rank_fusion([[d.id for d in dense], [d.id for d in lexical]], k)
        return [by_id[i] for i in fused]

    def search(
        self, query: str, k: int, retriever: str = "dense", fusion_depth: int | None = None
    ) -> list[Document]:
        if check_retriever(retriever) == "hybrid":
            return self.hybrid(query, k, fusion_depth)
        if fusion_depth is not None:
            raise ConfigError("A fusion depth only applies to the hybrid retriever.")
        return {"dense": self.dense, "bm25": self.bm25}[retriever](query, k)


def load_index(index_dir: Path) -> Index:
    return Index(index_dir)

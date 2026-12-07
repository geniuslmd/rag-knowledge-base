"""End-to-end pipeline test with the stateless hashing embeddings.

Fast and deterministic: no model download, but it exercises the real
ingest -> Chroma -> retrieval path.
"""

import pytest
from langchain_chroma import Chroma

from rag_kb import ingest as ingest_module
from rag_kb.embeddings import HashingEmbeddings


@pytest.fixture()
def tiny_corpus(tmp_path):
    (tmp_path / "cats.md").write_text(
        "# Cats\n\nCats are small domesticated mammals known for sleeping "
        "many hours a day and for their independent temperament.",
        encoding="utf-8",
    )
    (tmp_path / "trains.md").write_text(
        "# Trains\n\nTrains run on rails and are an efficient way to move "
        "many passengers between cities using electric traction.",
        encoding="utf-8",
    )
    return tmp_path


def test_ingest_and_retrieve(tiny_corpus, tmp_path, monkeypatch):
    monkeypatch.setattr(ingest_module, "get_embeddings", lambda: HashingEmbeddings())
    docs = ingest_module.load_documents(tiny_corpus)
    assert {d.metadata["source"] for d in docs} == {"cats.md", "trains.md"}
    chunks = ingest_module.split_documents(docs)
    store = Chroma.from_documents(
        chunks,
        HashingEmbeddings(),
        collection_name="test_pipeline",
        persist_directory=str(tmp_path / "chroma"),
    )
    hits = store.similarity_search("rail passenger transport between cities", k=1)
    assert hits[0].metadata["source"] == "trains.md"

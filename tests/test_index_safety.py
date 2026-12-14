"""build_index must never delete data it does not own, and a failed
rebuild must leave the previous index usable."""

import pytest
from chromadb.api.shared_system_client import SharedSystemClient
from langchain_core.embeddings import Embeddings

from rag_kb import ingest
from rag_kb.store import load_store


class ExplodingEmbeddings(Embeddings):
    def embed_documents(self, texts):
        raise RuntimeError("embedding failed")

    def embed_query(self, text):
        raise RuntimeError("embedding failed")


def _leftovers(parent, name):
    return [p.name for p in parent.iterdir() if p.name.startswith(f".{name}.")]


def test_refuses_to_replace_directory_that_is_not_an_index(
    hashing_backend, tiny_corpus, tmp_path
):
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "notes.txt").write_text("precious", encoding="utf-8")
    with pytest.raises(SystemExit, match="Refusing to replace"):
        ingest.build_index(tiny_corpus, victim)
    assert (victim / "notes.txt").read_text(encoding="utf-8") == "precious"


def test_refuses_to_replace_a_file(hashing_backend, tiny_corpus, tmp_path):
    target = tmp_path / "index"
    target.write_text("not a directory", encoding="utf-8")
    with pytest.raises(SystemExit, match="Refusing to replace"):
        ingest.build_index(tiny_corpus, target)
    assert target.read_text(encoding="utf-8") == "not a directory"


def test_builds_into_an_empty_existing_directory(hashing_backend, tiny_corpus, tmp_path):
    target = tmp_path / "index"
    target.mkdir()
    assert ingest.build_index(tiny_corpus, target) == 2
    assert load_store(target)._collection.count() == 2


def test_failed_rebuild_keeps_the_previous_index(
    hashing_backend, tiny_corpus, tmp_path, monkeypatch
):
    target = tmp_path / "index"
    n = ingest.build_index(tiny_corpus, target)
    monkeypatch.setattr(ingest, "get_embeddings", lambda *a, **k: ExplodingEmbeddings())
    with pytest.raises(RuntimeError, match="embedding failed"):
        ingest.build_index(tiny_corpus, target)
    monkeypatch.undo()
    # Read from disk as a fresh process would, not from Chroma's client cache.
    SharedSystemClient.clear_system_cache()
    assert load_store(target)._collection.count() == n
    assert _leftovers(tmp_path, "index") == []


def test_rebuild_replaces_the_previous_index(hashing_backend, tiny_corpus, tmp_path):
    target = tmp_path / "index"
    ingest.build_index(tiny_corpus, target)
    assert load_store(target)._collection.count() == 2
    (tiny_corpus / "trains.md").unlink()
    assert ingest.build_index(tiny_corpus, target) == 1
    # Same process, same path: must see the new index, not a cached old one.
    assert load_store(target)._collection.count() == 1
    assert _leftovers(tmp_path, "index") == []

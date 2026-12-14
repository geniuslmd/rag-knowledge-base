import pytest

from rag_kb import config


@pytest.fixture()
def hashing_backend(monkeypatch):
    """Use the offline hashing embeddings (no model download)."""
    monkeypatch.setattr(config, "EMBEDDING_BACKEND", "hashing")


@pytest.fixture()
def tiny_corpus(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "cats.md").write_text(
        "# Cats\n\nCats are small domesticated mammals known for sleeping "
        "many hours a day and for their independent temperament.",
        encoding="utf-8",
    )
    (corpus / "trains.md").write_text(
        "# Trains\n\nTrains run on rails and are an efficient way to move "
        "many passengers between cities using electric traction.",
        encoding="utf-8",
    )
    return corpus

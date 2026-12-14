"""Smoke tests with the real multilingual embedding model.

Marked as integration: they download ~470 MB of model weights on first
run. Skipped automatically if the model cannot be loaded (e.g. offline).
"""

import pytest

from rag_kb import config

pytestmark = pytest.mark.integration


def _load_hf():
    pytest.importorskip("sentence_transformers")
    from rag_kb.embeddings import get_embeddings

    try:
        return get_embeddings("hf")
    except OSError as exc:  # model download / load failure -> skip, don't fail
        pytest.skip(f"embedding model unavailable: {exc}")


def test_real_embeddings_load_and_embed():
    vec = _load_hf().embed_query("RAGとは何ですか？")
    # paraphrase-multilingual-MiniLM-L12-v2 produces 384-dim vectors.
    assert len(vec) == 384


def test_chunk_budget_matches_the_model_window():
    # The chunker's budget must equal what the model actually reads.
    assert _load_hf()._client.max_seq_length == config.CHUNK_TOKENS == 128


def test_chunk_budget_larger_than_the_window_is_rejected(monkeypatch):
    monkeypatch.setattr(config, "CHUNK_TOKENS", 512)
    with pytest.raises(ValueError, match="max_seq_length"):
        _load_hf()

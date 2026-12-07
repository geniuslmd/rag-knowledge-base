"""Smoke test with the real multilingual embedding model.

Marked as integration: it downloads ~470 MB of model weights on first
run. Skipped automatically if the model cannot be loaded (e.g. offline).
"""

import pytest

pytestmark = pytest.mark.integration


def test_real_embeddings_load_and_embed():
    pytest.importorskip("sentence_transformers")
    from rag_kb.embeddings import get_embeddings

    try:
        emb = get_embeddings("hf")
        vec = emb.embed_query("RAGとは何ですか？")
    except Exception as exc:  # model download / load failure -> skip, don't fail
        pytest.skip(f"embedding model unavailable: {exc}")
    # paraphrase-multilingual-MiniLM-L12-v2 produces 384-dim vectors.
    assert len(vec) == 384

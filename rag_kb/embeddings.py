"""Embedding backends.

Default: HuggingFaceEmbeddings (langchain-huggingface) wrapping a local
sentence-transformers model — no API key, runs fully offline after the
one-time model download.

Fallback: HashingEmbeddings, a stateless scikit-learn HashingVectorizer
over character n-grams. It needs no model weights and no fitted state, so
ingest and query always agree. Quality is surface-string matching only;
it exists so the pipeline runs end-to-end without the transformer model,
and as a lexical baseline for the evaluation.
"""

from __future__ import annotations

import json

from langchain_core.embeddings import Embeddings

from .config import IndexSettings
from .errors import ConfigError


class HashingEmbeddings(Embeddings):
    """Character n-gram hashing embeddings (stateless, deterministic).

    Character 2-3-grams instead of words: CJK text has no spaces, so a word
    tokenizer sees a whole clause as one token and a Chinese or Japanese
    query collapses to a single non-zero dimension.
    """

    def __init__(self, n_features: int = 2**14):
        from sklearn.feature_extraction.text import HashingVectorizer

        self._vectorizer = HashingVectorizer(
            n_features=n_features,
            alternate_sign=False,
            norm="l2",
            analyzer="char_wb",
            ngram_range=(2, 3),
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        matrix = self._vectorizer.transform(texts)
        return matrix.toarray().tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def model_window(model: str, revision: str) -> int:
    """The max_seq_length sentence-transformers truncates input to."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(model, "sentence_bert_config.json", revision=revision)
    with open(path, encoding="utf-8") as f:
        return int(json.load(f)["max_seq_length"])


def get_embeddings(settings: IndexSettings) -> Embeddings:
    if settings.backend == "hashing":
        return HashingEmbeddings()
    if settings.backend == "hf":
        window = model_window(settings.model, settings.revision)
        if settings.chunk_tokens > window:
            raise ConfigError(
                f"RAG_KB_CHUNK_TOKENS={settings.chunk_tokens} exceeds the model's "
                f"max_seq_length={window}; longer chunks would be truncated."
            )
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(
            model_name=settings.model,
            model_kwargs={"device": "cpu", "revision": settings.revision},
            encode_kwargs={"normalize_embeddings": True},
        )
    raise ConfigError(
        f"Unknown embedding backend: {settings.backend!r} (use 'hf' or 'hashing')"
    )

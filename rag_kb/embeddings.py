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

from langchain_core.embeddings import Embeddings

from . import config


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


def get_embeddings(backend: str | None = None, model: str | None = None) -> Embeddings:
    backend = backend or config.EMBEDDING_BACKEND
    if backend == "hashing":
        return HashingEmbeddings()
    if backend == "hf":
        from langchain_huggingface import HuggingFaceEmbeddings

        embeddings = HuggingFaceEmbeddings(
            model_name=model or config.EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        window = embeddings._client.max_seq_length
        if config.CHUNK_TOKENS > window:
            raise ValueError(
                f"RAG_KB_CHUNK_TOKENS={config.CHUNK_TOKENS} exceeds the model's "
                f"max_seq_length={window}; longer chunks would be truncated."
            )
        return embeddings
    raise ValueError(f"Unknown embedding backend: {backend!r} (use 'hf' or 'hashing')")

"""Configuration via environment variables (see .env.example).

A `.env` file in the working directory (or a parent of it) is loaded on
import. Variables already set in the real environment take precedence.
Settings are read when ``Settings.from_env()`` is called, not at import
time, and are passed explicitly to the functions that need them.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

from .errors import ConfigError

_dotenv_path = find_dotenv(usecwd=True)
if _dotenv_path:
    load_dotenv(_dotenv_path, override=False)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_INDEX_DIR = PROJECT_ROOT / "index" / "chroma"

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
# Hugging Face commit of DEFAULT_MODEL that the numbers in README.md were
# measured with. Weights and tokenizer are both loaded at this revision.
DEFAULT_MODEL_REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"

RETRIEVERS = ("dense", "bm25", "hybrid")


@dataclass(frozen=True)
class IndexSettings:
    """Everything that determines an index's content; recorded in its marker."""

    # "hf" (sentence-transformers) or "hashing" (character n-gram fallback).
    backend: str = "hf"
    model: str = DEFAULT_MODEL
    revision: str = DEFAULT_MODEL_REVISION
    # Chunk budget in tokens of `model`'s tokenizer, special tokens included.
    # Must not exceed the model's max_seq_length (128 for the default model).
    chunk_tokens: int = 128
    # Whole sentences repeated from the end of the previous chunk.
    overlap_sentences: int = 1
    collection: str = "rag_kb"

    @classmethod
    def from_env(cls) -> IndexSettings:
        model = os.environ.get("RAG_KB_MODEL", DEFAULT_MODEL)
        # The pinned revision belongs to the default model only.
        default_revision = DEFAULT_MODEL_REVISION if model == DEFAULT_MODEL else "main"
        return cls(
            backend=os.environ.get("RAG_KB_EMBEDDING", "hf"),
            model=model,
            revision=os.environ.get("RAG_KB_MODEL_REVISION", default_revision),
            chunk_tokens=int(os.environ.get("RAG_KB_CHUNK_TOKENS", "128")),
            overlap_sentences=int(os.environ.get("RAG_KB_CHUNK_OVERLAP_SENTENCES", "1")),
            collection=os.environ.get("RAG_KB_COLLECTION", "rag_kb"),
        )

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Settings:
    index: IndexSettings = field(default_factory=IndexSettings)
    index_dir: Path = DEFAULT_INDEX_DIR
    top_k: int = 4
    retriever: str = "hybrid"
    llm_model: str = "gpt-4o-mini"

    @classmethod
    def from_env(cls) -> Settings:
        settings = cls(
            index=IndexSettings.from_env(),
            index_dir=Path(os.environ.get("RAG_KB_INDEX_DIR", DEFAULT_INDEX_DIR)),
            top_k=int(os.environ.get("RAG_KB_TOP_K", "4")),
            retriever=os.environ.get("RAG_KB_RETRIEVER", "hybrid"),
            llm_model=os.environ.get("RAG_KB_LLM_MODEL", "gpt-4o-mini"),
        )
        check_k(settings.top_k)
        check_retriever(settings.retriever)
        return settings


def check_k(k: int) -> int:
    if not isinstance(k, int) or k < 1:
        raise ConfigError(f"k must be a positive integer, got {k!r}")
    return k


def check_retriever(name: str) -> str:
    if name not in RETRIEVERS:
        raise ConfigError(f"Unknown retriever {name!r} (use one of {', '.join(RETRIEVERS)})")
    return name


def has_openai_key() -> bool:
    return bool(os.environ.get("OPENAI_API_KEY"))

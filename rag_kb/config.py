"""Configuration via environment variables (see .env.example).

A `.env` file in the working directory (or a parent of it) is loaded on
import. Variables already set in the real environment take precedence.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

_dotenv_path = find_dotenv(usecwd=True)
if _dotenv_path:
    load_dotenv(_dotenv_path, override=False)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Embedding backend: "hf" (sentence-transformers, default) or "hashing"
# (stateless scikit-learn HashingVectorizer fallback, no model download).
EMBEDDING_BACKEND = os.environ.get("RAG_KB_EMBEDDING", "hf")
EMBEDDING_MODEL = os.environ.get(
    "RAG_KB_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

INDEX_DIR = Path(
    os.environ.get("RAG_KB_INDEX_DIR", PROJECT_ROOT / "index" / "chroma")
)
COLLECTION_NAME = os.environ.get("RAG_KB_COLLECTION", "rag_kb")
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"

# Chunk budget in tokens of EMBEDDING_MODEL's tokenizer, special tokens
# included. Must not exceed the model's max_seq_length (128 for the default
# model); longer input would be silently truncated by the model.
CHUNK_TOKENS = int(os.environ.get("RAG_KB_CHUNK_TOKENS", "128"))
# Whole sentences repeated from the end of the previous chunk.
CHUNK_OVERLAP_SENTENCES = int(os.environ.get("RAG_KB_CHUNK_OVERLAP_SENTENCES", "1"))
TOP_K = int(os.environ.get("RAG_KB_TOP_K", "4"))

LLM_MODEL = os.environ.get("RAG_KB_LLM_MODEL", "gpt-4o-mini")


def has_openai_key() -> bool:
    return bool(os.environ.get("OPENAI_API_KEY"))

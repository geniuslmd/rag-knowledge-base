"""The hashing backend must give identical rankings on every rebuild, and
must see CJK text as more than one token."""

import os
import subprocess
import sys

import numpy as np

from rag_kb import config, ingest
from rag_kb.embeddings import HashingEmbeddings
from rag_kb.store import load_index

from .conftest import HASHING

QUESTIONS = [
    "日本人冬天为什么喜欢去泡温泉？",
    "LangGraph 中的检查点（checkpointer）有什么作用？",
    "日本で冬に人気のあるスポーツは何ですか？",
    "What is hatsumode?",
]

RANK_SCRIPT = """
import sys
from pathlib import Path
from tests.test_determinism import rankings
print(rankings(Path(sys.argv[1])))
"""


def rankings(index_dir):
    ingest.build_index(config.DEFAULT_DATA_DIR, index_dir, HASHING)
    with load_index(index_dir) as index:
        return [[d.id for d in index.dense(q, 4)] for q in QUESTIONS]


def test_cjk_query_uses_many_features():
    vec = np.array(HashingEmbeddings().embed_query("日本人冬天为什么喜欢去泡温泉？"))
    assert np.count_nonzero(vec) > 10


def test_rankings_are_identical_across_rebuilds(tmp_path):
    first = rankings(tmp_path / "index0")
    assert rankings(tmp_path / "index1") == first
    # A fresh process with a different hash seed must agree too.
    fresh = subprocess.run(
        [sys.executable, "-c", RANK_SCRIPT, str(tmp_path / "index2")],
        capture_output=True,
        text=True,
        check=True,
        cwd=config.PROJECT_ROOT,
        env={**os.environ, "PYTHONHASHSEED": "12345"},
    ).stdout
    assert fresh.strip() == str(first)


def test_ties_are_broken_by_chunk_id(hashing_backend, tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for name in ["c.md", "a.md", "b.md", "d.md"]:
        (corpus / name).write_text("Identical text in every file.", encoding="utf-8")
    ingest.build_index(corpus, tmp_path / "index")
    with load_index(tmp_path / "index") as index:
        ids = [d.id for d in index.dense("identical text", 3)]
    assert ids == ["a.md#1", "b.md#1", "c.md#1"]

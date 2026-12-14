"""The hashing backend must give identical rankings on every rebuild, and
must see CJK text as more than one token."""

import subprocess
import sys

import numpy as np

from rag_kb import config, ingest
from rag_kb.embeddings import HashingEmbeddings
from rag_kb.store import load_store, retrieve

QUESTIONS = [
    "日本人冬天为什么喜欢去泡温泉？",
    "LangGraph 中的检查点（checkpointer）有什么作用？",
    "日本で冬に人気のあるスポーツは何ですか？",
    "What is hatsumode?",
]

RANK_SCRIPT = """
import sys
from pathlib import Path
from rag_kb import config, ingest
from rag_kb.store import load_store, retrieve
index = Path(sys.argv[1])
ingest.build_index(config.DEFAULT_DATA_DIR, index, backend="hashing")
store = load_store(index)
for q in sys.argv[2:]:
    print([d.id for d in retrieve(store, q, 4)])
"""


def test_cjk_query_uses_many_features():
    vec = np.array(HashingEmbeddings().embed_query("日本人冬天为什么喜欢去泡温泉？"))
    assert np.count_nonzero(vec) > 10


def test_rankings_are_identical_across_rebuilds_in_fresh_processes(tmp_path):
    runs = [
        subprocess.run(
            [sys.executable, "-c", RANK_SCRIPT, str(tmp_path / f"index{i}"), *QUESTIONS],
            capture_output=True, text=True, check=True,
        ).stdout
        for i in range(3)
    ]
    assert runs[0].strip() and runs[0] == runs[1] == runs[2]


def test_ties_are_broken_by_chunk_id(hashing_backend, tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for name in ["c.md", "a.md", "b.md", "d.md"]:
        (corpus / name).write_text("Identical text in every file.", encoding="utf-8")
    ingest.build_index(corpus, tmp_path / "index")
    store = load_store(tmp_path / "index")
    ids = [d.id for d in retrieve(store, "identical text", 3)]
    assert ids == ["a.md#1", "b.md#1", "c.md#1"]

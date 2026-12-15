"""query and evaluate must read the index given by --index-dir."""

import json
import sys

from rag_kb import evaluate, ingest, query


def _build(corpus, tmp_path):
    index_dir = tmp_path / "custom-index"
    ingest.build_index(corpus, index_dir)
    return index_dir


def test_query_cli_honors_index_dir(hashing_backend, tiny_corpus, tmp_path, monkeypatch, capsys):
    index_dir = _build(tiny_corpus, tmp_path)
    argv = ["query", "passengers between cities", "-k", "1", "--index-dir", str(index_dir)]
    monkeypatch.setattr(sys, "argv", argv)
    query.main()
    assert "trains.md" in capsys.readouterr().out


def test_evaluate_cli_honors_index_dir(hashing_backend, tiny_corpus, tmp_path, monkeypatch, capsys):
    index_dir = _build(tiny_corpus, tmp_path)
    questions = tmp_path / "questions.json"
    questions.write_text(
        json.dumps(
            [
                {
                    "question": "passengers between cities",
                    "source": "trains.md",
                    "passages": ["passengers between cities"],
                }
            ]
        ),
        encoding="utf-8",
    )
    argv = ["evaluate", "--questions", str(questions), "-k", "1", "--index-dir", str(index_dir)]
    monkeypatch.setattr(sys, "argv", argv)
    evaluate.main()
    assert "1 questions" in capsys.readouterr().out

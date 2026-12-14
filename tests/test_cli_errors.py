"""Library functions raise typed errors; only the CLIs turn them into exits."""

import sys

import pytest

from rag_kb import evaluate, ingest, query


@pytest.mark.parametrize("module", [query, evaluate])
def test_cli_rejects_k_below_one(module, monkeypatch, capsys):
    argv = ["prog", "question", "-k", "0"] if module is query else ["prog", "-k", "0"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code == 2  # argparse usage error
    assert "positive integer" in capsys.readouterr().err


def test_cli_reports_missing_index_as_an_error_message(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["query", "cats", "--index-dir", str(tmp_path / "none")])
    with pytest.raises(SystemExit) as exc:
        query.main()
    assert str(exc.value).startswith("error: No rag_kb index")


def test_ingest_cli_reports_refusal_as_an_error_message(tiny_corpus, tmp_path, monkeypatch):
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "notes.txt").write_text("keep", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["ingest", str(tiny_corpus), "--index-dir", str(victim)])
    with pytest.raises(SystemExit) as exc:
        ingest.main()
    assert str(exc.value).startswith("error: Refusing to replace")

import os
import subprocess
import sys

PRINT_TOP_K = "from rag_kb.config import Settings; print(Settings.from_env().top_k)"


def _run(cwd, extra_env=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("RAG_KB_")}
    env.update(extra_env or {})
    out = subprocess.run(
        [sys.executable, "-c", PRINT_TOP_K],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.strip()


def test_dotenv_in_working_directory_is_loaded(tmp_path):
    (tmp_path / ".env").write_text("RAG_KB_TOP_K=7\n", encoding="utf-8")
    assert _run(tmp_path) == "7"


def test_real_environment_overrides_dotenv(tmp_path):
    (tmp_path / ".env").write_text("RAG_KB_TOP_K=7\n", encoding="utf-8")
    assert _run(tmp_path, {"RAG_KB_TOP_K": "3"}) == "3"

#!/usr/bin/env python3
"""Live-test the LLM answer mode against GitHub Models (free tier).

The project's own LLM mode (`python -m rag_kb.query "..." --mode llm`)
talks to any OpenAI-compatible endpoint through ChatOpenAI. This script
exercises the *same* retrieval pipeline (Chroma store + default
multilingual embeddings) and the same grounded prompt style, but sends
the generation step to GitHub Models (`openai/gpt-4o-mini`) through the
Muse GitHub Models connector helper, so it can be live-tested without
an API key of your own:

    python scripts/test_llm_mode.py

The helper path defaults to the connector location on the author's
machine and can be overridden with RAG_KB_GH_MODELS_CHAT. To run the
built-in LLM mode instead, use your own key — GitHub Models accepts a
GitHub token:

    export OPENAI_API_KEY=<github-token>
    export OPENAI_BASE_URL=https://models.github.ai/inference
    python -m rag_kb.query "What is RAG?" --mode llm

(Plain OpenAI keys work too; just leave OPENAI_BASE_URL unset.)
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from rag_kb import config  # noqa: E402
from rag_kb.query import format_citation  # noqa: E402
from rag_kb.store import load_store  # noqa: E402

DEFAULT_HELPER = (
    Path.home()
    / "workspace/custom-connectors/custom.github-models/bin/chat.py"
)
MODEL = os.environ.get("RAG_KB_GH_MODEL", "openai/gpt-4o-mini")

SYSTEM_PROMPT = (
    "You answer questions using ONLY the passages below. "
    "Cite every claim with its bracket number, e.g. [1]. "
    "If the passages do not contain the answer, say so. "
    "Answer in the same language as the question."
)

QUESTIONS = [
    "What are the three stages of a RAG pipeline?",
    "LangGraph 中的检查点（checkpointer）有什么作用？",
    "日本の秋の行事や食べ物には何がありますか？",
]


def ask_via_github_models(question: str, context: str) -> str:
    helper = Path(os.environ.get("RAG_KB_GH_MODELS_CHAT", DEFAULT_HELPER))
    if not helper.exists():
        raise SystemExit(
            f"GitHub Models helper not found at {helper}. "
            "Set RAG_KB_GH_MODELS_CHAT to its path."
        )
    prompt = f"Passages:\n{context}\n\nQuestion: {question}"
    result = subprocess.run(
        [
            sys.executable,
            str(helper),
            "--model",
            MODEL,
            "--system",
            SYSTEM_PROMPT,
            "--prompt",
            prompt,
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    if result.returncode != 0:
        raise SystemExit(
            f"GitHub Models call failed (exit {result.returncode}):\n"
            f"{result.stderr.strip()}"
        )
    return result.stdout.strip()


def main() -> None:
    store = load_store()
    for question in QUESTIONS:
        docs = store.similarity_search(question, k=config.TOP_K)
        context = "\n\n".join(
            f"{format_citation(doc, i)}\n{doc.page_content.strip()}"
            for i, doc in enumerate(docs, start=1)
        )
        print("=" * 70)
        print(f"Q: {question}")
        print("Retrieved:")
        for i, doc in enumerate(docs, start=1):
            print(f"  {format_citation(doc, i)}")
        print(f"\nModel answer ({MODEL}):")
        print(ask_via_github_models(question, context))
        print()


if __name__ == "__main__":
    main()

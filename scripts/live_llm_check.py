#!/usr/bin/env python3
"""Live-check the LLM answer mode on three questions (EN / ZH / JA).

Runs the project's own `--mode llm` path against whatever OpenAI-compatible
endpoint the environment points at, and prints each answer with its
sources and citation warnings. Nothing here is specific to one machine:

    # OpenAI
    export OPENAI_API_KEY=sk-...
    # or GitHub Models
    export OPENAI_API_KEY=<github-token>
    export OPENAI_BASE_URL=https://models.github.ai/inference
    export RAG_KB_LLM_MODEL=openai/gpt-4o-mini
    # or a local Ollama server (the key is not checked)
    export OPENAI_API_KEY=ollama
    export OPENAI_BASE_URL=http://127.0.0.1:11434/v1
    export RAG_KB_LLM_MODEL=qwen2.5:3b-instruct

    python scripts/live_llm_check.py [--index-dir DIR]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from rag_kb.query import ask

QUESTIONS = [
    "What are the three stages of a RAG pipeline?",
    "LangGraph 中的检查点（checkpointer）有什么作用？",
    "日本の秋の行事や食べ物には何がありますか？",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Live-check the LLM answer mode.")
    parser.add_argument("--index-dir", type=Path, default=None)
    args = parser.parse_args()
    for question in QUESTIONS:
        start = time.perf_counter()
        answer = ask(question, mode="llm", index_dir=args.index_dir)
        print("=" * 70)
        print(f"Q: {question}  ({time.perf_counter() - start:.1f} s)\n")
        print(answer)
        print()


if __name__ == "__main__":
    main()

"""Ask questions against the index.

Two answer modes share the same retrieval pipeline:

- extractive (default, no API key): returns the retrieved passages with
  numbered source citations.
- llm (requires OPENAI_API_KEY): ChatOpenAI synthesizes an answer that
  must cite the retrieved passages.

Usage:
    python -m rag_kb.query "What is RAG?" [--mode extractive|llm] [-k 4] [--index-dir DIR]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from langchain_core.documents import Document

from . import config
from .store import load_store


def format_citation(doc: Document, number: int) -> str:
    """One-line citation label, e.g. ``[2] rag-basics.md (chunk 3)``.

    PDF chunks also show the 1-based page: ``[1] docs/guide.pdf p.4 (chunk 7)``.
    """
    source = doc.metadata.get("source", "unknown")
    chunk = doc.metadata.get("chunk", "?")
    page = doc.metadata.get("page")
    page_label = f" p.{page + 1}" if isinstance(page, int) else ""
    return f"[{number}] {source}{page_label} (chunk {chunk})"


def format_extractive_answer(question: str, docs: list[Document]) -> str:
    lines = [f"Q: {question}", "", "Top matching passages:"]
    for i, doc in enumerate(docs, start=1):
        lines.append("")
        lines.append(format_citation(doc, i))
        lines.append(doc.page_content.strip())
    return "\n".join(lines)


def answer_with_llm(question: str, docs: list[Document]) -> str:
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_openai import ChatOpenAI

    context = "\n\n".join(
        f"{format_citation(doc, i)}\n{doc.page_content.strip()}"
        for i, doc in enumerate(docs, start=1)
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You answer questions using ONLY the passages below. "
                "Cite every claim with its bracket number, e.g. [1]. "
                "If the passages do not contain the answer, say so.",
            ),
            ("human", "Passages:\n{context}\n\nQuestion: {question}"),
        ]
    )
    chain = prompt | ChatOpenAI(model=config.LLM_MODEL, temperature=0) | StrOutputParser()
    return chain.invoke({"context": context, "question": question})


def ask(
    question: str,
    mode: str = "extractive",
    k: int | None = None,
    index_dir: Path | None = None,
) -> str:
    store = load_store(index_dir)
    docs = store.similarity_search(question, k=k or config.TOP_K)
    if not docs:
        return "No passages found. Is the index built and does it cover this topic?"
    if mode == "llm":
        if not config.has_openai_key():
            raise SystemExit("LLM mode needs OPENAI_API_KEY (see .env.example).")
        answer = answer_with_llm(question, docs)
        sources = "\n".join(
            format_citation(doc, i) for i, doc in enumerate(docs, start=1)
        )
        return f"{answer}\n\nSources:\n{sources}"
    return format_extractive_answer(question, docs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the knowledge base.")
    parser.add_argument("question")
    parser.add_argument("--mode", choices=["extractive", "llm"], default="extractive")
    parser.add_argument("-k", type=int, default=None)
    parser.add_argument("--index-dir", type=Path, default=None)
    args = parser.parse_args()
    print(ask(args.question, mode=args.mode, k=args.k, index_dir=args.index_dir))


if __name__ == "__main__":
    main()

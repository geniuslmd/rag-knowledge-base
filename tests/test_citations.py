from langchain_core.documents import Document

from rag_kb.ingest import load_documents, split_documents
from rag_kb.query import format_citation, format_extractive_answer

from .pdf_util import write_text_pdf


def _doc(source="rag-basics.md", chunk=3, text="Passage body."):
    return Document(page_content=text, metadata={"source": source, "chunk": chunk})


def test_format_citation():
    assert format_citation(_doc(), 2) == "[2] rag-basics.md (chunk 3)"


def test_format_citation_missing_metadata():
    doc = Document(page_content="x", metadata={})
    assert format_citation(doc, 1) == "[1] unknown (chunk ?)"


def test_extractive_answer_numbers_passages():
    docs = [_doc(chunk=1, text="First."), _doc(source="other.md", chunk=2, text="Second.")]
    out = format_extractive_answer("What?", docs)
    assert "[1] rag-basics.md (chunk 1)" in out
    assert "[2] other.md (chunk 2)" in out
    assert "First." in out and "Second." in out


def test_format_citation_shows_pdf_page_one_based():
    doc = Document(page_content="x", metadata={"source": "manual.pdf", "page": 2, "chunk": 1})
    assert format_citation(doc, 1) == "[1] manual.pdf p.3 (chunk 1)"


def test_same_file_name_in_different_folders_gets_distinct_sources(tmp_path):
    for folder, text in [("team-a", "Alpha notes."), ("team-b", "Beta notes.")]:
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "notes.md").write_text(text, encoding="utf-8")
    docs = load_documents(tmp_path)
    assert sorted(d.metadata["source"] for d in docs) == ["team-a/notes.md", "team-b/notes.md"]
    chunks = split_documents(docs)
    labels = sorted(format_citation(c, 1) for c in chunks)
    assert labels == ["[1] team-a/notes.md (chunk 1)", "[1] team-b/notes.md (chunk 1)"]


def test_pdf_pages_are_cited_with_relative_path_and_page(tmp_path):
    (tmp_path / "docs").mkdir()
    write_text_pdf(tmp_path / "docs" / "guide.pdf", ["First page text", "Second page text"])
    docs = load_documents(tmp_path)
    assert [(d.metadata["source"], d.metadata["page"]) for d in docs] == [
        ("docs/guide.pdf", 0),
        ("docs/guide.pdf", 1),
    ]
    assert "Second page text" in docs[1].page_content
    chunks = split_documents(docs)
    assert format_citation(chunks[1], 2) == "[2] docs/guide.pdf p.2 (chunk 2)"

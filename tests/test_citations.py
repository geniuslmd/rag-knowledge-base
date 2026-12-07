from langchain_core.documents import Document

from rag_kb.query import format_citation, format_extractive_answer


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

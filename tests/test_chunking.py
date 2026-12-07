from langchain_core.documents import Document

from rag_kb.ingest import split_documents


def test_split_produces_multiple_chunks_with_metadata():
    long_text = ("Retrieval augmented generation grounds answers in sources. " * 60).strip()
    docs = [Document(page_content=long_text, metadata={"source": "sample.md"})]
    chunks = split_documents(docs)
    assert len(chunks) > 1
    assert all(c.metadata["source"] == "sample.md" for c in chunks)
    # Chunk numbers are 1-based and sequential per source.
    numbers = [c.metadata["chunk"] for c in chunks]
    assert numbers == list(range(1, len(chunks) + 1))


def test_split_keeps_short_doc_as_single_chunk():
    docs = [Document(page_content="Short text.", metadata={"source": "a.txt"})]
    chunks = split_documents(docs)
    assert len(chunks) == 1
    assert chunks[0].metadata["chunk"] == 1

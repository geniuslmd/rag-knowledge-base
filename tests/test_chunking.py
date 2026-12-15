import re

import pytest
from langchain_core.documents import Document

from rag_kb import config
from rag_kb.chunking import (
    MIN_CHUNK_TOKENS,
    TokenChunker,
    get_tokenizer,
    split_sections,
    split_sentences,
    unwrap_lines,
)
from rag_kb.config import IndexSettings
from rag_kb.ingest import load_documents, split_documents

SETTINGS = IndexSettings()


def _model_length(text: str) -> int:
    """Tokens the embedding model sees, special tokens included."""
    return len(_tokenizer()(text)["input_ids"])


def _tokenizer():
    return get_tokenizer(SETTINGS.model, SETTINGS.revision)


def _corpus_chunks():
    return split_documents(load_documents(config.DEFAULT_DATA_DIR))


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", text)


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


def test_no_bundled_chunk_exceeds_the_model_window():
    # The default model truncates input beyond 128 tokens; a chunk longer than
    # that would be only partly embedded.
    lengths = {
        (c.metadata["source"], c.metadata["chunk"]): _model_length(c.page_content)
        for c in _corpus_chunks()
    }
    too_long = {key: n for key, n in lengths.items() if n > SETTINGS.chunk_tokens}
    assert not too_long


def test_long_unbroken_cjk_text_fits_and_loses_nothing():
    text = "日本の伝統的な行事は季節ごとに異なり、地域によっても特色があります。" * 40
    text += "句点のない長い文" * 60  # one sentence far longer than the budget
    chunks = split_documents([Document(page_content=text, metadata={"source": "x.md"})])
    assert all(_model_length(c.page_content) <= SETTINGS.chunk_tokens for c in chunks)
    # Every character is in some chunk (overlap may repeat some).
    covered = "".join(c.page_content for c in chunks)
    assert set(_squash(text)) <= set(covered)
    assert all(_squash(c.page_content) in _squash(text) for c in chunks)


def test_unwrap_joins_hard_wrapped_lines():
    text = (
        "# Title\n\nA sentence that was\nwrapped here.\n- item one\n- item two\n\n"
        "春は桜の\n季節です。"
    )
    assert unwrap_lines(text) == (
        "# Title\n\nA sentence that was wrapped here.\n- item one\n- item two\n\n春は桜の季節です。"
    )


def test_unwrap_leaves_code_fences_alone():
    text = "```\nline one\nline two\n```"
    assert unwrap_lines(text) == text


def test_cjk_sentences_split_after_terminators():
    assert split_sentences("春です。暑い！寒い？「はい。」終わり") == [
        "春です。",
        "暑い！",
        "寒い？",
        "「はい。」",
        "終わり",
    ]


def test_heading_only_section_joins_the_next_section():
    sections = split_sections("# Title\n## Part\nBody.\n## Next\nMore.")
    assert sections == ["# Title\n## Part\nBody.\n", "## Next\nMore."]


def test_unbroken_english_is_cut_at_sentence_ends_not_mid_word():
    sentences = [f"Sentence number {i} talks about retrieval quality." for i in range(80)]
    chunks = split_documents([Document(page_content=" ".join(sentences), metadata={"source": "x"})])
    assert len(chunks) > 2
    for chunk in chunks:
        assert chunk.page_content.startswith("Sentence number")
        assert chunk.page_content.endswith("retrieval quality.")


def test_consecutive_chunks_in_a_section_overlap_by_a_sentence():
    sentences = [f"Fact {i} is about embeddings and vector search." for i in range(60)]
    chunks = split_documents([Document(page_content=" ".join(sentences), metadata={"source": "x"})])
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        last_sentence = split_sentences(prev.page_content)[-1].strip()
        assert nxt.page_content.startswith(last_sentence)


def test_bundled_corpus_has_no_fragments_or_dangling_headings():
    for chunk in _corpus_chunks():
        assert _model_length(chunk.page_content) >= MIN_CHUNK_TOKENS, chunk.page_content
        last_line = chunk.page_content.rstrip().splitlines()[-1]
        assert not last_line.startswith("#"), chunk.page_content


def test_tiny_tail_is_merged_into_previous_chunk():
    tokenizer = _tokenizer()
    chunker = TokenChunker(tokenizer, max_tokens=40, overlap_sentences=0)
    text = "Alpha beta gamma delta epsilon zeta eta theta iota kappa. " * 3 + "End."
    chunks = chunker.split_text(text)
    assert not any(c == "End." for c in chunks)
    assert chunks[-1].endswith("End.")


def test_hash_lines_inside_code_fences_are_not_headings():
    text = "# Title\n\nIntro.\n\n```bash\n# install\npip install x\n```\n\n## Next\n\nBody."
    sections = split_sections(unwrap_lines(text))
    assert len(sections) == 2
    assert "```bash\n# install\npip install x\n```" in sections[0]
    assert sections[1].startswith("## Next")


@pytest.mark.parametrize(
    "fenced",
    [
        "```\n~~~\n# not a heading\n~~~\n```",  # ~~~ cannot close a ``` fence
        "````md\n```\n# not a heading\n```\n````",  # ``` cannot close a ```` fence
        "```\n# not a heading\n``` not a closer\n```",  # a closer has nothing after it
    ],
)
def test_a_fence_closes_only_with_its_own_marker(fenced):
    text = f"# Title\n\nIntro.\n\n{fenced}\n\n## Next\n\nBody."
    sections = split_sections(unwrap_lines(text))
    assert [s.split("\n", 1)[0] for s in sections] == ["# Title", "## Next"]
    assert fenced in unwrap_lines(text)


def test_closing_quotes_stay_with_their_sentence():
    assert split_sentences("他说：“今天下雨了。”然后走了。") == [
        "他说：“今天下雨了。”",
        "然后走了。",
    ]
    assert split_sentences("「“はい。”」次へ") == ["「“はい。”」", "次へ"]
    assert split_sentences("【注意！】以上") == ["【注意！】", "以上"]
    assert split_sentences('He said "Stop." Then left.') == ['He said "Stop."', " Then left."]


def test_later_chunks_of_a_section_repeat_the_heading():
    body = " ".join(f"Fact {i} is about embeddings and vector search." for i in range(40))
    chunks = split_documents(
        [Document(page_content=f"## Vector facts\n\n{body}", metadata={"source": "x"})]
    )
    assert len(chunks) > 2
    assert all(c.page_content.startswith("## Vector facts\n") for c in chunks)
    assert all(_model_length(c.page_content) <= SETTINGS.chunk_tokens for c in chunks)

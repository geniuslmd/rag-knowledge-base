"""Seeded fuzz test: the chunker must never fail or exceed the model window.

Token counts of pieces do not add up exactly to the count of their
concatenation, so a packed chunk can come out a few tokens over the limit.
That used to raise and abort the whole ingest (about 1 in 1,500 inputs).
"""

import random
import re

from rag_kb.chunking import TokenChunker, get_tokenizer, unwrap_lines
from rag_kb.config import IndexSettings

PIECES = [
    "日本の",
    "季節",
    "は",
    "。",
    "、",
    "「",
    "」",
    "“",
    "”",
    "！",
    "？",
    "Hello",
    " world",
    ".",
    " ",
    "\n",
    "\n\n",
    "# 見出し\n",
    "## Part\n",
    "```\n# comment\ncode()\n```\n",
    "中文句子",
    "，",
    "；",
    "(",
    ")",
    "e.g.",
    " 123",
    "ｶﾀｶﾅ",
    "😀",
    "\t",
    "abc" * 5,
    "長い" * 30,
    "x" * 50,
    "…",
    "‘",
    "’",
]
# Inputs that made the old chunker raise "chunk exceeds 128 tokens".
KNOWN_BAD = [
    "```\n# comment\ncode()\n```\nは。## Part\n中文句子“”ｶﾀｶﾅ。"
    "“日本のは…‘e.g.；」日本の…”、.季節)；"
    "\t季節Hello日本の 「\n\n？\n\tｶﾀｶﾅ"
    + "x"
    * 50
    + "，季節😀は 😀中文句子abcabcabcabcabc“😀ｶﾀｶﾅ。"
    "## Part\n“\t”.中文句子季節(’"
    + "長い" * 30
    + " 123Hello\n\n」\t\n\n"
    + "長い" * 30
    + "”😀は。季節ｶﾀｶﾅ季節，…(」 123",
]


def _squash(text):
    return re.sub(r"\s+", "", text)


def test_chunker_never_fails_or_overflows_on_random_input():
    settings = IndexSettings()
    tokenizer = get_tokenizer(settings.model, settings.revision)
    chunker = TokenChunker(tokenizer, settings.chunk_tokens, settings.overlap_sentences)
    rng = random.Random(20261214)
    inputs = KNOWN_BAD + [
        "".join(rng.choice(PIECES) for _ in range(rng.randint(5, 200))) for _ in range(1500)
    ]
    for text in inputs:
        source = _squash(unwrap_lines(text))
        for chunk in chunker.split_text(text):
            assert chunker.model_length(chunk) <= settings.chunk_tokens, chunk
            # Every chunk is source text, apart from a repeated heading line.
            body = chunk.split("\n", 1)[1] if chunk.startswith("#") and "\n" in chunk else chunk
            assert _squash(body) in source or _squash(chunk) in source, chunk

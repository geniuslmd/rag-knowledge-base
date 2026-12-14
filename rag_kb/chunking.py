"""Sentence-aware chunking measured in the embedding model's own tokens.

Why tokens: the default embedding model reads at most 128 tokens
(``max_seq_length``) and silently drops the rest. A 500-character chunk is
roughly 120 tokens of English but well over 300 tokens of Japanese, so a
character budget would leave most of every CJK chunk unembedded. Chunks
are therefore sized with the embedding model's tokenizer, special tokens
included, so every chunk fits the model's window.

Steps, per document:

1. Join hard-wrapped lines inside paragraphs (no space between two CJK
   characters), so a sentence is not cut where the file happened to wrap.
2. Split into Markdown sections at headings; a chunk never spans two
   sections, so a heading always starts the chunk it belongs to.
3. Split sections into sentences (after 。！？, after .!? + whitespace, and
   at line breaks). A sentence longer than the budget is split further at
   commas and spaces.
4. Pack whole sentences greedily up to the budget. Each chunk repeats the
   last sentence(s) of the previous one (overlap), whenever it fits.
5. A tiny trailing chunk is merged into its predecessor when that fits.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from functools import lru_cache

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import IndexSettings

_CJK = "぀-ヿ㐀-䶿一-鿿豈-﫿＀-￯　-〿"
_CJK_CHAR = re.compile(f"[{_CJK}]")
_HEADING = re.compile(r"^#{1,6}\s", re.MULTILINE)
# Lines that start their own block and must not be joined to the line above.
_BLOCK_START = re.compile(r"(#{1,6}\s|[-*+]\s|>|\d+[.)]\s|\||```)")
# Zero-width split points: after CJK sentence enders (or after the closing
# bracket that follows one), after ASCII .!? followed by whitespace, and
# after a newline.
_SENTENCE_BREAK = re.compile(
    r"(?<=[。！？])(?![」』）)])|(?<=[。！？][」』）)])|(?<=[.!?])(?=\s)|(?<=\n)"
)
# Fallback separators for a single sentence that exceeds the budget.
_CLAUSE_SEPARATORS = ["、", "，", "；", ";", ", ", " ", ""]

MIN_CHUNK_TOKENS = 16


@lru_cache(maxsize=4)
def get_tokenizer(model_name: str, revision: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_name, revision=revision)


def unwrap_lines(text: str) -> str:
    """Join hard-wrapped lines within paragraphs; keep Markdown block lines."""
    lines: list[str] = []
    in_code = False
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("```"):
            in_code = not in_code
            lines.append(raw)
            continue
        if in_code:
            lines.append(raw)
            continue
        prev = lines[-1] if lines else ""
        if (
            line
            and prev
            and not _BLOCK_START.match(line)
            and not _HEADING.match(prev)
            and not prev.lstrip().startswith("```")
        ):
            joiner = "" if _CJK_CHAR.match(prev[-1]) and _CJK_CHAR.match(line[0]) else " "
            lines[-1] = prev + joiner + line
        else:
            lines.append(line)
    return "\n".join(lines)


def split_sections(text: str) -> list[str]:
    """Split at Markdown headings; a heading with no body joins the next section."""
    starts = sorted({0, *(m.start() for m in _HEADING.finditer(text)), len(text)})
    sections: list[str] = []
    pending = ""
    for start, end in zip(starts, starts[1:]):
        section = pending + text[start:end]
        body = _HEADING.sub("", section, count=1).split("\n", 1)
        if _HEADING.match(section) and (len(body) == 1 or not body[1].strip()):
            pending = section  # heading only: attach to the following section
            continue
        pending = ""
        if section.strip():
            sections.append(section)
    if pending.strip():
        sections.append(pending)
    return sections


def split_sentences(text: str) -> list[str]:
    """Sentence-ish units whose concatenation reproduces ``text`` exactly."""
    units: list[str] = []
    for piece in _SENTENCE_BREAK.split(text):
        if not piece:
            continue
        if units and not piece.strip():
            units[-1] += piece  # keep whitespace with the preceding unit
        else:
            units.append(piece)
    return units


class TokenChunker:
    """Pack sentences into chunks of at most ``max_tokens`` model tokens."""

    def __init__(self, tokenizer, max_tokens: int, overlap_sentences: int = 1):
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.overlap_sentences = overlap_sentences
        # Budget for the text itself; the model adds e.g. <s> and </s>.
        self.budget = max_tokens - tokenizer.num_special_tokens_to_add()
        self._fallback = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
            tokenizer,
            chunk_size=self.budget,
            chunk_overlap=0,
            separators=_CLAUSE_SEPARATORS,
            keep_separator="end",
            strip_whitespace=False,
        )

    def count(self, text: str) -> int:
        return len(self.tokenizer.tokenize(text))

    def model_length(self, text: str) -> int:
        """Tokens the embedding model sees, special tokens included."""
        return len(self.tokenizer(text)["input_ids"])

    def split_text(self, text: str) -> list[str]:
        chunks: list[str] = []
        for section in split_sections(unwrap_lines(text)):
            chunks.extend(self._pack(self._units(section)))
        for chunk in chunks:
            if self.model_length(chunk) > self.max_tokens:  # guard, not expected
                raise ValueError(f"chunk exceeds {self.max_tokens} tokens: {chunk[:80]!r}")
        return chunks

    def _units(self, section: str) -> list[tuple[str, int]]:
        units = []
        for sentence in split_sentences(section):
            n = self.count(sentence)
            if n <= self.budget:
                units.append((sentence, n))
            else:
                units.extend((p, self.count(p)) for p in self._fallback.split_text(sentence))
        return units

    def _pack(self, units: list[tuple[str, int]]) -> list[str]:
        chunks: list[list[tuple[str, int]]] = []
        current: list[tuple[str, int]] = []
        carried = 0  # how many leading units of `current` repeat the previous chunk
        for unit in units:
            size = sum(n for _, n in current)
            if current and size + unit[1] > self.budget:
                chunks.append(current)
                current = self._overlap(current, unit[1])
                carried = len(current)
            current.append(unit)
        if current:
            new = current[carried:]
            prev_size = sum(n for _, n in chunks[-1]) if chunks else 0
            new_size = sum(n for _, n in new)
            if chunks and new_size < MIN_CHUNK_TOKENS and prev_size + new_size <= self.budget:
                chunks[-1].extend(new)  # tiny tail: merge instead of a fragment
            else:
                chunks.append(current)
        return [text for text in ("".join(u for u, _ in c).strip() for c in chunks) if text]

    def _overlap(self, previous: list[tuple[str, int]], next_size: int):
        """Trailing sentences of the previous chunk that still fit before the next."""
        tail: list[tuple[str, int]] = []
        for unit in reversed(previous[-self.overlap_sentences :] if self.overlap_sentences else []):
            if sum(n for _, n in tail) + unit[1] + next_size > self.budget:
                break
            tail.insert(0, unit)
        return tail


def make_chunker(settings: IndexSettings) -> Callable[[str], list[str]]:
    tokenizer = get_tokenizer(settings.model, settings.revision)
    return TokenChunker(tokenizer, settings.chunk_tokens, settings.overlap_sentences).split_text

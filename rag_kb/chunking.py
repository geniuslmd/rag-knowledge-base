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
2. Split into Markdown sections at headings (ignoring ``#`` lines inside
   code fences); a chunk never spans two sections. Later chunks of a long
   section start with a copy of the section heading, for context.
3. Split sections into sentences (after 。！？ or .!? plus any closing
   quotes or brackets, and at line breaks). A sentence longer than the
   budget is split further at commas and spaces.
4. Pack whole sentences greedily up to the budget. Each chunk repeats the
   last sentence(s) of the previous one (overlap), whenever it fits.
5. A tiny trailing chunk is merged into its predecessor when that fits.
6. Token counts of pieces do not add up exactly (a tokenizer may merge
   characters across a boundary), so every chunk is re-measured and any
   chunk over the limit is split again rather than truncated.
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
_FENCE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
# Lines that start their own block and must not be joined to the line above.
_BLOCK_START = re.compile(r"(#{1,6}\s|[-*+]\s|>|\d+[.)]\s|\||```|~~~)")
# Closing quotes and brackets that belong to the sentence they follow.
_CLOSERS = "」』）)】〕〉》〗〙〛”’\"'"
# A sentence ends after 。！？ (plus closers), after .!? plus closers when
# whitespace follows, or at a newline.
_SENTENCE_END = re.compile(rf"[。！？]+[{_CLOSERS}]*|[.!?]+[{_CLOSERS}]*(?=\s)|\n")
# Fallback separators for a single sentence that exceeds the budget.
_CLAUSE_SEPARATORS = ["、", "，", "；", ";", ", ", " ", ""]

MIN_CHUNK_TOKENS = 16


@lru_cache(maxsize=4)
def get_tokenizer(model_name: str, revision: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_name, revision=revision)


class _CodeFences:
    """Tracks whether a line is inside a fenced code block (CommonMark rules).

    A fence opens with three or more backticks or tildes and closes only
    with the same character, at least as many of them, and nothing else on
    the line, so ~~~ inside a ``` block, or ``` inside a ```` block, is code.
    """

    def __init__(self) -> None:
        self.opener: str | None = None

    def is_fence(self, line: str) -> bool:
        """Is ``line`` a fence that opens or closes a block? Updates the state."""
        match = _FENCE.match(line.rstrip("\r\n"))
        if not match:
            return False
        marker, rest = match.groups()
        if self.opener is None:
            if marker[0] == "`" and "`" in rest:  # not a fence: inline code
                return False
            self.opener = marker
            return True
        if marker[0] == self.opener[0] and len(marker) >= len(self.opener) and not rest.strip():
            self.opener = None
            return True
        return False

    @property
    def in_code(self) -> bool:
        return self.opener is not None


def unwrap_lines(text: str) -> str:
    """Join hard-wrapped lines within paragraphs; keep Markdown block lines."""
    lines: list[str] = []
    fences = _CodeFences()
    for raw in text.splitlines():
        line = raw.strip()
        if fences.is_fence(line):
            lines.append(raw)
            continue
        if fences.in_code:
            lines.append(raw)
            continue
        prev = lines[-1] if lines else ""
        if (
            line
            and prev
            and not _BLOCK_START.match(line)
            and not _HEADING.match(prev)
            and not _FENCE.match(prev)
        ):
            joiner = "" if _CJK_CHAR.match(prev[-1]) and _CJK_CHAR.match(line[0]) else " "
            lines[-1] = prev + joiner + line
        else:
            lines.append(line)
    return "\n".join(lines)


def _heading_offsets(text: str) -> list[int]:
    """Offsets of Markdown heading lines, skipping ``#`` lines in code fences."""
    offsets, fences, pos = [], _CodeFences(), 0
    for line in text.splitlines(keepends=True):
        if fences.is_fence(line):
            pass
        elif not fences.in_code and _HEADING.match(line):
            offsets.append(pos)
        pos += len(line)
    return offsets


def split_sections(text: str) -> list[str]:
    """Split at Markdown headings; a heading with no body joins the next section."""
    starts = sorted({0, *_heading_offsets(text), len(text)})
    sections: list[str] = []
    pending = ""
    for start, end in zip(starts, starts[1:], strict=False):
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
    pieces, start = [], 0
    for match in _SENTENCE_END.finditer(text):
        pieces.append(text[start : match.end()])
        start = match.end()
    pieces.append(text[start:])
    units: list[str] = []
    for piece in pieces:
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

    def _split_long(self, text: str, limit: int) -> list[str]:
        """Split text that exceeds ``limit`` tokens at clause separators."""
        splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
            self.tokenizer,
            chunk_size=limit,
            chunk_overlap=0,
            separators=_CLAUSE_SEPARATORS,
            keep_separator="end",
            strip_whitespace=False,
        )
        return splitter.split_text(text)

    def count(self, text: str) -> int:
        return len(self.tokenizer.tokenize(text))

    def model_length(self, text: str) -> int:
        """Tokens the embedding model sees, special tokens included."""
        return len(self.tokenizer(text)["input_ids"])

    def split_text(self, text: str) -> list[str]:
        chunks: list[str] = []
        for section in split_sections(unwrap_lines(text)):
            first_line = section.split("\n", 1)[0].strip()
            heading = first_line if _HEADING.match(first_line) else ""
            for chunk in self._pack(section, heading):
                chunks.extend(self._fit(chunk))
        return chunks

    def _fit(self, chunk: str) -> list[str]:
        """Re-split a chunk whose real token count exceeds the limit."""
        limit = self.budget
        pieces = [chunk]
        while any(self.model_length(p) > self.max_tokens for p in pieces) and limit > 8:
            limit -= 8
            pieces = [p.strip() for p in self._split_long(chunk, limit) if p.strip()]
        return pieces

    def _pack(self, section: str, heading: str) -> list[str]:
        prefix = f"{heading}\n" if heading else ""
        reserve = self.count(prefix) if prefix else 0
        if reserve > self.budget // 4:  # an unusually long heading: no prefix
            prefix, reserve = "", 0
        limit = self.budget - reserve  # what a chunk after the first may hold
        units = []
        for sentence in split_sentences(section):
            n = self.count(sentence)
            if n <= limit:
                units.append((sentence, n))
            else:
                units.extend((p, self.count(p)) for p in self._split_long(sentence, limit))

        chunks: list[list[tuple[str, int]]] = []
        current: list[tuple[str, int]] = []
        carried = 0  # how many leading units of `current` repeat the previous chunk
        for unit in units:
            capacity = self.budget if not chunks else limit
            if current and sum(n for _, n in current) + unit[1] > capacity:
                chunks.append(current)
                current = self._overlap(current, unit[1], limit)
                carried = len(current)
            current.append(unit)
        if current:
            new = current[carried:]
            prev_capacity = self.budget if len(chunks) == 1 else limit
            prev_size = sum(n for _, n in chunks[-1]) if chunks else 0
            new_size = sum(n for _, n in new)
            if chunks and new_size < MIN_CHUNK_TOKENS and prev_size + new_size <= prev_capacity:
                chunks[-1].extend(new)  # tiny tail: merge instead of a fragment
            else:
                chunks.append(current)
        texts = ["".join(u for u, _ in c).strip() for c in chunks]
        return [
            text if i == 0 or not prefix else prefix + text for i, text in enumerate(texts) if text
        ]

    def _overlap(self, previous: list[tuple[str, int]], next_size: int, capacity: int):
        """Trailing sentences of the previous chunk that still fit before the next."""
        tail: list[tuple[str, int]] = []
        for unit in reversed(previous[-self.overlap_sentences :] if self.overlap_sentences else []):
            if sum(n for _, n in tail) + unit[1] + next_size > capacity:
                break
            tail.insert(0, unit)
        return tail


def make_chunker(settings: IndexSettings) -> Callable[[str], list[str]]:
    tokenizer = get_tokenizer(settings.model, settings.revision)
    return TokenChunker(tokenizer, settings.chunk_tokens, settings.overlap_sentences).split_text

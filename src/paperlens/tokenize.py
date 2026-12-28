"""Tokenization shared by retrieval, verification, and evaluation.

English text is split into lowercase alphanumeric tokens. CJK text has no
whitespace, so each CJK character plus adjacent character bigrams are
emitted; that gives BM25/TF-IDF usable signals for Chinese queries without
a segmenter dependency.
"""

from __future__ import annotations

import re

_WORD_RE = re.compile(r"[a-z0-9][a-z0-9\-]*")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

STOPWORDS = frozenset(
    """
    the a an and or of to in on for with is are was were be been being
    this that these those it its as at by from we our they their you your
    what which who whom how why when where does do did can could should
    paper papers study method methods approach using used use based
    """.split()
)


def tokenize(text: str, *, drop_stopwords: bool = False) -> list[str]:
    lowered = text.lower()
    tokens = _WORD_RE.findall(lowered)
    cjk = _CJK_RE.findall(lowered)
    tokens.extend(cjk)
    tokens.extend(a + b for a, b in zip(cjk, cjk[1:], strict=False))
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


def content_tokens(text: str) -> set[str]:
    """Distinctive tokens used for overlap checks (stopwords removed)."""
    return set(tokenize(text, drop_stopwords=True))


def split_sentences(text: str) -> list[str]:
    """Lightweight sentence splitter that also handles CJK punctuation."""
    parts = re.split(r"(?<=[.!?。！？])\s+", text.strip())
    return [p.strip() for p in parts if len(p.strip()) >= 12]

# iggen/agents/segment.py — Agent 2: clean text -> provisions.
#
# Domain-general segmentation of regulatory text into provision-sized units
# for IG coding. Legal drafting across jurisdictions and languages converges
# on a small set of enumeration conventions -- decimal ("4.", "3.1.2"),
# parenthesised ("(a)", "(iii)", "(1)"), and keyword-led ("Article 5",
# "Section 3", "Rule 12", "§ 4") -- so marker detection generalizes far
# better than any topic- or layout-based rule.
#
# The unit targeted is the PROVISION, not the sentence: an institutional
# statement's activation condition frequently sits in a neighbouring clause
# of the same provision, and splitting finer would strand it.

from __future__ import annotations

import logging
import re
from typing import Optional

from iggen.config import PROVISION_MAX_CHARS, PROVISION_MIN_CHARS
from iggen.core.schema import Provision

logger = logging.getLogger(__name__)

# Enumeration markers, anchored at the start of a line.
_MARKER_PATTERNS = [
    # "Article 5", "Section 3A", "Rule 12", "Clause 4", "Paragraph 2", "Part II"
    r"(?:Article|Section|Clause|Paragraph|Rule|Regulation|Part|Chapter)\s+"
    r"(?:\d+[A-Za-z]?|[IVXLC]+)\b\.?",
    r"§+\s*\d+[A-Za-z]?\b\.?",              # "§ 4", "§§ 4"
    r"\d+(?:\.\d+)+\.?",                    # "3.1", "4.1.2"
    r"\d{1,3}\.",                           # "4."
    r"\(\s*[ivxlc]{1,5}\s*\)",              # "(iii)"  — before (a) so roman wins
    r"\(\s*[A-Za-z]\s*\)",                  # "(a)", "(A)"
    r"\(\s*\d{1,3}\s*\)",                   # "(1)"
    r"[a-z]\)",                             # "a)"
    r"\d{1,3}\)",                           # "1)"
]
_LINE_MARKER_RE = re.compile(
    r"^\s*(?P<marker>(?:" + "|".join(_MARKER_PATTERNS) + r"))\s+(?=\S)"
)

# In-line markers for documents that arrive as one unbroken blob (common
# after PDF extraction). Only parenthesised forms are used here: a bare
# "4." mid-paragraph is far more often an abbreviation or a cross-reference
# than a new provision.
_INLINE_MARKER_RE = re.compile(
    r"(?:(?<=\.\s)|(?<=;\s)|(?<=:\s))"
    r"(?P<marker>\(\s*(?:[ivxlc]{1,5}|[A-Za-z]|\d{1,3})\s*\))\s+(?=[A-Z\"'])"
)

# Sentence boundary that avoids the common legal abbreviations and the
# "No. 4" / "para. 2" patterns that would otherwise split a provision.
_ABBREV = r"(?<!\bNo)(?<!\bno)(?<!\bArt)(?<!\bSec)(?<!\bpara)(?<!\bcf)(?<!\beg)(?<!\bie)(?<!\bvs)(?<!\bMr)(?<!\bMs)(?<!\bDr)"
_SENTENCE_RE = re.compile(_ABBREV + r"(?<=[.;!?])\s+(?=[A-Z\"'(])")

# A heading: short, no terminal punctuation, often title-case or upper-case.
_HEADING_MAX_CHARS = 90


def _is_heading(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > _HEADING_MAX_CHARS:
        return False
    if s.endswith((".", ";", ":", ",")):
        return False
    words = s.split()
    if len(words) > 12:
        return False
    alpha = [c for c in s if c.isalpha()]
    if not alpha:
        return False
    upper_frac = sum(c.isupper() for c in alpha) / len(alpha)
    return upper_frac > 0.6 or s.istitle()


def _split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENTENCE_RE.split(text) if p.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def _pack(units: list[str], max_chars: int) -> list[str]:
    """Greedily pack units into blocks of at most max_chars."""
    blocks: list[str] = []
    current = ""
    for unit in units:
        if current and len(current) + len(unit) + 1 > max_chars:
            blocks.append(current.strip())
            current = unit
        else:
            current = f"{current} {unit}".strip() if current else unit
    if current.strip():
        blocks.append(current.strip())
    return blocks


def _raw_blocks(text: str) -> list[tuple[Optional[str], str, int]]:
    """
    First pass: cut the document at enumeration markers.
    Returns (marker, block_text, char_offset) triples.
    """
    blocks: list[tuple[Optional[str], str, int]] = []
    cur_marker: Optional[str] = None
    cur_lines: list[str] = []
    cur_offset = 0
    offset = 0
    saw_marker = False

    for line in text.split("\n"):
        line_len = len(line) + 1
        m = _LINE_MARKER_RE.match(line)
        if m:
            saw_marker = True
            if cur_lines:
                blocks.append((cur_marker, "\n".join(cur_lines).strip(), cur_offset))
            cur_marker = m.group("marker").strip()
            cur_lines = [line.strip()]
            cur_offset = offset
        elif _is_heading(line) and cur_lines:
            # A heading closes the previous provision and prefixes the next --
            # keeping it attached gives the coder the provision's own topic
            # ("Remedies", "Notification") as context for free.
            blocks.append((cur_marker, "\n".join(cur_lines).strip(), cur_offset))
            cur_marker = None
            cur_lines = [line.strip()]
            cur_offset = offset
        else:
            if line.strip():
                cur_lines.append(line.strip())
        offset += line_len

    if cur_lines:
        blocks.append((cur_marker, "\n".join(cur_lines).strip(), cur_offset))

    # No line-anchored markers at all: the document is one blob (typical of
    # PDF extraction). Retry with in-line parenthesised markers.
    if not saw_marker and len(text) > PROVISION_MAX_CHARS:
        blocks = _blocks_from_inline(text)

    return [(m, b, o) for m, b, o in blocks if b.strip()]


def _blocks_from_inline(text: str) -> list[tuple[Optional[str], str, int]]:
    blocks: list[tuple[Optional[str], str, int]] = []
    last = 0
    last_marker: Optional[str] = None
    for m in _INLINE_MARKER_RE.finditer(text):
        chunk = text[last:m.start()].strip()
        if chunk:
            blocks.append((last_marker, chunk, last))
        last_marker = m.group("marker").strip()
        last = m.start()
    tail = text[last:].strip()
    if tail:
        blocks.append((last_marker, tail, last))
    return blocks


def segment(text: str, doc_id: str) -> list[Provision]:
    """
    Split a document into provisions.

    Blocks shorter than PROVISION_MIN_CHARS are merged forward (a bare
    heading or a stub cross-reference is not a provision on its own); blocks
    longer than PROVISION_MAX_CHARS are split on sentence boundaries.
    """
    blocks = _raw_blocks(text)

    # Merge undersized blocks forward into the next one.
    merged: list[tuple[Optional[str], str, int]] = []
    carry_marker: Optional[str] = None
    carry_text = ""
    carry_offset = 0
    for marker, block, offset in blocks:
        if carry_text:
            block = f"{carry_text}\n{block}"
            marker = carry_marker or marker
            offset = carry_offset
            carry_marker, carry_text = None, ""
        if len(block) < PROVISION_MIN_CHARS:
            carry_marker, carry_text, carry_offset = marker, block, offset
            continue
        merged.append((marker, block, offset))
    if carry_text:
        if merged:
            m, b, o = merged[-1]
            merged[-1] = (m, f"{b}\n{carry_text}", o)
        else:
            merged.append((carry_marker, carry_text, carry_offset))

    provisions: list[Provision] = []
    for marker, block, offset in merged:
        pieces = (
            _pack(_split_sentences(block), PROVISION_MAX_CHARS)
            if len(block) > PROVISION_MAX_CHARS
            else [block]
        )
        for j, piece in enumerate(pieces):
            ordinal = len(provisions) + 1
            suffix = f".{j + 1}" if len(pieces) > 1 else ""
            label = f"{marker}{suffix}" if marker else f"p{ordinal}{suffix}"
            provisions.append(
                Provision(
                    provision_id=f"{doc_id}::{ordinal}",
                    doc_id=doc_id,
                    text=piece,
                    marker=label,
                    char_start=offset,
                )
            )

    logger.info(
        "Segment: %s — %d chars -> %d provisions (mean %d chars)",
        doc_id, len(text), len(provisions),
        int(sum(len(p.text) for p in provisions) / max(len(provisions), 1)),
    )
    return provisions

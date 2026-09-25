# iggen/agents/ingest.py — Agent 1: source file -> clean text.
#
# Domain-general: handles .txt and .pdf, normalizes whitespace, strips the
# page furniture (page numbers, repeated headers/footers) that OCR'd policy
# PDFs carry. Knows nothing about what the documents are about.

from __future__ import annotations

import logging
import re
from collections import Counter
from pathlib import Path
from typing import Optional

from iggen.core.cache import Cache

logger = logging.getLogger(__name__)

# A line that is only a page number, or "Page 3", "3 of 12", "- 4 -".
_PAGE_NUM_RE = re.compile(
    r"^\s*(?:-\s*)?(?:page\s+)?\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?\s*(?:-\s*)?$",
    re.IGNORECASE,
)
# Hyphenation across a line break: "adminis-\ntrative" -> "administrative".
_DEHYPHEN_RE = re.compile(r"(\w)-\s*\n\s*(\w)")
# Runs of 3+ dots/underscores (tables of contents, form fields).
_LEADER_RE = re.compile(r"[.…_]{4,}")


def read_text(path: Path) -> str:
    """Extract raw text from .txt or .pdf."""
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        return _read_pdf(path)
    return path.read_text(encoding="utf-8", errors="replace")


def _read_pdf(path: Path) -> str:
    """
    PDF text extraction, pdfplumber first (better layout fidelity on the
    two-column and tabular policy PDFs in this corpus), PyMuPDF as fallback.
    """
    try:
        import pdfplumber

        pages = []
        with pdfplumber.open(str(path)) as pdf:
            for page in pdf.pages:
                pages.append(page.extract_text() or "")
        text = "\n\n".join(pages)
        if text.strip():
            return text
        logger.warning("pdfplumber extracted nothing from %s — trying PyMuPDF", path.name)
    except Exception as e:  # noqa: BLE001 — fall through to the other backend
        logger.warning("pdfplumber failed on %s (%s) — trying PyMuPDF", path.name, e)

    try:
        import fitz

        with fitz.open(str(path)) as doc:
            return "\n\n".join(page.get_text() for page in doc)
    except Exception as e:  # noqa: BLE001
        logger.error("PDF extraction failed for %s: %s", path.name, e)
        return ""


def _strip_repeated_lines(text: str, min_repeats: int = 3) -> str:
    """
    Drop running headers/footers: short lines that recur on many pages.
    Only lines under 80 chars are eligible, so a genuinely repeated
    substantive provision is never removed.
    """
    lines = text.split("\n")
    counts = Counter(ln.strip() for ln in lines if 0 < len(ln.strip()) <= 80)
    repeated = {
        ln for ln, n in counts.items()
        if n >= min_repeats and not re.search(r"[.;:]$", ln)
    }
    if not repeated:
        return text
    return "\n".join(ln for ln in lines if ln.strip() not in repeated)


def clean_text(raw: str) -> str:
    """Normalize extracted text into a stable form for segmentation."""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace(" ", " ").replace("﻿", "")
    # Normalize the quote/dash characters that vary across PDF producers, so
    # deontic and marker matching downstream sees one canonical form.
    for src, dst in (("’", "'"), ("‘", "'"), ("“", '"'),
                     ("”", '"'), ("–", "-"), ("—", "-")):
        text = text.replace(src, dst)

    text = _DEHYPHEN_RE.sub(r"\1\2", text)
    text = _LEADER_RE.sub(" ", text)

    lines = [ln for ln in text.split("\n") if not _PAGE_NUM_RE.match(ln)]
    text = "\n".join(lines)
    text = _strip_repeated_lines(text)

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def doc_id_from_path(path: Path) -> str:
    """Stable, readable document id from a filename."""
    stem = Path(path).stem
    stem = re.sub(r"[^A-Za-z0-9]+", "_", stem).strip("_")
    return stem or "doc"


def ingest(path: Path, doc_id: Optional[str] = None, cache: Optional[Cache] = None) -> tuple[str, str]:
    """
    Read and clean one document.
    Returns (doc_id, clean_text).
    """
    path = Path(path)
    did = doc_id or doc_id_from_path(path)

    if cache is not None:
        hit = cache.get_document(did)
        if hit:
            logger.info("Ingest: %s from cache (%d chars)", did, len(hit))
            return did, hit

    raw = read_text(path)
    text = clean_text(raw)
    logger.info("Ingest: %s — %d raw chars -> %d clean chars", did, len(raw), len(text))

    if cache is not None and text:
        cache.put_document(did, str(path), text)
    return did, text

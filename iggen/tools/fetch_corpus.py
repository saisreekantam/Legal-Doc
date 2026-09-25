#!/usr/bin/env python3
# iggen/tools/fetch_corpus.py — acquire a statutory corpus, verbatim.
#
# VERBATIM IS THE WHOLE POINT. IG coding extracts exact spans from the source,
# so a paraphrase, summary or machine-rewritten text poisons every stage
# downstream. This tool therefore does raw HTTP + structural extraction only.
# It never sends text through a language model, and it refuses anything that
# fails the statute checks below rather than saving a plausible-looking page.
#
# Many official portals (EUR-Lex, legislation.gov.uk, some government sites)
# sit behind bot protection and return 202 with an empty body. Those are
# reported as gaps for manual supply rather than worked around: circumventing
# access controls is not something this tool does.
#
#   python -m iggen.tools.fetch_corpus --registry iggen/data/dp_registry.json \
#          --out /var/tmp/maldca/dp_corpus

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import requests

logger = logging.getLogger(__name__)

UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/120.0 Safari/537.36")

# A page must look like a statute, not a landing page or a consent wall.
MIN_CHARS = 4000
# Structural markers of legislative drafting, in the languages in the registry.
STATUTE_MARKERS = [
    # English
    r"\bArticle\s+\d", r"\bArt\.\s*\d", r"\bSection\s+\d", r"\bSec\.\s*\d",
    r"\bChapter\s+[IVXLC\d]", r"\bPart\s+[IVXLC\d]", r"\bClause\s+\d",
    r"\bAnnex\b", r"\bSchedule\s+\d", r"\bshall\b", r"\bsubsection\b",
    # Romance — "Art. 1º", "Artigo 5", "CAPÍTULO II", "Seção I", "Parágrafo único"
    r"\bArt(?:igo|ículo)?\.?\s*\d", r"\bCAP[IÍ]TULO\b", r"\bSe[çc][ãa]o\b",
    r"\bPar[áa]grafo\b", r"\bIncisos?\b", r"\bdeber[áa]\b", r"\bdever[ãa]o?\b",
    r"\bdeve\b", r"\bqueda\s+prohibid", r"\bfica\s+vedad",
    # German / Dutch / Turkish / Indonesian
    r"\bArtikel\s+\d", r"\bAbschnitt\b", r"\bMadde\s+\d", r"\bPasal\s+\d",
    r"\bBAB\s+[IVXLC]",
    # Structural enumeration
    r"^\s*\(\d+\)\s", r"^\s*\d+\.\s+[A-Z]", r"^\s*\(\d+\)\s*[A-Z]",
]
MIN_MARKERS = 3


# A numbered Article/Section/Artículo heading is on its own near-decisive
# evidence of legislative drafting, so one of these plus any other marker is
# enough. A flat count of 3 wrongly rejected Saudi Arabia's PDPL, whose English
# text is unambiguously a statute ("Personal Data Protection Law / Article 1 /
# ... shall ...") but happens to enumerate as "1-", "2-" rather than in any of
# the other listed styles.
STRONG_MARKERS = [
    r"\bArticle\s+\d", r"\bSection\s+\d", r"\bArt(?:igo|ículo)\s*\d",
    r"\bArtikel\s+\d", r"\bMadde\s+\d", r"\bPasal\s+\d",
]


def looks_like_statute(text: str) -> tuple[bool, str]:
    """Structural sanity check. Returns (ok, reason)."""
    if len(text) < MIN_CHARS:
        return False, f"too short ({len(text)} chars < {MIN_CHARS})"
    hits = sum(
        1 for pat in STATUTE_MARKERS
        if re.search(pat, text, re.IGNORECASE | re.MULTILINE)
    )
    strong = any(
        re.search(pat, text, re.IGNORECASE | re.MULTILINE) for pat in STRONG_MARKERS
    )
    needed = 2 if strong else MIN_MARKERS
    if hits < needed:
        return False, (f"only {hits} statutory markers found "
                       f"(need {needed}{' with a numbered-Article heading' if strong else ''})")
    # A page that is mostly navigation has a very low ratio of sentence-ending
    # punctuation to length.
    if text.count(".") / max(len(text), 1) < 0.002:
        return False, "too little sentence punctuation — probably a navigation page"
    return True, "ok"


def html_to_text(html: str) -> str:
    """
    Structural HTML -> text. No model, no rewriting.

    BeautifulSoup with the stdlib parser (lxml is not installed on the target
    box); script/style/nav/header/footer are dropped as page furniture.
    """
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "nav", "header", "footer",
                         "form", "noscript", "svg", "button"]):
            tag.decompose()
        text = soup.get_text("\n")
    except Exception as e:  # noqa: BLE001 — fall back to tag stripping
        logger.warning("bs4 failed (%s) — falling back to tag stripping", e)
        text = re.sub(r"<(script|style)[\s\S]*?</\1>", " ", html, flags=re.I)
        text = re.sub(r"<[^>]+>", "\n", text)

    import html as html_mod
    text = html_mod.unescape(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)
    return text.strip()


def pdf_to_text(raw: bytes, tmp: Path) -> str:
    tmp.write_bytes(raw)
    try:
        import pdfplumber
        with pdfplumber.open(str(tmp)) as pdf:
            return "\n\n".join(p.extract_text() or "" for p in pdf.pages).strip()
    except Exception as e:  # noqa: BLE001
        logger.warning("pdfplumber failed on %s: %s", tmp.name, e)
        return ""
    finally:
        tmp.unlink(missing_ok=True)


def fetch_paginated(spec: dict, tmp_dir: Path, timeout: int = 60,
                    delay: float = 0.4) -> tuple[Optional[str], str]:
    """
    Assemble a statute served one article per page.

    Pages are concatenated in order with their own headings preserved, so the
    result is still verbatim source text -- only the page boundaries are
    removed. Individual page failures are tolerated (statutes have gaps and
    repealed articles); the statute check is applied to the assembled whole.
    """
    pattern, lo, hi = spec["pattern"], spec["range"][0], spec["range"][1]
    parts, ok_pages, fail_pages = [], 0, 0
    for n in range(lo, hi + 1):
        text, _note = fetch_one(pattern.format(n=n), tmp_dir, timeout,
                                check_statute=False)
        if text and len(text) > 300:
            parts.append(text)
            ok_pages += 1
        else:
            fail_pages += 1
        time.sleep(delay)

    if not parts:
        return None, f"paginated: all {fail_pages} pages failed"
    joined = "\n\n".join(parts)
    ok, reason = looks_like_statute(joined)
    if not ok:
        return None, f"paginated ({ok_pages} pages): {reason}"
    return joined, f"paginated, {ok_pages} pages, {fail_pages} missing, {len(joined):,} chars"


def fetch_one(url: str, tmp_dir: Path, timeout: int = 60, check_statute: bool = True) -> tuple[Optional[str], str]:
    """Fetch and extract one URL. Returns (text_or_None, status_note)."""
    try:
        resp = requests.get(
            url, headers={"User-Agent": UA, "Accept-Language": "en"},
            timeout=timeout, allow_redirects=True,
        )
    except requests.RequestException as e:
        return None, f"request failed: {type(e).__name__}"

    if resp.status_code != 200:
        return None, f"HTTP {resp.status_code}"
    if not resp.content:
        return None, "empty body (likely a bot-protection interstitial)"

    ctype = resp.headers.get("content-type", "").lower()
    if "pdf" in ctype or url.lower().endswith(".pdf"):
        text = pdf_to_text(resp.content, tmp_dir / "_tmp.pdf")
        kind = "pdf"
    else:
        text = html_to_text(resp.text)
        kind = "html"

    if not text.strip():
        return None, f"{kind}: extraction produced no text"
    if check_statute:
        ok, reason = looks_like_statute(text)
        if not ok:
            return None, f"{kind}: {reason}"
    return text, f"{kind}, {len(text):,} chars"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Fetch a statutory corpus, verbatim.")
    p.add_argument("--registry", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--only", nargs="+", default=None, help="jurisdiction ids")
    p.add_argument("--delay", type=float, default=1.5,
                   help="seconds between requests, to stay polite")
    p.add_argument("--timeout", type=int, default=60)
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)-7s %(message)s")

    registry = json.loads(args.registry.read_text())
    entries = registry["jurisdictions"]
    if args.only:
        entries = [e for e in entries if e["id"] in set(args.only)]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    text_dir = out_dir / "text"
    text_dir.mkdir(exist_ok=True)

    got, gaps = [], []
    for e in entries:
        jid, name = e["id"], e["name"]
        result_text, notes = None, []
        if e.get("paginate"):
            text, note = fetch_paginated(e["paginate"], out_dir, args.timeout)
            notes.append(f"{e['paginate']['pattern']} -> {note}")
            if text:
                result_text = text
        for url in ([] if result_text else e.get("urls", [])):
            text, note = fetch_one(url, out_dir, args.timeout)
            notes.append(f"{url} -> {note}")
            if text:
                result_text = text
                break
            time.sleep(args.delay)

        if result_text:
            path = text_dir / f"{jid}.txt"
            path.write_text(result_text)
            got.append({"id": jid, "name": name, "adequacy": e.get("adequacy"),
                        "is_reference": e.get("is_reference", False),
                        "chars": len(result_text), "path": str(path),
                        "source": notes[-1].split(" -> ")[0]})
            print(f"  OK    {jid:<18} {len(result_text):>9,} chars")
        else:
            gaps.append({"id": jid, "name": name, "adequacy": e.get("adequacy"),
                         "is_reference": e.get("is_reference", False),
                         "attempts": notes})
            print(f"  GAP   {jid:<18} {notes[-1][:88] if notes else 'no urls'}")
        time.sleep(args.delay)

    manifest = {
        "reference": registry["_about"]["reference"],
        "label": registry["_about"]["label"],
        "n_fetched": len(got),
        "n_gaps": len(gaps),
        "fetched": got,
        "gaps": gaps,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    adequate = sum(1 for g in got if g["adequacy"] == 1)
    not_adequate = sum(1 for g in got if g["adequacy"] == 0)
    have_ref = any(g["is_reference"] for g in got)

    print(f"\n{len(got)} fetched, {len(gaps)} gaps")
    print(f"  adequate={adequate}  not-adequate={not_adequate}  "
          f"reference={'yes' if have_ref else 'MISSING'}")
    if len(got) < 15:
        print("\n  WARNING: induction needs roughly 15+ comparable documents. "
              "Supply the gaps manually before running the pipeline.")
    if gaps:
        print("\nGaps needing manual supply "
              f"(drop files into {text_dir}/<id>.txt):")
        for g in gaps:
            print(f"  {g['id']:<18} {g['name']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

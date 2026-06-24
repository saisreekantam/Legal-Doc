#!/usr/bin/env python3
"""
diagnose_parser.py — Run the 3-pass parser on all available PDFs and report
what's found, what's missing, and show actual extracted text snippets.

Usage: python diagnose_parser.py
"""

import sys
import os
import logging
sys.path.insert(0, os.path.dirname(__file__))

logging.basicConfig(
    level=logging.WARNING,   # suppress noisy INFO from parser during diagnosis
    format="%(levelname)s %(name)s: %(message)s"
)

import pdfplumber
from agents.parser import LegalDocumentParser
from config import SECTION_LABELS

DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "wang_10_countries")

DOCS = {
    "Dominica":  "dominica_dmdrp.pdf",
    "Italy":     "italy_itdrp.pdf",
    "Poland":    "poland_pldrp.pdf",
    "UAE":       "uae_aedrp.pdf",
    "USA":       "usa_usdrp.pdf",
    "UDRP":      "udrp_guide.pdf",
}

EXPECTED_MISSING = {
    # From last run — structural divergence for judicial/non-UDRP docs
    "Dominica": {"bad_faith_criteria", "panel_structure", "legitimate_interest_criteria",
                  "fee_structure", "evidence_requirements", "available_remedies", "dispute_mechanism_type"},
    "Poland":   {"bad_faith_criteria", "legitimate_interest_criteria"},
    "Italy":    {"bad_faith_criteria", "legitimate_interest_criteria"},
}

def extract_text(pdf_path: str) -> str:
    with pdfplumber.open(pdf_path) as pdf:
        pages = [p.extract_text() or "" for p in pdf.pages]
    return "\n".join(pages)

def diagnose(name: str, pdf_file: str, parser: LegalDocumentParser):
    path = os.path.join(DATA_DIR, pdf_file)
    if not os.path.exists(path):
        print(f"\n{'='*60}")
        print(f"  {name} — FILE NOT FOUND: {pdf_file}")
        return

    print(f"\n{'='*60}")
    print(f"  {name}  ({pdf_file})")
    print(f"{'='*60}")

    text = extract_text(path)
    print(f"  Raw text: {len(text):,} chars  |  {len(text.split()):,} words")

    # Run WITHOUT LLM fallback first to see P1+P2 performance
    sections_p1p2 = parser.parse(text, use_llm_fallback=False)
    missing_p1p2  = [l for l in SECTION_LABELS if l not in sections_p1p2]

    print(f"\n  Pass 1+2 results: {len(sections_p1p2)}/{len(SECTION_LABELS)} sections found")
    print(f"  Found:   {sorted(sections_p1p2.keys())}")
    print(f"  Missing: {sorted(missing_p1p2)}")

    # For each found section, show first 200 chars and pass method
    print(f"\n  --- Section Details ---")
    for label in SECTION_LABELS:
        if label in sections_p1p2:
            snippet = sections_p1p2[label][:200].replace('\n', ' ')
            length  = len(sections_p1p2[label])
            print(f"  [FOUND ] {label:<35} ({length:>5} chars) :: {snippet[:100]}...")
        else:
            print(f"  [MISS  ] {label}")

    # Check against expected missing
    expected = EXPECTED_MISSING.get(name, set())
    unexpected_missing = set(missing_p1p2) - expected
    unexpected_found   = expected - set(missing_p1p2)
    if unexpected_missing:
        print(f"\n  !! NEW regressions (were found before, now missing): {sorted(unexpected_missing)}")
    if unexpected_found:
        print(f"\n  ++ IMPROVEMENTS (were missing before, now found):    {sorted(unexpected_found)}")

    # Now run WITH LLM fallback if there are missing sections
    if missing_p1p2:
        print(f"\n  --- Pass 3 (LLM fallback) ---")
        sections_full = parser.parse(text, use_llm_fallback=True)
        llm_recovered = [l for l in missing_p1p2 if l in sections_full]
        still_missing  = [l for l in missing_p1p2 if l not in sections_full]
        if llm_recovered:
            print(f"  LLM recovered: {llm_recovered}")
            for label in llm_recovered:
                snippet = sections_full[label][:150].replace('\n', ' ')
                print(f"    [{label}] {snippet}...")
        if still_missing:
            print(f"  Still missing after LLM: {still_missing}")
        print(f"  Final: {len(sections_full)}/{len(SECTION_LABELS)}")


def main():
    parser = LegalDocumentParser()
    print("\nMALDCA Parser Diagnostic")
    print(f"Testing {len(DOCS)} documents against {len(SECTION_LABELS)} section labels\n")

    summary = {}
    for name, pdf_file in DOCS.items():
        diagnose(name, pdf_file, parser)

    print(f"\n{'='*60}")
    print("Diagnostic complete.")

if __name__ == "__main__":
    main()

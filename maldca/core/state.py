# core/state.py — MALDCAState TypedDict
# Shared state object passed through the entire LangGraph pipeline.
# Every agent reads from and writes to this state.

import operator
from typing import TypedDict, Optional, List, Dict, Any, Annotated


class MALDCAState(TypedDict):
    # ── Input ─────────────────────────────────────────────────────────────
    doc1_url:  str
    doc2_url:  str
    country1:  str   # e.g. "Poland", "Dominica", "UDRP"
    country2:  str

    # ── Ingestion outputs ─────────────────────────────────────────────────
    doc1_raw:      Optional[str]   # raw fetched text (pre-translation)
    doc2_raw:      Optional[str]
    doc1_clean:    Optional[str]   # English, cleaned, ready for analysis
    doc2_clean:    Optional[str]
    doc1_language: Optional[str]   # detected original language code ("pl", "en", …)
    doc2_language: Optional[str]
    doc1_deontic:  Optional[Dict]  # {SHALL, MAY, MUST_NOT (ratios), total_sentences}
    doc2_deontic:  Optional[Dict]
    doc1_meta:     Optional[Dict]  # mechanism_type, legal_system, year, region, …
    doc2_meta:     Optional[Dict]

    # ── Parser outputs (populated via parallel Send nodes) ─────────────────
    doc1_sections:        Optional[Dict]   # {section_label: text}
    doc2_sections:        Optional[Dict]
    doc1_total_sections:  Optional[int]
    doc2_total_sections:  Optional[int]

    # ── Section Mapper output ──────────────────────────────────────────────
    # List of (sec_a_text, sec_b_text, labse_confidence_float)
    section_matches: Optional[List]

    # ── Attribute Extractor output ─────────────────────────────────────────
    doc1_attrs:       Optional[Dict]   # 44 attributes, keyed by attribute name
    doc2_attrs:       Optional[Dict]
    extraction_flags: Optional[List]   # low-confidence or inconsistent attributes

    # ── Comparison Agent output ────────────────────────────────────────────
    mdcs_result: Optional[Dict]
    # mdcs_result schema:
    # {
    #   "mdcs": float,
    #   "dimensions": {"fe": f, "ps": f, "os": f, "cc": f, "nf": f},
    #   "mechanism_guard_fired": bool,
    #   "mechanism_penalty": float,
    #   "wang_cosine": float,
    #   "fpr": float,
    #   "is_semantic_false_positive": bool,
    #   "severity": "high" | "medium" | "none"
    # }

    # ── Reasoning Agent output ─────────────────────────────────────────────
    explanation: Optional[str]

    # ── Control ───────────────────────────────────────────────────────────
    cache_hit:     bool
    # Annotated so parallel parser branches can both write without conflict (last write wins)
    current_agent: Annotated[str, lambda a, b: b]
    # errors uses operator.add reducer so parallel branches can append safely
    errors: Annotated[List[str], operator.add]


def make_initial_state(
    doc1_url: str,
    doc2_url: str,
    country1: str,
    country2: str,
) -> MALDCAState:
    """Return a fully-initialized state with all optional fields set to None."""
    return MALDCAState(
        doc1_url=doc1_url,
        doc2_url=doc2_url,
        country1=country1,
        country2=country2,
        doc1_raw=None,
        doc2_raw=None,
        doc1_clean=None,
        doc2_clean=None,
        doc1_language=None,
        doc2_language=None,
        doc1_deontic=None,
        doc2_deontic=None,
        doc1_meta=None,
        doc2_meta=None,
        doc1_sections=None,
        doc2_sections=None,
        doc1_total_sections=None,
        doc2_total_sections=None,
        section_matches=None,
        doc1_attrs=None,
        doc2_attrs=None,
        extraction_flags=None,
        mdcs_result=None,
        explanation=None,
        cache_hit=False,
        current_agent="orchestrator",
        errors=[],
    )

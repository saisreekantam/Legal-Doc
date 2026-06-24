# agents/comparison.py — Comparison Agent
#
# Computes the Multi-dimensional Convergence Score (MDCS) between two DRP documents.
#
# MDCS formula (from config.MDCS_WEIGHTS):
#   MDCS_raw = 0.35·FE + 0.25·PS + 0.20·OS + 0.10·CC + 0.10·NF
#   MDCS     = MDCS_raw × mechanism_penalty
#
# Five dimensions:
#   FE — Functional Equivalence   (0.35): core mechanism, UDRP three-prong, binding nature
#   PS — Procedural Similarity    (0.25): deadlines, panel sizes, filing mechanics
#   OS — Outcome Similarity       (0.20): remedies, appeals, implementation
#   CC — Conceptual Coverage      (0.10): bad faith factors, legitimate interest defenses
#   NF — Normative Force          (0.10): deontic profile distance (SHALL/MAY/MUST_NOT)
#
# Mechanism Guard:
#   If doc1 and doc2 have different mechanism types (administrative vs judicial),
#   MDCS is multiplied by (1 − MECHANISM_GUARD_ALPHA) = 0.85.
#   This prevents a high LaBSE cosine similarity from masking a structural divergence.
#
# False Positive Rate (FPR):
#   FPR = max(0, wang_cosine − MDCS)
#   wang_cosine = mean LaBSE score across matched section pairs (Wang et al. method)
#   is_semantic_false_positive = FPR ≥ FPR_THRESHOLD (0.20)
#
# Output (mdcs_result dict):
#   {
#     "mdcs":                    float,
#     "mdcs_raw":                float,     # before mechanism penalty
#     "dimensions": {
#       "fe": float, "ps": float, "os": float, "cc": float, "nf": float
#     },
#     "mechanism_guard_fired":   bool,
#     "mechanism_penalty":       float,     # 1.0 or 0.85
#     "wang_cosine":             float,
#     "fpr":                     float,
#     "is_semantic_false_positive": bool,
#     "severity":                str,       # "high" | "medium" | "none"
#     "dimension_detail":        dict,      # per-attribute contribution breakdown
#   }

import logging
import math
from typing import Any, Optional

from config import (
    MDCS_WEIGHTS,
    MECHANISM_GUARD_ALPHA,
    FPR_THRESHOLD,
    MIN_SENTENCES_FOR_NF,
    KNOWN_MECHANISMS,
)
from core.state import MALDCAState

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Dimension attribute weights
# Each dict must sum to 1.0
# ─────────────────────────────────────────────────────────────────────────────

FE_WEIGHTS: dict[str, float] = {
    "dispute_provider_type":               0.25,
    "three_element_conjunctive_test":      0.20,
    "binding_on_registrar":                0.10,
    "mandatory_submission_for_registrant": 0.10,
    "complainant_must_have_trademark":     0.10,
    "panel_decides":                       0.10,
    "arbitration_rules_apply":             0.10,
    "scope_ccTLD_only":                    0.05,
}

PS_WEIGHTS: dict[str, float] = {
    "response_deadline_days":              0.20,
    "panel_decision_days":                 0.20,
    "single_member_panel_available":       0.15,
    "three_member_panel_available":        0.15,
    "complainant_can_select_size":         0.10,
    "respondent_can_select_size":          0.10,
    "filing_method_online":                0.05,
    "registrar_lockdown_during_proceeding": 0.05,
}

OS_WEIGHTS: dict[str, float] = {
    "remedy_transfer":                     0.25,
    "remedy_cancellation":                 0.25,
    "court_appeal_available":              0.20,
    "mutual_jurisdiction_clause":          0.10,
    "remedy_financial_penalty":            0.05,
    "remedy_costs_awarded":                0.05,
    "default_decision_if_no_response":     0.05,
    "implementation_waiting_period_days":  0.05,
}

CC_WEIGHTS: dict[str, float] = {
    "bad_faith_factors_enumerated":        0.25,
    "legitimate_interest_defenses_listed": 0.25,
    "bona_fide_offering_defense":          0.15,
    "commonly_known_by_name_defense":      0.15,
    "noncommercial_fair_use_defense":      0.10,
    "reverse_domain_hijacking_provision":  0.05,
    "abuse_of_process_provision":          0.05,
}

# Verify weights sum to ~1.0
for _name, _w in [
    ("FE", FE_WEIGHTS), ("PS", PS_WEIGHTS), ("OS", OS_WEIGHTS), ("CC", CC_WEIGHTS)
]:
    _total = round(sum(_w.values()), 6)
    assert abs(_total - 1.0) < 1e-4, f"{_name} weights sum to {_total}, not 1.0"


# ─────────────────────────────────────────────────────────────────────────────
# Attribute-level similarity functions
# ─────────────────────────────────────────────────────────────────────────────

def _bool_sim(v1: Any, v2: Any) -> float:
    """
    Boolean similarity.
      Both True  → 1.00  (identical presence)
      Both False → 0.50  (identical absence — structural convergence but not UDRP-aligned)
      Mixed      → 0.00  (divergent)
    """
    b1 = bool(v1) if v1 is not None else False
    b2 = bool(v2) if v2 is not None else False
    if b1 and b2:
        return 1.0
    if not b1 and not b2:
        return 0.5
    return 0.0


def _num_sim(v1: Optional[int], v2: Optional[int]) -> float:
    """
    Numeric similarity for day counts etc.
      Both None      → 0.50  (both unspecified — neutral)
      One None       → 0.25  (one unspecified — mild divergence)
      Both present   → 1 − |v1−v2| / max(v1, v2, 1)
    """
    if v1 is None and v2 is None:
        return 0.50
    if v1 is None or v2 is None:
        return 0.25
    if v1 == v2:
        return 1.0
    denom = max(v1, v2, 1)
    return max(0.0, 1.0 - abs(v1 - v2) / denom)


def _type_sim(t1: Optional[str], t2: Optional[str]) -> float:
    """
    Dispute provider type similarity.
    """
    if t1 is None or t2 is None:
        return 0.25
    if t1 == t2:
        return 1.0
    # Administrative ↔ hybrid / judicial ↔ hybrid
    if set([t1, t2]) in (
        {"administrative_body", "hybrid"},
        {"court", "hybrid"},
    ):
        return 0.50
    # Administrative ↔ judicial — maximal divergence
    return 0.0


def _sim(attr_name: str, v1: Any, v2: Any) -> float:
    """Dispatch to the correct similarity function based on attribute name."""
    from agents.attribute_extractor import ATTRIBUTES
    meta = ATTRIBUTES.get(attr_name, {})
    attr_type = meta.get("type", "bool")

    if attr_name == "dispute_provider_type":
        return _type_sim(v1, v2)
    if attr_type == "bool":
        return _bool_sim(v1, v2)
    if attr_type == "int_or_null":
        return _num_sim(v1, v2)
    # str_enum or others — fall back to equality check
    if v1 is None and v2 is None:
        return 0.5
    if v1 is None or v2 is None:
        return 0.25
    return 1.0 if v1 == v2 else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Dimension scorers
# Each returns (score: float, detail: dict)
# ─────────────────────────────────────────────────────────────────────────────

def _score_dimension(
    weight_map: dict[str, float],
    attrs1: dict,
    attrs2: dict,
) -> tuple[float, dict]:
    """
    Compute a weighted average of attribute similarities.
    Returns (dimension_score, {attr: sim_value} detail).
    """
    total_weight = 0.0
    weighted_sum = 0.0
    detail: dict[str, float] = {}

    for attr, weight in weight_map.items():
        v1 = attrs1.get(attr)
        v2 = attrs2.get(attr)
        sim = _sim(attr, v1, v2)
        detail[attr] = round(sim, 4)
        weighted_sum += weight * sim
        total_weight  += weight

    score = weighted_sum / total_weight if total_weight > 0 else 0.0
    return round(score, 4), detail


def score_fe(attrs1: dict, attrs2: dict) -> tuple[float, dict]:
    return _score_dimension(FE_WEIGHTS, attrs1, attrs2)


def score_ps(attrs1: dict, attrs2: dict) -> tuple[float, dict]:
    return _score_dimension(PS_WEIGHTS, attrs1, attrs2)


def score_os(attrs1: dict, attrs2: dict) -> tuple[float, dict]:
    return _score_dimension(OS_WEIGHTS, attrs1, attrs2)


def score_cc(
    attrs1: dict,
    attrs2: dict,
    section_matches: Optional[list] = None,
) -> tuple[float, dict]:
    """
    Conceptual coverage — attribute agreement + section-level semantic signal.

    CC = 0.70 × attribute_cc  +  0.30 × semantic_cc

    semantic_cc combines:
      • structural_coverage_ratio  — fraction of canonical sections present in BOTH docs
        (derived from section_matches, already LaBSE-aligned)
      • direct_mean_score          — mean LaBSE cosine of directly matched section pairs

    The 0.30 semantic weight means raw text similarity contributes to CC but cannot
    dominate it — the attribute-based component still drives most of the score.
    This corrects for cases where the LLM misses a concept that clearly appears in
    semantically-aligned sections (e.g., three-prong test in usTLD).
    """
    attr_score, attr_detail = _score_dimension(CC_WEIGHTS, attrs1, attrs2)

    semantic_cc = 0.5   # neutral default when no section_matches provided
    sem_detail: dict = {}

    if section_matches:
        from agents.section_mapper import get_structural_coverage
        cov = get_structural_coverage(section_matches)
        coverage_ratio = cov.get("coverage_ratio", 0.5)
        direct_mean    = cov.get("direct_mean_score", 0.5)
        # Blend coverage ratio and mean score equally
        semantic_cc = round((coverage_ratio + direct_mean) / 2, 4)
        sem_detail = {
            "coverage_ratio": coverage_ratio,
            "direct_mean_score": direct_mean,
            "semantic_cc": semantic_cc,
        }

    cc = round(0.70 * attr_score + 0.30 * semantic_cc, 4)
    detail = {**attr_detail, **sem_detail, "attr_cc": round(attr_score, 4)}
    return cc, detail


def score_nf(
    deontic1: Optional[dict],
    deontic2: Optional[dict],
) -> tuple[float, dict]:
    """
    Normative force similarity based on deontic profile vectors.
    vector = (SHALL_ratio, MAY_ratio, MUST_NOT_ratio)

    NF = max(0, 1 - euclidean_distance / √3)
    √3 is the maximum possible Euclidean distance between two unit-bounded vectors.

    Returns 0.5 (neutral) if either doc has fewer than MIN_SENTENCES_FOR_NF sentences
    or deontic profile is unavailable.
    """
    if not deontic1 or not deontic2:
        return 0.5, {"reason": "deontic_unavailable"}

    n1 = deontic1.get("total_sentences", 0)
    n2 = deontic2.get("total_sentences", 0)
    if n1 < MIN_SENTENCES_FOR_NF or n2 < MIN_SENTENCES_FOR_NF:
        return 0.5, {"reason": f"too_few_sentences({n1},{n2})"}

    s1 = (deontic1.get("SHALL", 0.0), deontic1.get("MAY", 0.0), deontic1.get("MUST_NOT", 0.0))
    s2 = (deontic2.get("SHALL", 0.0), deontic2.get("MAY", 0.0), deontic2.get("MUST_NOT", 0.0))

    euclidean = math.sqrt(sum((a - b) ** 2 for a, b in zip(s1, s2)))
    max_dist  = math.sqrt(3.0)
    nf = max(0.0, 1.0 - euclidean / max_dist)

    detail = {
        "doc1_SHALL": round(s1[0], 4), "doc1_MAY": round(s1[1], 4), "doc1_MUST_NOT": round(s1[2], 4),
        "doc2_SHALL": round(s2[0], 4), "doc2_MAY": round(s2[1], 4), "doc2_MUST_NOT": round(s2[2], 4),
        "euclidean_distance": round(euclidean, 4),
    }
    return round(nf, 4), detail


# ─────────────────────────────────────────────────────────────────────────────
# Wang cosine — section-level LaBSE average (traditional baseline)
# ─────────────────────────────────────────────────────────────────────────────

def compute_wang_cosine(section_matches: list[dict]) -> float:
    """
    Compute the Wang et al. baseline: average LaBSE cosine across matched pairs.
    Only counts pairs with actual scores (excludes unmatched sections).
    Returns 0.0 if no matches.
    """
    scores = [
        m["score"] for m in section_matches
        if m.get("score", 0) > 0
    ]
    if not scores:
        return 0.0
    return round(sum(scores) / len(scores), 4)


# ─────────────────────────────────────────────────────────────────────────────
# Mechanism Guard
# ─────────────────────────────────────────────────────────────────────────────

def check_mechanism_guard(
    country1: str,
    country2: str,
    attrs1: dict,
    attrs2: dict,
    meta1: Optional[dict],
    meta2: Optional[dict],
) -> tuple[bool, float]:
    """
    Fire the mechanism guard if the two documents use structurally different
    dispute mechanisms (administrative vs judicial).

    Priority:
      1. KNOWN_MECHANISMS lookup (hardcoded from corpus CSV — most reliable)
      2. doc metadata mechanism_type
      3. Extracted attribute dispute_provider_type

    Returns (fired: bool, penalty_multiplier: float)
    Penalty = 1.0 (no penalty) or (1 - MECHANISM_GUARD_ALPHA) if fired.
    """
    def _get_mechanism(country: str, meta: Optional[dict], attrs: dict) -> str:
        if country and country in KNOWN_MECHANISMS:
            return KNOWN_MECHANISMS[country]
        if meta and meta.get("mechanism_type"):
            return meta["mechanism_type"]
        ptype = attrs.get("dispute_provider_type") or "administrative_body"
        if "court" in ptype:
            return "judicial"
        if "hybrid" in ptype:
            return "hybrid"
        return "administrative"

    m1 = _get_mechanism(country1, meta1, attrs1)
    m2 = _get_mechanism(country2, meta2, attrs2)

    # Guard fires on admin ↔ judicial cross-pair
    # hybrid counts as neither → partial guard
    if m1 == m2:
        fired = False
    elif "hybrid" in (m1, m2):
        # One is hybrid — apply half-penalty
        fired = True
    else:
        fired = True

    penalty = (1.0 - MECHANISM_GUARD_ALPHA) if fired else 1.0

    logger.debug(
        "MechanismGuard: %s=%s, %s=%s → fired=%s, penalty=%.3f",
        country1, m1, country2, m2, fired, penalty,
    )
    return fired, round(penalty, 4)


# ─────────────────────────────────────────────────────────────────────────────
# Full MDCS computation
# ─────────────────────────────────────────────────────────────────────────────

def _apply_mechanism_overrides(country: str, meta: Optional[dict], attrs: dict) -> dict:
    """
    Return a copy of attrs with mechanism-type FE attributes corrected using
    ground-truth from KNOWN_MECHANISMS (or document metadata as fallback).

    Only overrides attributes that are *definitional consequences* of the
    mechanism type — not nuanced legal provisions that may vary within a type.

    Judicial mechanism:
      • dispute_provider_type → "court"
      • panel_decides         → False  (court judge decides, not a panel)
      • arbitration_rules_apply → False (civil procedure, not arbitration)

    Administrative mechanism:
      • dispute_provider_type → "administrative_body"
      (panel_decides / arbitration_rules_apply left to LLM — valid variation exists)

    Hybrid / unknown country: no override applied.
    """
    mechanism = None
    if country and country in KNOWN_MECHANISMS:
        mechanism = KNOWN_MECHANISMS[country]
    elif meta and meta.get("mechanism_type"):
        mechanism = meta["mechanism_type"]

    if mechanism is None:
        return attrs  # no ground truth — trust LLM extraction

    overrides: dict = {}
    if mechanism == "judicial":
        overrides = {
            "dispute_provider_type":   "court",
            "panel_decides":           False,
            "arbitration_rules_apply": False,
        }
    elif mechanism == "administrative":
        overrides = {
            "dispute_provider_type": "administrative_body",
        }
    elif mechanism == "hybrid":
        overrides = {
            "dispute_provider_type": "hybrid",
        }

    if overrides:
        corrected = dict(attrs)
        corrected.update(overrides)
        return corrected
    return attrs


def compute_mdcs(
    attrs1: dict,
    attrs2: dict,
    deontic1: Optional[dict],
    deontic2: Optional[dict],
    section_matches: list[dict],
    country1: str = "",
    country2: str = "",
    meta1: Optional[dict] = None,
    meta2: Optional[dict] = None,
) -> dict:
    """
    Compute the full MDCS result dict.

    Parameters
    ----------
    attrs1, attrs2        : 44-attribute dicts from attribute_extractor
    deontic1, deontic2    : deontic profile dicts from ingestion (MAY/SHALL/MUST_NOT)
    section_matches       : output from section_mapper
    country1, country2    : country names for mechanism guard lookup
    meta1, meta2          : document metadata dicts (mechanism_type, legal_system, …)

    Returns
    -------
    Full mdcs_result dict (see module docstring for schema)
    """
    # Ground-truth mechanism override — keeps FE consistent with the mechanism guard.
    # Only affects attributes that are definitional to the mechanism type.
    # Does NOT mutate the original dicts passed in from state.
    attrs1 = _apply_mechanism_overrides(country1, meta1, attrs1)
    attrs2 = _apply_mechanism_overrides(country2, meta2, attrs2)

    fe, fe_detail = score_fe(attrs1, attrs2)
    ps, ps_detail = score_ps(attrs1, attrs2)
    os, os_detail = score_os(attrs1, attrs2)
    cc, cc_detail = score_cc(attrs1, attrs2, section_matches)
    nf, nf_detail = score_nf(deontic1, deontic2)

    weights = MDCS_WEIGHTS
    mdcs_raw = (
        weights["functional_equivalence"] * fe
        + weights["procedural_similarity"]  * ps
        + weights["outcome_similarity"]     * os
        + weights["conceptual_coverage"]    * cc
        + weights["normative_force"]        * nf
    )
    mdcs_raw = round(mdcs_raw, 4)

    # Mechanism guard
    guard_fired, penalty = check_mechanism_guard(
        country1, country2, attrs1, attrs2, meta1, meta2
    )
    mdcs = round(mdcs_raw * penalty, 4)

    # Wang cosine (traditional baseline)
    wang_cosine = compute_wang_cosine(section_matches)

    # FPR — gap between LaBSE surface similarity and actual functional equivalence
    fpr = round(max(0.0, wang_cosine - mdcs), 4)
    is_fpr = fpr >= FPR_THRESHOLD

    # Severity
    if is_fpr and guard_fired:
        severity = "high"
    elif is_fpr or guard_fired:
        severity = "medium"
    else:
        severity = "none"

    result = {
        "mdcs":       mdcs,
        "mdcs_raw":   mdcs_raw,
        "dimensions": {
            "fe": fe,
            "ps": ps,
            "os": os,
            "cc": cc,
            "nf": nf,
        },
        "mechanism_guard_fired":      guard_fired,
        "mechanism_penalty":          penalty,
        "wang_cosine":                wang_cosine,
        "fpr":                        fpr,
        "is_semantic_false_positive": is_fpr,
        "severity":                   severity,
        "dimension_detail": {
            "fe": fe_detail,
            "ps": ps_detail,
            "os": os_detail,
            "cc": cc_detail,
            "nf": nf_detail,
        },
    }

    logger.info(
        "MDCS(%s, %s): %.4f (fe=%.3f ps=%.3f os=%.3f cc=%.3f nf=%.3f) "
        "guard=%s wang=%.3f fpr=%.3f severity=%s",
        country1, country2, mdcs,
        fe, ps, os, cc, nf,
        guard_fired, wang_cosine, fpr, severity,
    )
    return result


# ─────────────────────────────────────────────────────────────────────────────
# LangGraph node
# ─────────────────────────────────────────────────────────────────────────────

def comparison_node(state: MALDCAState) -> dict:
    """
    LangGraph node: compute MDCS for the document pair in state.
    Replaces the stub in orchestrator.py.
    """
    country1 = state.get("country1", "doc1")
    country2 = state.get("country2", "doc2")
    logger.info("=== Comparison Agent (%s vs %s) ===", country1, country2)

    attrs1 = state.get("doc1_attrs") or {}
    attrs2 = state.get("doc2_attrs") or {}

    if not attrs1 and not attrs2:
        logger.error("comparison_node: no attributes available")
        return {
            "mdcs_result":   _empty_result(),
            "current_agent": "comparison",
            "errors":        ["comparison: no doc attrs available"],
        }

    result = compute_mdcs(
        attrs1=attrs1,
        attrs2=attrs2,
        deontic1=state.get("doc1_deontic"),
        deontic2=state.get("doc2_deontic"),
        section_matches=state.get("section_matches") or [],
        country1=country1,
        country2=country2,
        meta1=state.get("doc1_meta"),
        meta2=state.get("doc2_meta"),
    )

    return {
        "mdcs_result":   result,
        "current_agent": "comparison",
    }


def _empty_result() -> dict:
    return {
        "mdcs": 0.0, "mdcs_raw": 0.0,
        "dimensions": {"fe": 0.0, "ps": 0.0, "os": 0.0, "cc": 0.0, "nf": 0.0},
        "mechanism_guard_fired": False, "mechanism_penalty": 1.0,
        "wang_cosine": 0.0, "fpr": 0.0,
        "is_semantic_false_positive": False, "severity": "none",
        "dimension_detail": {},
        "note": "empty — no attributes",
    }

# agents/reasoning.py — Reasoning Agent
#
# Generates a structured human-readable convergence report from the MDCS result.
#
# Two output modes:
#   1. LLM-enhanced  — sends the structured data to Ollama, which writes a
#                       natural-language paragraph explaining the score.
#   2. Template mode — if Ollama is unavailable, assembles the report from
#                       deterministic templates (always produces valid output).
#
# Output: explanation (str) — stored in state["explanation"]
#
# LangGraph node: reasoning_node(state) → partial state dict

import logging
from config import FPR_THRESHOLD
from core.state import MALDCAState

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Convergence tier labels
# ─────────────────────────────────────────────────────────────────────────────

def _convergence_tier(mdcs: float) -> str:
    if mdcs >= 0.80:  return "strong convergence"
    if mdcs >= 0.65:  return "moderate convergence"
    if mdcs >= 0.50:  return "partial convergence"
    if mdcs >= 0.35:  return "limited convergence"
    return "structural divergence"


def _dim_label(score: float) -> str:
    if score >= 0.75: return "high"
    if score >= 0.50: return "moderate"
    if score >= 0.30: return "low"
    return "minimal"


# ─────────────────────────────────────────────────────────────────────────────
# Template-based report (no LLM needed)
# ─────────────────────────────────────────────────────────────────────────────

def _template_report(
    country1: str,
    country2: str,
    result: dict,
    attrs1: dict,
    attrs2: dict,
    flags: list,
) -> str:
    """
    Build a deterministic structured report from the MDCS result dict.
    Used when Ollama is unavailable or as the base for LLM enhancement.
    """
    mdcs     = result.get("mdcs", 0.0)
    mdcs_raw = result.get("mdcs_raw", 0.0)
    dims     = result.get("dimensions", {})
    fe       = dims.get("fe", 0.0)
    ps       = dims.get("ps", 0.0)
    os_      = dims.get("os", 0.0)
    cc       = dims.get("cc", 0.0)
    nf       = dims.get("nf", 0.0)

    guard  = result.get("mechanism_guard_fired", False)
    wcos   = result.get("wang_cosine", 0.0)
    fpr    = result.get("fpr", 0.0)
    is_fpr = result.get("is_semantic_false_positive", False)
    sev    = result.get("severity", "none")
    tier   = _convergence_tier(mdcs)

    # ── Headline ──────────────────────────────────────────────────────────────
    lines = [
        f"MALDCA Convergence Report: {country1} vs {country2}",
        "=" * 60,
        "",
        f"MDCS Score:   {mdcs:.4f}  ({tier})",
        f"Raw Score:    {mdcs_raw:.4f}" + (
            f"  ×{result.get('mechanism_penalty', 1.0):.2f} mechanism penalty" if guard else ""
        ),
        f"Wang Cosine:  {wcos:.4f}  (section-level LaBSE baseline)",
        f"FPR:          {fpr:.4f}" + ("  ⚠ SEMANTIC FALSE POSITIVE" if is_fpr else ""),
        f"Severity:     {sev.upper()}",
        "",
    ]

    # ── Dimension breakdown ───────────────────────────────────────────────────
    lines += [
        "Dimension Breakdown:",
        f"  Functional Equivalence  (w=0.35): {fe:.3f}  [{_dim_label(fe)}]",
        f"  Procedural Similarity   (w=0.25): {ps:.3f}  [{_dim_label(ps)}]",
        f"  Outcome Similarity      (w=0.20): {os_:.3f}  [{_dim_label(os_)}]",
        f"  Conceptual Coverage     (w=0.10): {cc:.3f}  [{_dim_label(cc)}]",
        f"  Normative Force         (w=0.10): {nf:.3f}  [{_dim_label(nf)}]",
        "",
    ]

    # ── Mechanism note ────────────────────────────────────────────────────────
    if guard:
        from config import KNOWN_MECHANISMS
        m1 = KNOWN_MECHANISMS.get(country1) or attrs1.get("dispute_provider_type") or "unknown"
        m2 = KNOWN_MECHANISMS.get(country2) or attrs2.get("dispute_provider_type") or "unknown"
        lines += [
            f"⚠ Mechanism Guard: {country1} ({m1}) vs {country2} ({m2})",
            f"  Cross-mechanism pair detected. MDCS reduced by {result.get('mechanism_penalty', 0.85):.0%}.",
            f"  Raw score {mdcs_raw:.4f} → penalised score {mdcs:.4f}.",
            "",
        ]

    # ── FPR note ──────────────────────────────────────────────────────────────
    if is_fpr:
        overestimate = round((wcos - mdcs) / max(wcos, 0.001) * 100, 1)
        lines += [
            f"⚠ Semantic False Positive (FPR={fpr:.3f} ≥ {FPR_THRESHOLD}):",
            f"  Wang et al. LaBSE similarity ({wcos:.3f}) overstates convergence",
            f"  by {overestimate}% relative to MDCS ({mdcs:.4f}).",
            f"  Surface-level textual similarity does not reflect structural equivalence.",
            "",
        ]

    # ── Key attribute divergences ─────────────────────────────────────────────
    divergences = _find_divergences(attrs1, attrs2, country1, country2)
    if divergences:
        lines.append("Key Policy Divergences:")
        for d in divergences:
            lines.append(f"  • {d}")
        lines.append("")

    # ── Key attribute convergences ────────────────────────────────────────────
    convergences = _find_convergences(attrs1, attrs2)
    if convergences:
        lines.append("Key Policy Convergences:")
        for c in convergences:
            lines.append(f"  ✓ {c}")
        lines.append("")

    # ── Data quality note ─────────────────────────────────────────────────────
    quality_flags = [f for f in flags if "no_section_text" not in f and "ollama_unavailable" not in f]
    if quality_flags:
        lines += [
            f"Data Quality: {len(quality_flags)} attribute extraction flag(s) — results may be incomplete.",
            "",
        ]

    return "\n".join(lines)


def _find_divergences(
    attrs1: dict, attrs2: dict, country1: str, country2: str
) -> list[str]:
    """Identify the most important structural differences between two documents."""
    divs = []

    def check(attr: str, label: str):
        v1 = bool(attrs1.get(attr)) if attrs1.get(attr) is not None else False
        v2 = bool(attrs2.get(attr)) if attrs2.get(attr) is not None else False
        if v1 != v2:
            has  = country1 if v1 else country2
            lack = country2 if v1 else country1
            divs.append(f"{label}: present in {has}, absent in {lack}")

    check("three_element_conjunctive_test",    "UDRP three-element conjunctive test")
    check("bad_faith_factors_enumerated",      "Enumerated bad faith factors")
    check("legitimate_interest_defenses_listed","Legitimate interest defenses")
    check("bona_fide_offering_defense",         "Bona fide offering defense")
    check("remedy_transfer",                    "Domain transfer remedy")
    check("remedy_cancellation",               "Domain cancellation remedy")
    check("remedy_financial_penalty",          "Financial penalty remedy")
    check("court_appeal_available",            "Court appeal mechanism")
    check("mutual_jurisdiction_clause",        "Mutual jurisdiction clause")
    check("single_member_panel_available",     "Single-member panel option")
    check("three_member_panel_available",      "Three-member panel option")
    check("panel_decides",                     "Panel/arbitrator (not court) decides")
    check("binding_on_registrar",              "Decision binding on registrar")
    check("registrar_lockdown_during_proceeding", "Registrar lockdown during proceeding")
    check("decision_published_publicly",       "Public decision publication")

    # Numeric divergences
    def check_num(attr: str, label: str):
        v1 = attrs1.get(attr)
        v2 = attrs2.get(attr)
        if v1 is not None and v2 is not None and v1 != v2:
            divs.append(f"{label}: {country1}={v1} days vs {country2}={v2} days")
        elif (v1 is None) != (v2 is None):
            specified = country1 if v1 is not None else country2
            missing   = country2 if v1 is not None else country1
            val = v1 if v1 is not None else v2
            divs.append(f"{label}: {specified}={val} days, {missing}=unspecified")

    check_num("response_deadline_days",       "Response deadline")
    check_num("panel_decision_days",          "Panel decision deadline")
    check_num("implementation_waiting_period_days", "Implementation wait period")

    return divs[:10]  # cap at 10 most important


def _find_convergences(attrs1: dict, attrs2: dict) -> list[str]:
    """Identify the most important structural similarities between two documents."""
    convs = []
    CONVERGENCE_ATTRS = [
        ("three_element_conjunctive_test",    "Both require the UDRP three-element conjunctive test"),
        ("arbitration_rules_apply",           "Both use administrative/arbitration panel proceedings"),
        ("remedy_transfer",                   "Both offer domain transfer as a remedy"),
        ("remedy_cancellation",               "Both offer domain cancellation as a remedy"),
        ("bad_faith_factors_enumerated",      "Both enumerate specific bad faith factors"),
        ("legitimate_interest_defenses_listed","Both list legitimate interest defenses"),
        ("bona_fide_offering_defense",         "Both recognize bona fide offering as a defense"),
        ("court_appeal_available",            "Both allow court appeal of panel decisions"),
        ("panel_decides",                     "Both use a panel/arbitrator (not court) for decisions"),
        ("binding_on_registrar",              "Both bind the domain registrar to implement decisions"),
        ("single_member_panel_available",     "Both offer single-member panel option"),
        ("three_member_panel_available",      "Both offer three-member panel option"),
        ("decision_published_publicly",       "Both publish decisions publicly"),
    ]
    for attr, label in CONVERGENCE_ATTRS:
        v1 = bool(attrs1.get(attr)) if attrs1.get(attr) is not None else False
        v2 = bool(attrs2.get(attr)) if attrs2.get(attr) is not None else False
        if v1 and v2:
            convs.append(label)
    return convs


# ─────────────────────────────────────────────────────────────────────────────
# LLM-enhanced narrative (optional, wraps template report)
# ─────────────────────────────────────────────────────────────────────────────

def _llm_narrative(client, template_report: str, country1: str, country2: str) -> str:
    """
    Ask the LLM to write a 3-paragraph academic narrative summarising the
    template report. Falls back to the template if the LLM fails or is slow.
    The template report is always included after the LLM narrative.
    """
    prompt = (
        f"You are a legal researcher writing a concise academic summary of a "
        f"domain name dispute resolution policy comparison.\n\n"
        f"Below is a structured analysis comparing {country1} and {country2}.\n"
        f"Write exactly 3 short paragraphs (no bullet points):\n"
        f"  1. Overall convergence finding and MDCS score interpretation\n"
        f"  2. The two most important structural similarities\n"
        f"  3. The two most important structural divergences and their significance\n\n"
        f"Keep the total under 200 words. Use precise legal language.\n\n"
        f"STRUCTURED ANALYSIS:\n{template_report}"
    )
    try:
        narrative = client.generate(prompt, temperature=0.3)
        if narrative and len(narrative.strip()) > 50:
            return narrative.strip() + "\n\n---\n\n" + template_report
    except Exception as e:
        logger.warning("reasoning: LLM narrative failed (%s) — using template only", e)
    return template_report


# ─────────────────────────────────────────────────────────────────────────────
# LangGraph node
# ─────────────────────────────────────────────────────────────────────────────

def reasoning_node(state: MALDCAState) -> dict:
    """
    LangGraph node: produce a human-readable convergence report.
    Replaces the stub in orchestrator.py.
    """
    country1 = state.get("country1", "doc1")
    country2 = state.get("country2", "doc2")
    logger.info("=== Reasoning Agent (%s vs %s) ===", country1, country2)

    # Cache hit path — explanation already in state
    if state.get("cache_hit") and state.get("explanation"):
        logger.info("Returning cached explanation")
        return {"current_agent": "reasoning_done"}

    result = state.get("mdcs_result") or {}
    attrs1 = state.get("doc1_attrs") or {}
    attrs2 = state.get("doc2_attrs") or {}
    flags  = state.get("extraction_flags") or []

    if not result:
        explanation = f"No MDCS result available for {country1} vs {country2}."
        return {"explanation": explanation, "current_agent": "reasoning_done"}

    # Build the template report (always succeeds)
    template = _template_report(country1, country2, result, attrs1, attrs2, flags)

    # Try LLM narrative enhancement
    try:
        from core.llm import get_llm_client
        client = get_llm_client()
        explanation = _llm_narrative(client, template, country1, country2)
        logger.info("reasoning: LLM narrative generated")
    except Exception as e:
        logger.info("reasoning: Ollama unavailable (%s) — using template report", e)
        explanation = template

    logger.info(
        "Reasoning done for (%s, %s): MDCS=%.4f tier=%s",
        country1, country2,
        result.get("mdcs", 0.0),
        _convergence_tier(result.get("mdcs", 0.0)),
    )

    return {
        "explanation":   explanation,
        "current_agent": "reasoning_done",
    }

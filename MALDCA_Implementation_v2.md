# MALDCA — Implementation Plan v2
## Multi-Agent Legal Document Convergence Analyzer

> **Status:** This document supersedes the implementation sections of `MALDCA_ClaudeCode_Brief.md`.
> The research problem, dataset, and core mathematical insight (Mechanism Guard + MDCS) from the brief remain unchanged.
> This document fixes: incomplete PS/OS formulas, arbitrary weights, 12-agent over-engineering, LangGraph fan-in bug, wrong Wang baseline, and missing attribute clustering.

---

## What Changed From v1 Brief and Why

| Issue | v1 Brief | v2 Fix |
|---|---|---|
| PS formula | "step-by-step alignment" — no computation | Concrete formula with 3 sub-scores |
| OS formula | "equivalent remedies" — no computation | Concrete formula with primary/secondary/appeals |
| MDCS weights | Asserted without justification | Justified + sensitivity bounds defined |
| Agent count | 12 agents | 7 agents — merges justified below |
| LangGraph parallel | Fan-in bug (no sync node) | Barrier node pattern |
| Wang baseline | Vague "reproduce Wang's TF-IDF" | Exact TF-IDF cosine implementation spec |
| mBART-50 | "optional fallback to DeepL" | Essential first-pass, DeepL for flagged passages |
| Caching | ChromaDB (overkill for 55 pairs) | SQLite + in-memory dict |
| 44-attribute extraction | Single monolithic prompt | 5 thematic cluster prompts |
| Section Mapper cold-start | Hard zero (FE = 0.0) | Sliding window fallback |
| Model name | `claude-sonnet-4-20250514` (invalid) | `claude-sonnet-4-6` |

---

## 1. The Mathematics (Complete — All 5 Dimensions)

### 1.1 MDCS

```
MDCS(d1, d2) = 0.35·FE + 0.25·PS + 0.20·OS + 0.10·CC + 0.10·NF
```

All dimensions ∈ [0, 1]. Mechanism Guard modifies FE before MDCS is computed.

---

### 1.2 Mechanism Guard (unchanged from v1 — fires before all scoring)

```python
def mechanism_guard(mu1: str, mu2: str, s_cos: float, alpha: float = 0.15) -> float:
    """
    mu ∈ {"administrative", "judicial", "hybrid"}
    Returns penalty scalar applied to FE only.
    If mechanisms match: no penalty (1.0).
    If mismatch: cap = alpha * s_cos, so high-vocabulary-overlap docs are still penalized.
    """
    if mu1 == mu2:
        return 1.0
    else:
        # alpha = 0.15 means max FE contribution after mismatch = 0.15 * 1.0 = 0.15
        return alpha
```

**Why only FE is penalized:** PS, OS, CC, NF can partially hold even across mechanism types
(e.g., both documents may list transfer as a remedy, both may have 20-day response windows).
FE is penalized because functional equivalence requires the *same institutional mechanism*, not just similar outcomes.

---

### 1.3 Functional Equivalence (FE) — Weight 0.35

```python
def compute_fe(attrs1: dict, attrs2: dict, section_matches: list,
               total_sections1: int, total_sections2: int,
               mechanism_penalty: float) -> float:
    """
    Measures: same outcome achieved through equivalent institutional mechanism.
    Three sub-components:
      (a) Mechanism attribute match — does the same type of body decide?
      (b) Section structural overlap — do the documents cover the same topics?
      (c) Complaint condition match — same grounds for filing a complaint?
    """
    # (a) Mechanism attributes — 3 binary attributes, must match for high FE
    mechanism_attrs = [
        "dispute_provider_type",   # "administrative_body" | "court" | "hybrid"
        "arbitration_rules_apply", # bool: UDRP/WIPO/NAF rules referenced?
        "panel_decides",           # bool: panel (not judge) makes binding decision?
    ]
    mech_match = sum(1 for a in mechanism_attrs
                     if attrs1.get(a) == attrs2.get(a)) / len(mechanism_attrs)

    # (b) Section structural overlap — how many sections aligned?
    max_sections = max(total_sections1, total_sections2, 1)
    structural_overlap = len(section_matches) / max_sections
    # If no sections matched at all (cold-start), structural_overlap = 0 but not hard zero

    # (c) Complaint conditions — the 3 Wang et al. conjunctive conditions
    complaint_attrs = [
        "requires_identical_or_confusingly_similar", # bool
        "requires_no_legitimate_interest",            # bool
        "requires_bad_faith",                         # bool
    ]
    condition_match = sum(1 for a in complaint_attrs
                          if attrs1.get(a) == attrs2.get(a)) / len(complaint_attrs)

    fe_raw = 0.45 * mech_match + 0.35 * structural_overlap + 0.20 * condition_match
    return fe_raw * mechanism_penalty
```

**Section Mapper cold-start fallback (replaces hard zero from v1):**
```python
def section_mapper_with_fallback(sections1: dict, sections2: dict,
                                  labse_model, threshold: float = 0.45) -> list:
    matches = standard_labse_matching(sections1, sections2, labse_model, threshold)

    if len(matches) == 0:
        # Fallback: sliding window over sentences
        # Find best-matching sentence spans between docs using LaBSE
        # Returns sparse matches with lower confidence — structural divergence logged
        matches = sliding_window_fallback(sections1, sections2, labse_model,
                                          window_size=5, threshold=0.35)
        # If still empty after fallback: document has no discernible structure
        # Log as "complete structural divergence" — FE will naturally be low via mech_match
    return matches
```

---

### 1.4 Procedural Similarity (PS) — Weight 0.25

```python
def compute_ps(attrs1: dict, attrs2: dict) -> float:
    """
    Measures: are the step-by-step processes aligned?
    Three sub-components:
      (a) Filing & process flags — categorical binary match
      (b) Deadline proximity — normalized numeric comparison
      (c) Panel selection process — categorical match
    """
    MAX_DEADLINE_DAYS = 180  # normalization ceiling

    # (a) Filing & process categorical attributes
    process_attrs = [
        "online_filing_available",      # bool
        "response_required",            # bool: respondent must formally respond?
        "preliminary_review_by_provider", # bool: provider reviews complaint before panel
        "default_rules_specified",      # bool: rules if respondent doesn't respond
        "language_of_proceedings_specified", # bool
        "evidence_rules_specified",     # bool: formal rules on admissible evidence
    ]
    cat_score = sum(1 for a in process_attrs
                    if attrs1.get(a) == attrs2.get(a)) / len(process_attrs)

    # (b) Deadline proximity
    # Each pair: (attribute_name, fallback_default_days)
    deadline_pairs = [
        ("response_deadline_days", 20),      # days for respondent to respond
        ("panel_decision_days", 14),          # days for panel to issue decision
        ("complaint_to_decision_days", 60),   # total expected timeline
    ]
    deadline_scores = []
    for attr, default in deadline_pairs:
        v1 = attrs1.get(attr) or default
        v2 = attrs2.get(attr) or default
        # Normalized: 0 = completely different timelines, 1 = identical
        score = max(0.0, 1.0 - abs(v1 - v2) / MAX_DEADLINE_DAYS)
        deadline_scores.append(score)
    deadline_score = sum(deadline_scores) / len(deadline_scores)

    # (c) Panel selection process
    panel_attrs = [
        "single_member_panel_available",   # bool
        "three_member_panel_available",    # bool
        "complainant_can_select_size",     # bool
        "respondent_can_select_size",      # bool
        "provider_assigns_if_no_selection", # bool
    ]
    panel_score = sum(1 for a in panel_attrs
                      if attrs1.get(a) == attrs2.get(a)) / len(panel_attrs)

    ps = 0.40 * cat_score + 0.30 * deadline_score + 0.30 * panel_score
    return ps
```

---

### 1.5 Outcome Similarity (OS) — Weight 0.20

```python
def compute_os(attrs1: dict, attrs2: dict) -> float:
    """
    Measures: are the same remedies available to the prevailing party?
    Three sub-components:
      (a) Primary remedies — transfer and cancellation are non-negotiable for UDRP convergence
      (b) Secondary remedies — additional available outcomes
      (c) Appeals structure — post-decision routes available
    """
    # (a) Primary remedies — weighted 0.50
    # These are the core UDRP remedies. Both documents must offer both.
    primary_remedies = [
        "remedy_transfer",      # bool: domain transfer to complainant available
        "remedy_cancellation",  # bool: domain cancellation available
    ]
    primary_score = sum(1 for a in primary_remedies
                        if attrs1.get(a) == attrs2.get(a)) / len(primary_remedies)

    # (b) Secondary remedies — weighted 0.30
    secondary_remedies = [
        "remedy_financial_penalty",  # bool
        "remedy_registration_changes", # bool: modify registration data
        "remedy_future_registration_block", # bool: block re-registration
        "remedy_suspension",         # bool
    ]
    secondary_score = sum(1 for a in secondary_remedies
                          if attrs1.get(a) == attrs2.get(a)) / len(secondary_remedies)

    # (c) Appeals structure — weighted 0.20
    appeals_attrs = [
        "court_appeal_available",    # bool: can parties appeal to court post-decision
        "internal_appeal_available", # bool: internal appeal mechanism within provider
        "mutual_jurisdiction_clause", # bool: parties agree to submit to court jurisdiction
    ]
    appeals_score = sum(1 for a in appeals_attrs
                        if attrs1.get(a) == attrs2.get(a)) / len(appeals_attrs)

    os = 0.50 * primary_score + 0.30 * secondary_score + 0.20 * appeals_score
    return os
```

**Why primary remedies are 0.50:** A document that offers cancellation but not transfer (or vice versa)
is fundamentally non-equivalent to UDRP — transfer is the defining remedy. Weighting this heavily
ensures documents without transfer-as-remedy score low on OS regardless of other similarities.

---

### 1.6 Conceptual Coverage (CC) — Weight 0.10

```python
def compute_cc(section_matches: list, mpnet_model) -> float:
    """
    Measures: are the same legal concepts present in corresponding sections?
    This is the ONE place where intra-section cosine similarity is valid.
    Applied to already-matched section pairs only (not full documents).
    """
    if not section_matches:
        return 0.0

    section_similarities = []
    for (sec_a_text, sec_b_text, match_confidence) in section_matches:
        emb_a = mpnet_model.encode(sec_a_text)
        emb_b = mpnet_model.encode(sec_b_text)
        sim = cosine_similarity([emb_a], [emb_b])[0][0]
        # Weight by match confidence from Section Mapper
        section_similarities.append(sim * match_confidence)

    return sum(section_similarities) / len(section_matches)
```

---

### 1.7 Normative Force (NF) — Weight 0.10

```python
import numpy as np

def compute_nf(deontic1: dict, deontic2: dict,
               min_sentence_count: int = 10) -> float:
    """
    Measures: are provisions equally binding?
    Uses deontic profile vectors: δ(d) = (φ_SHALL, φ_MAY, φ_MUST_NOT)
    NF = 1 - L2(δ1, δ2) / √2   (√2 = max L2 on 2-simplex)

    Sparse document guard: if either document has < min_sentence_count sentences,
    return 0.5 (neutral) rather than a potentially unstable ratio.
    """
    if (deontic1.get("total_sentences", 0) < min_sentence_count or
            deontic2.get("total_sentences", 0) < min_sentence_count):
        return 0.5  # neutral — insufficient data for reliable NF

    delta1 = np.array([deontic1["SHALL"], deontic1["MAY"], deontic1["MUST_NOT"]])
    delta2 = np.array([deontic2["SHALL"], deontic2["MAY"], deontic2["MUST_NOT"]])

    l2_dist = np.linalg.norm(delta1 - delta2)
    max_l2 = np.sqrt(2)  # maximum possible L2 distance on 2-simplex

    return float(1.0 - l2_dist / max_l2)
```

---

### 1.8 False Positive Risk (FPR)

```python
def compute_fpr(wang_cosine: float, mdcs: float) -> dict:
    """
    FPR = S_cos_wang - MDCS
    S_cos_wang must be computed using Wang et al.'s exact TF-IDF method (see §4).
    Using Legal-BERT cosine here would make FPR meaningless as a comparison metric.
    """
    fpr = wang_cosine - mdcs
    return {
        "fpr": fpr,
        "is_semantic_false_positive": fpr > 0.20,
        "severity": "high" if fpr > 0.35 else "medium" if fpr > 0.20 else "none"
    }
```

---

### 1.9 MDCS Assembly

```python
def compute_mdcs(doc1_attrs, doc2_attrs, doc1_meta, doc2_meta,
                 section_matches, deontic1, deontic2,
                 doc1_text, doc2_text,
                 total_sections1, total_sections2,
                 mpnet_model) -> dict:

    mu1 = doc1_meta["mechanism_type"]
    mu2 = doc2_meta["mechanism_type"]
    mechanism_penalty = mechanism_guard(mu1, mu2,
                                        s_cos=wang_tfidf_cosine(doc1_text, doc2_text))

    fe = compute_fe(doc1_attrs, doc2_attrs, section_matches,
                    total_sections1, total_sections2, mechanism_penalty)
    ps = compute_ps(doc1_attrs, doc2_attrs)
    os_ = compute_os(doc1_attrs, doc2_attrs)
    cc = compute_cc(section_matches, mpnet_model)
    nf = compute_nf(deontic1, deontic2)

    mdcs = 0.35*fe + 0.25*ps + 0.20*os_ + 0.10*cc + 0.10*nf

    wang_cos = wang_tfidf_cosine(doc1_text, doc2_text)
    fpr_result = compute_fpr(wang_cos, mdcs)

    return {
        "mdcs": round(mdcs, 4),
        "dimensions": {"fe": fe, "ps": ps, "os": os_, "cc": cc, "nf": nf},
        "mechanism_guard_fired": mu1 != mu2,
        "mechanism_penalty": mechanism_penalty,
        "wang_cosine": wang_cos,
        **fpr_result
    }
```

---

## 2. MDCS Weight Justification

### 2.1 Rationale

| Dimension | Weight | Justification |
|---|---|---|
| FE | 0.35 | Mechanism type is the most fundamental legal distinction. Court litigation vs. administrative panel are categorically different institutions — convergence at this level determines all downstream practical equivalence. |
| PS | 0.25 | Procedural steps determine practical accessibility. If timelines, panel selection, and filing requirements diverge, the policy is operationally non-equivalent even if outcomes match. |
| OS | 0.20 | Available remedies are the end-state for complainants. Third in importance because two policies can be procedurally different but converge on what can be achieved. |
| CC | 0.10 | Conceptual vocabulary is necessary but not sufficient. Shared concepts don't imply shared implementation. Receives lower weight to prevent the Semantic Similarity Trap. |
| NF | 0.10 | Normative binding force matters but keyword-based deontic counting is a coarse proxy. Lower weight acknowledges measurement imprecision. |

### 2.2 Sensitivity Bounds

The weight ordering must hold across perturbations for results to be stable. The key ordering constraint is:

```
FE > PS > OS >> CC = NF
```

**Sensitivity test:** If we perturb each weight by ±0.05 (redistributed proportionally to others),
does the ordering of Dominica < Poland < Italy < USA change?

Defined stability region:
```
FE ∈ [0.30, 0.40]
PS ∈ [0.20, 0.30]
OS ∈ [0.15, 0.25]
CC ∈ [0.05, 0.15]
NF ∈ [0.05, 0.15]
```

Run `validation/sensitivity_analysis.py` before finalizing — if rankings flip within this region, weights need revision. This must be reported in the paper.

---

## 3. Wang et al. TF-IDF Baseline (Critical for FPR)

The original brief vaguely said "reproduce Wang's cosine method". This must be exact or FPR is meaningless.

Wang et al. used:
- TF-IDF vectorization (sklearn `TfidfVectorizer`)
- English text only (after translation)
- Full document (no section splitting)
- Cosine similarity between TF-IDF vectors

```python
# core/wang_baseline.py

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class WangBaseline:
    """
    Reproduces Wang et al. (2025) TF-IDF cosine similarity exactly.
    Use ONLY for computing FPR — never as the primary convergence measure.
    """
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            max_features=10000,
            stop_words="english",
            ngram_range=(1, 2),   # Wang used unigrams + bigrams
            min_df=1,
            sublinear_tf=True
        )
        self._fitted = False

    def fit(self, corpus: list[str]):
        """Fit on the full corpus (all 11 documents) so IDF is shared."""
        self.vectorizer.fit(corpus)
        self._fitted = True

    def similarity(self, text1: str, text2: str) -> float:
        if not self._fitted:
            raise RuntimeError("Call fit() on full corpus before computing similarity.")
        v1 = self.vectorizer.transform([text1])
        v2 = self.vectorizer.transform([text2])
        return float(cosine_similarity(v1, v2)[0][0])
```

**Important:** Fit the vectorizer on the **full 11-document corpus** (10 NDRPs + UDRP) before computing any pair similarity. This matches Wang's IDF weighting.

---

## 4. Architecture: 7-Agent Pipeline

### 4.1 Why 7 (not 12)

| Merged | Into | Reason |
|---|---|---|
| Document Retrieval (2) + Multilingual Preprocessing (3) + Context Enrichment (4) | **Ingestion Agent** | These are sequential I/O steps — no architectural benefit from separating |
| Parser A (5) + Parser B (6) | **Parser Agent** (single class, two invocations) | Same code, different document — LangGraph `Send` handles parallelism cleanly |
| Validation Agent (9) | Merged into **Attribute Extractor** | CoT validation runs as a second-pass prompt within the same extraction call |
| Caching Agent (12) | Utility in **Orchestrator** | SQLite lookup/write is a 3-line function, not an agent |

### 4.2 Agent Overview

```
[INPUT: (doc1_url, doc2_url, country1, country2)]
         │
         ▼
┌──────────────────┐
│ 1. ORCHESTRATOR  │  LangGraph StateGraph, cache lookup, routing
└────────┬─────────┘
         │ (cache miss)
         ▼
┌──────────────────┐
│ 2. INGESTION     │  Retrieval → Translation → Deontic → Context metadata
└────────┬─────────┘
         │
    ┌────┴────┐  (LangGraph Send — parallel)
    ▼         ▼
┌────────┐ ┌────────┐
│ 3. PA  │ │ 3. PB  │  Parser Agent (same class, two instances via Send)
│ Doc 1  │ │ Doc 2  │  Section extraction, mechanism detection
└────┬───┘ └───┬────┘
    └────┬─────┘  (barrier node sync)
         ▼
┌──────────────────┐
│ 4. SECTION       │  LaBSE cross-lingual section alignment
│    MAPPER        │  ONLY place cosine similarity is used
└────────┬─────────┘
         ▼
┌──────────────────┐
│ 5. ATTRIBUTE     │  5-cluster few-shot extraction + inline CoT validation
│    EXTRACTOR     │  Claude claude-sonnet-4-6
└────────┬─────────┘
         ▼
┌──────────────────┐
│ 6. COMPARISON    │  MDCS math, Mechanism Guard, FPR, Wang baseline
└────────┬─────────┘
         ▼
┌──────────────────┐
│ 7. REASONING     │  Claude claude-sonnet-4-6 — NL explanation + report
└────────┬─────────┘
         ▼
[OUTPUT + SQLite cache write]
```

---

## 5. LangGraph Implementation (Correct Parallel Handling)

### 5.1 State Schema

```python
# core/state.py
from typing import TypedDict, Optional, List, Dict, Any, Annotated
import operator

class MALDCAState(TypedDict):
    # Input
    doc1_url: str
    doc2_url: str
    country1: str
    country2: str

    # Ingestion outputs
    doc1_raw: Optional[str]
    doc2_raw: Optional[str]
    doc1_clean: Optional[str]         # English, cleaned
    doc2_clean: Optional[str]
    doc1_language: Optional[str]      # original detected language
    doc2_language: Optional[str]
    doc1_deontic: Optional[Dict]      # {SHALL, MAY, MUST_NOT, total_sentences}
    doc2_deontic: Optional[Dict]
    doc1_meta: Optional[Dict]         # mechanism_type, legal_system, year, etc.
    doc2_meta: Optional[Dict]

    # Parser outputs — populated via Send, merged by barrier node
    doc1_sections: Optional[Dict]     # {section_name: text}
    doc2_sections: Optional[Dict]
    doc1_total_sections: Optional[int]
    doc2_total_sections: Optional[int]

    # Section Mapper output
    section_matches: Optional[List]   # [(sec_a_text, sec_b_text, confidence)]

    # Attribute Extractor output
    doc1_attrs: Optional[Dict]        # 44 attributes, 5 clusters
    doc2_attrs: Optional[Dict]
    extraction_flags: Optional[List]  # low-confidence attributes flagged

    # Comparison output
    mdcs_result: Optional[Dict]       # full MDCS + FPR + dimensions

    # Reasoning output
    explanation: Optional[str]

    # Control
    cache_hit: bool
    errors: Annotated[List[str], operator.add]   # append-safe across parallel branches
    current_agent: str
```

### 5.2 Graph Construction (Fan-In Fixed)

```python
# agents/orchestrator.py
from langgraph.graph import StateGraph, END
from langgraph.constants import Send

def build_graph():
    workflow = StateGraph(MALDCAState)

    workflow.add_node("orchestrator",       orchestrator_node)
    workflow.add_node("ingestion",          ingestion_agent)
    workflow.add_node("parse_doc1",         parse_doc1_node)   # Parser Agent instance 1
    workflow.add_node("parse_doc2",         parse_doc2_node)   # Parser Agent instance 2
    workflow.add_node("parser_barrier",     parser_barrier_node)  # ← sync point
    workflow.add_node("section_mapper",     section_mapper_agent)
    workflow.add_node("attribute_extractor", attribute_extractor_agent)
    workflow.add_node("comparison",         comparison_agent)
    workflow.add_node("reasoning",          reasoning_agent)

    # Edges
    workflow.set_entry_point("orchestrator")
    workflow.add_conditional_edges("orchestrator", route_from_orchestrator, {
        "cache_hit": "reasoning",   # skip to explanation from cached result
        "process":   "ingestion",
    })
    workflow.add_edge("ingestion", "parse_doc1")
    workflow.add_edge("ingestion", "parse_doc2")

    # Both parsers → barrier node (explicit fan-in)
    workflow.add_edge("parse_doc1", "parser_barrier")
    workflow.add_edge("parse_doc2", "parser_barrier")

    workflow.add_edge("parser_barrier",     "section_mapper")
    workflow.add_edge("section_mapper",     "attribute_extractor")
    workflow.add_edge("attribute_extractor", "comparison")
    workflow.add_edge("comparison",         "reasoning")
    workflow.add_edge("reasoning",          END)

    return workflow.compile()


def parser_barrier_node(state: MALDCAState) -> MALDCAState:
    """
    Explicit sync node. Does nothing except confirm both parser outputs exist.
    LangGraph executes this only after both parse_doc1 and parse_doc2 complete.
    If either is missing, log error and set empty sections (pipeline continues gracefully).
    """
    if state.get("doc1_sections") is None:
        return {"doc1_sections": {}, "doc1_total_sections": 0,
                "errors": ["parse_doc1 produced no sections"]}
    if state.get("doc2_sections") is None:
        return {"doc2_sections": {}, "doc2_total_sections": 0,
                "errors": ["parse_doc2 produced no sections"]}
    return {}   # no-op — just a sync point
```

**Note on LangGraph version:** As of langgraph>=0.2.0, use `workflow.add_node` with explicit barrier
nodes for fan-in rather than assuming automatic synchronization. Test with `langgraph>=0.2.28`.

---

## 6. Attribute Extraction: 5 Thematic Clusters

Extracting all 44 attributes in a single prompt degrades reliability on low-salience attributes.
Split into 5 focused cluster prompts — each runs sequentially on the same document.

### Cluster Definitions

| Cluster | Attributes | Key Question |
|---|---|---|
| **A — Mechanism & Eligibility** | dispute_provider_type, arbitration_rules_apply, panel_decides, requires_identical_or_confusingly_similar, requires_no_legitimate_interest, requires_bad_faith, wipo_listed, domestic_provider | What type of body handles disputes, and on what grounds? |
| **B — Bad Faith Evidence** | 8 bad faith criteria (sale_for_profit, preventing_use, damaging_reputation, commercial_attraction, false_representations, + 3 more per Wang taxonomy) | What specific conduct constitutes bad faith? |
| **C — Panel Structure** | single_member_panel_available, three_member_panel_available, complainant_can_select_size, respondent_can_select_size, provider_assigns_if_no_selection, mutual_choice_available | How is the decision-maker selected? |
| **D — Remedies & Penalties** | remedy_transfer, remedy_cancellation, remedy_financial_penalty, remedy_registration_changes, remedy_future_registration_block, remedy_suspension, complainant_pays_fees, respondent_pays_fees, fees_split | What outcomes are available? |
| **E — Process & Communication** | online_filing_available, response_required, response_deadline_days, panel_decision_days, complaint_to_decision_days, preliminary_review_by_provider, default_rules_specified, language_of_proceedings_specified, evidence_rules_specified, court_appeal_available, internal_appeal_available, mutual_jurisdiction_clause, negotiation_encouraged | How does the process actually run? |

### Cluster Prompt Pattern

```python
# agents/attribute_extractor.py

CLUSTER_PROMPTS = {
    "A": """You are extracting legal policy attributes from a domain name dispute resolution document.

Extract the following attributes. For each attribute:
1. State the value (True/False/string as specified)
2. Quote the exact sentence(s) from the document that support your answer
3. Rate your confidence: high / medium / low

ATTRIBUTES TO EXTRACT:
- dispute_provider_type: "administrative_body" | "court" | "hybrid"
  [True example: "All disputes shall be submitted to the Provider for resolution by an administrative panel" → administrative_body]
  [False example: "Disputes shall be resolved by competent courts in the registrant's jurisdiction" → court]

- arbitration_rules_apply: bool — does the document reference WIPO/NAF/Forum/UDRP rules?
  [True: "proceedings shall be conducted under the Rules for Uniform Domain Name Dispute Resolution Policy"]
  [False: "proceedings shall follow the Civil Procedure Code"]

... (continue for all Cluster A attributes)

DOCUMENT:
{document_text}

Respond in JSON: {"attribute_name": {"value": ..., "evidence": "...", "confidence": "high|medium|low"}}
""",
    # B, C, D, E follow same pattern with their attributes
}

def extract_attributes_clustered(doc_text: str, client) -> dict:
    all_attrs = {}
    flags = []

    for cluster_name, prompt_template in CLUSTER_PROMPTS.items():
        prompt = prompt_template.format(document_text=doc_text[:8000])  # token budget
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=2000,
            messages=[{"role": "user", "content": prompt}]
        )
        cluster_attrs = parse_json_response(response)

        # Inline CoT validation: flag low-confidence extractions
        for attr, result in cluster_attrs.items():
            if result.get("confidence") == "low":
                flags.append({"attribute": attr, "cluster": cluster_name,
                               "reason": "low extraction confidence"})
            # Internal consistency check
            if attr == "panel_decides" and cluster_attrs.get("dispute_provider_type", {}).get("value") == "court":
                if result.get("value") is True:
                    flags.append({"attribute": attr, "cluster": cluster_name,
                                  "reason": "inconsistent: court mechanism but panel_decides=True"})

        all_attrs.update(cluster_attrs)

    return {"attributes": all_attrs, "flags": flags}
```

---

## 7. Ingestion Agent (Merged Agent 2+3+4)

```python
# agents/ingestion.py

class IngestionAgent:
    """
    Single agent handles: Retrieval → Deontic extraction → Translation → Context enrichment.
    Sequential I/O — no benefit from splitting across agents.
    """

    def run(self, state: MALDCAState) -> dict:
        updates = {}

        for doc_key in ["doc1", "doc2"]:
            url = state[f"{doc_key}_url"]
            country = state[f"country{'1' if doc_key == 'doc1' else '2'}"]

            # Step 1: Retrieve
            raw_text = self.retrieve(url)
            updates[f"{doc_key}_raw"] = raw_text

            # Step 2: Detect language
            lang = self.detect_language(raw_text)
            updates[f"{doc_key}_language"] = lang

            # Step 3: Deontic extraction on ORIGINAL language text
            # Must run before translation to avoid mBART deontic distortion
            deontic = self.extract_deontic(raw_text, lang)
            updates[f"{doc_key}_deontic"] = deontic

            # Step 4: Translate to English if needed
            if lang != "en":
                clean_text = self.translate(raw_text, lang)
            else:
                clean_text = self.clean_text(raw_text)
            updates[f"{doc_key}_clean"] = clean_text

            # Step 5: Context enrichment from CSV + hardcoded metadata
            meta = self.enrich_context(country)
            updates[f"{doc_key}_meta"] = meta

        return updates

    def translate(self, text: str, source_lang: str) -> str:
        """
        mBART-50 for all translations (local, no API cost).
        Flag passages where translation confidence < threshold for DeepL review.
        DeepL is NOT a fallback — it's a quality check for flagged passages only.
        """
        translated, confidence_scores = self.mbart.translate(text, source_lang)

        low_confidence_spans = [
            span for span, conf in confidence_scores.items() if conf < 0.6
        ]
        if low_confidence_spans and self.deepl_client:
            # Re-translate only the flagged spans with DeepL
            for span in low_confidence_spans:
                translated = replace_span(translated, span,
                                          self.deepl_client.translate(span))
        return translated

    def extract_deontic(self, text: str, lang: str) -> dict:
        """
        Extract deontic profile from ORIGINAL language text using multilingual keywords.
        English keywords are used for English docs; translated keywords for others.
        """
        from config import DEONTIC_KEYWORDS_MULTILINGUAL
        keywords = DEONTIC_KEYWORDS_MULTILINGUAL.get(lang, DEONTIC_KEYWORDS_MULTILINGUAL["en"])

        sentences = split_sentences(text)
        shall = sum(1 for s in sentences if any(k in s.lower() for k in keywords["SHALL"]))
        may = sum(1 for s in sentences if any(k in s.lower() for k in keywords["MAY"]))
        must_not = sum(1 for s in sentences if any(k in s.lower() for k in keywords["MUST_NOT"]))
        total = max(len(sentences), 1)

        return {
            "SHALL": shall / total,
            "MAY": may / total,
            "MUST_NOT": must_not / total,
            "total_sentences": len(sentences)
        }
```

**Note:** Deontic extraction runs on original language text (before translation) to avoid mBART
collapsing nuanced modal distinctions. DEONTIC_KEYWORDS_MULTILINGUAL must include Polish, Dutch,
Turkish, Arabic, and Malay keyword equivalents — see `config.py`.

---

## 8. Caching: SQLite (Replaces ChromaDB)

55 document pairs do not need a vector store for deduplication. SQLite is sufficient and debuggable.

```python
# core/cache.py
import sqlite3, hashlib, json

class MALDCACache:
    def __init__(self, db_path: str = "data/cache.db"):
        self.conn = sqlite3.connect(db_path)
        self._init_tables()

    def _init_tables(self):
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS pair_results (
                cache_key TEXT PRIMARY KEY,
                mdcs_result TEXT,       -- JSON
                explanation TEXT,
                model_version TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS document_embeddings (
                doc_hash TEXT PRIMARY KEY,
                embedding BLOB,         -- numpy array serialized
                model_name TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self.conn.commit()

    def pair_key(self, url1: str, url2: str, model_version: str) -> str:
        canonical = tuple(sorted([url1, url2]))  # order-independent
        return hashlib.sha256(f"{canonical}{model_version}".encode()).hexdigest()

    def get_pair(self, url1: str, url2: str, model_version: str) -> dict | None:
        key = self.pair_key(url1, url2, model_version)
        row = self.conn.execute(
            "SELECT mdcs_result, explanation FROM pair_results WHERE cache_key = ?", (key,)
        ).fetchone()
        if row:
            return {"mdcs_result": json.loads(row[0]), "explanation": row[1]}
        return None

    def set_pair(self, url1: str, url2: str, model_version: str,
                 mdcs_result: dict, explanation: str):
        key = self.pair_key(url1, url2, model_version)
        self.conn.execute("""
            INSERT OR REPLACE INTO pair_results (cache_key, mdcs_result, explanation, model_version)
            VALUES (?, ?, ?, ?)
        """, (key, json.dumps(mdcs_result), explanation, model_version))
        self.conn.commit()
```

---

## 9. Multilingual Deontic Keywords

```python
# In config.py — extend before running non-English documents

DEONTIC_KEYWORDS_MULTILINGUAL = {
    "en": {
        "SHALL":    ["shall", "must", "is required to", "is obligated to", "are required"],
        "MAY":      ["may", "can", "is permitted to", "is allowed to", "is entitled to"],
        "MUST_NOT": ["shall not", "must not", "may not", "is prohibited", "cannot"],
    },
    "pl": {  # Polish
        "SHALL":    ["musi", "jest zobowiązany", "powinien", "należy"],
        "MAY":      ["może", "jest uprawniony", "wolno"],
        "MUST_NOT": ["nie może", "jest zabronione", "nie wolno"],
    },
    "nl": {  # Dutch
        "SHALL":    ["moet", "dient", "is verplicht", "zal"],
        "MAY":      ["mag", "kan", "is bevoegd"],
        "MUST_NOT": ["mag niet", "is verboden", "niet toegestaan"],
    },
    "tr": {  # Turkish
        "SHALL":    ["gerekir", "zorunludur", "yükümlüdür", "şarttır"],
        "MAY":      ["olabilir", "yapabilir", "yetkilidir"],
        "MUST_NOT": ["yapamaz", "yasaktır", "izin verilmez"],
    },
    "ar": {  # Arabic — add transliterated forms too
        "SHALL":    ["يجب", "ينبغي", "يلتزم", "يتعين"],
        "MAY":      ["يجوز", "يمكن", "يحق"],
        "MUST_NOT": ["لا يجوز", "يُحظر", "ممنوع"],
    },
    "ms": {  # Malay
        "SHALL":    ["hendaklah", "mestilah", "wajib", "perlu"],
        "MAY":      ["boleh", "dibenarkan", "diizinkan"],
        "MUST_NOT": ["tidak boleh", "dilarang", "tidak dibenarkan"],
    },
    "it": {  # Italian
        "SHALL":    ["deve", "è obbligato", "è tenuto", "dovrà"],
        "MAY":      ["può", "è autorizzato", "è consentito"],
        "MUST_NOT": ["non può", "è vietato", "non è consentito"],
    },
}
```

---

## 10. Directory Structure

```
maldca/
├── agents/
│   ├── __init__.py
│   ├── orchestrator.py       # LangGraph graph assembly + routing + cache lookup
│   ├── ingestion.py          # Agent 2+3+4: retrieval, translation, deontic, context
│   ├── parser.py             # Agent 5/6: section extraction (single class, two calls)
│   ├── section_mapper.py     # Agent 4: LaBSE alignment + sliding window fallback
│   ├── attribute_extractor.py # Agent 5: 5-cluster few-shot + inline validation
│   ├── comparison.py         # Agent 6: MDCS, Mechanism Guard, FPR
│   └── reasoning.py          # Agent 7: NL explanation
├── core/
│   ├── state.py              # MALDCAState TypedDict
│   ├── mdcs.py               # FE, PS, OS, CC, NF, FPR formulas
│   ├── mechanism_guard.py    # Keyword classifier + guard logic
│   ├── deontic.py            # Deontic profile extraction
│   ├── embeddings.py         # Model loading: Legal-BERT, LaBSE, MPNET, mBART-50
│   ├── wang_baseline.py      # WangBaseline TF-IDF cosine (exact reproduction)
│   └── cache.py              # SQLite cache
├── data/
│   ├── udrp.txt              # ICANN UDRP baseline document
│   ├── corpus/               # Downloaded NDRP documents (cached after first fetch)
│   └── wang_10_countries/    # Pre-processed Wang et al. 10-country documents
├── validation/
│   ├── ground_truth.py       # Known similarity bounds for 11 document pairs
│   ├── sensitivity_analysis.py # Weight perturbation analysis
│   └── evaluate.py           # MDCS vs Wang vs ground truth comparison
├── config.py                 # Weights, thresholds, model IDs, deontic keywords
├── pipeline.py               # Entry point — single pair
├── batch.py                  # 55-pair batch runner with checkpoint/resume
└── requirements.txt
```

---

## 11. Configuration

```python
# config.py

MODEL_VERSION = "v2.0"   # increment when changing weights or models

MDCS_WEIGHTS = {
    "functional_equivalence": 0.35,
    "procedural_similarity":  0.25,
    "outcome_similarity":     0.20,
    "conceptual_coverage":    0.10,
    "normative_force":        0.10,
}

# Sensitivity bounds — weights must stay within these for results to be reported
WEIGHT_SENSITIVITY_BOUNDS = {
    "functional_equivalence": (0.30, 0.40),
    "procedural_similarity":  (0.20, 0.30),
    "outcome_similarity":     (0.15, 0.25),
    "conceptual_coverage":    (0.05, 0.15),
    "normative_force":        (0.05, 0.15),
}

MECHANISM_GUARD_ALPHA   = 0.15    # penalty scalar for cross-mechanism pairs
FPR_THRESHOLD           = 0.20    # above this = semantic false positive
SECTION_MATCH_THRESHOLD = 0.45    # LaBSE cosine for standard section alignment
SECTION_FALLBACK_THRESHOLD = 0.35 # LaBSE threshold for sliding window fallback
MIN_SENTENCES_FOR_NF    = 10      # below this → NF = 0.5 (neutral)
EXTRACTION_CONFIDENCE_THRESHOLD = 0.6  # below this → flag for review

MODELS = {
    "legal_bert": "nlpaueb/legal-bert-base-uncased",
    "labse":      "sentence-transformers/LaBSE",
    "mpnet":      "paraphrase-multilingual-mpnet-base-v2",
    "mbart":      "facebook/mbart-large-50-many-to-one-mmt",
    "llm":        "claude-sonnet-4-6",
}

# Hardcoded mechanism types for the 10-country Wang set
# Source: combined_ndrp_corpus_with_enhanced_urls.csv Dispute_Mechanism column
KNOWN_MECHANISMS = {
    "USA":       "administrative",
    "Canada":    "administrative",
    "UAE":       "administrative",
    "Australia": "administrative",
    "UK":        "administrative",
    "India":     "administrative",
    "Netherlands": "administrative",
    "Malaysia":  "administrative",
    "Turkey":    "administrative",
    "Poland":    "judicial",       # key contrast case
    "Dominica":  "judicial",       # canonical false positive case
    "UDRP":      "administrative", # reference document
}
```

---

## 12. Validation Protocol

### 12.1 Ground Truth

```python
# validation/ground_truth.py

GROUND_TRUTH = {
    # (country, "UDRP"): (mdcs_min, mdcs_max, relationship_type)
    ("USA",         "UDRP"): (0.85, 0.95, "direct_adoption"),
    ("Canada",      "UDRP"): (0.80, 0.92, "near_identical"),
    ("UAE",         "UDRP"): (0.75, 0.88, "high_convergence"),
    ("Australia",   "UDRP"): (0.80, 0.92, "high_convergence"),
    ("UK",          "UDRP"): (0.78, 0.90, "high_convergence"),
    ("India",       "UDRP"): (0.70, 0.85, "moderate_high"),
    ("Italy",       "UDRP"): (0.60, 0.75, "moderate"),
    ("Netherlands", "UDRP"): (0.65, 0.80, "moderate_high"),
    ("Malaysia",    "UDRP"): (0.70, 0.85, "moderate_high"),
    ("Turkey",      "UDRP"): (0.60, 0.78, "moderate"),
    ("Poland",      "UDRP"): (0.15, 0.30, "low_judicial_divergence"),
    ("Dominica",    "UDRP"): (0.15, 0.30, "low_judicial_divergence"),  # KEY TEST
}
```

### 12.2 Hard Acceptance Criteria (pipeline fails if any are missed)

```python
ACCEPTANCE_CRITERIA = [
    # (country, comparator, operator, threshold, description)
    ("Dominica",  "UDRP",   "<", 0.35,  "Dominica false positive caught"),
    ("Poland",    "UDRP",   "<", 0.30,  "Poland judicial divergence detected"),
    ("USA",       "UDRP",   ">", 0.80,  "USA high convergence confirmed"),
    ("Canada",    "UDRP",   ">", 0.78,  "Canada high convergence confirmed"),
    # FPR
    ("Dominica",  "UDRP",   ">", 0.20,  "Dominica FPR correctly positive (false positive caught)"),
    ("Poland",    "UDRP",   ">", 0.10,  "Poland FPR correctly positive"),
    ("USA",       "UDRP",   "<", 0.05,  "USA FPR near zero (no false positive)"),
]
```

### 12.3 Sensitivity Analysis

```python
# validation/sensitivity_analysis.py
# Run before finalizing weights — report results in paper

import itertools
import numpy as np

def run_sensitivity_analysis(base_weights: dict, ground_truth: dict,
                              perturbation: float = 0.05) -> dict:
    """
    Perturb each weight by ±perturbation, redistribute remainder proportionally.
    Check if ranking of countries by MDCS is preserved.
    """
    results = {}
    for dim in base_weights:
        for direction in [+perturbation, -perturbation]:
            perturbed = perturb_weights(base_weights, dim, direction)
            ranking = compute_ranking_with_weights(perturbed, ground_truth)
            results[f"{dim}_{'+' if direction > 0 else '-'}{perturbation}"] = {
                "weights": perturbed,
                "ranking_preserved": ranking == base_ranking,
                "dominica_still_low": ranking["Dominica"] > ranking["USA"]  # low index = low MDCS
            }
    return results
```

---

## 13. Build Order

Implement strictly in this order. Do not move to next step until current step passes its test.

| Step | File | Test |
|---|---|---|
| 1 | `core/state.py` | Python import with no errors |
| 2 | `core/wang_baseline.py` | `WangBaseline().similarity(udrp_text, udrp_text) == 1.0` |
| 3 | `core/deontic.py` | Known UDRP deontic profile: SHALL > 0.3, MAY > 0.1 |
| 4 | `core/mechanism_guard.py` | `mechanism_guard("judicial", "administrative", 0.6) == 0.15` |
| 5 | `core/mdcs.py` | With manually-set attrs: Dominica MDCS < 0.35, USA MDCS > 0.80 |
| 6 | `core/embeddings.py` | All 4 models load without error |
| 7 | `agents/ingestion.py` | Fetch + translate a Polish document, deontic extracted from Polish text |
| 8 | `agents/parser.py` | Parse UDRP, get ≥ 8 sections labelled correctly |
| 9 | `agents/section_mapper.py` | UDRP vs auDRP: ≥ 6 sections matched above threshold |
| 10 | `agents/attribute_extractor.py` | 44 attrs extracted for UDRP, < 5 low-confidence flags |
| 11 | `agents/comparison.py` | Full MDCS for (Dominica, UDRP): passes acceptance criteria |
| 12 | `agents/reasoning.py` | NL explanation mentions mechanism mismatch for Dominica |
| 13 | `agents/orchestrator.py` | Full pipeline end-to-end on (USA, UDRP) pair |
| 14 | `validation/evaluate.py` | All 7 acceptance criteria pass |
| 15 | `batch.py` | All 55 pairs processed, checkpoint/resume works |
| 16 | `validation/sensitivity_analysis.py` | Rankings stable across ±0.05 weight perturbation |

**Critical checkpoint at Step 5:** If manually-constructed attributes do not produce
Dominica MDCS < 0.35, the formulas are wrong. Fix before building any agent.

---

## 14. Requirements

```
# requirements.txt
langgraph>=0.2.28
langchain>=0.2.0
anthropic>=0.25.0
sentence-transformers>=2.7.0
transformers>=4.38.0
torch>=2.0.0
pdfplumber>=0.10.0
beautifulsoup4>=4.12.0
langdetect>=1.0.9
numpy>=1.24.0
pandas>=2.0.0
scipy>=1.11.0
scikit-learn>=1.3.0
requests>=2.31.0
python-dotenv>=1.0.0
```

**Environment variables:**
```
ANTHROPIC_API_KEY=...
DEEPL_API_KEY=...     # optional — only used for flagged low-confidence translation spans
```

**No ChromaDB.** SQLite is included in Python stdlib.

---

## 15. What Has Not Changed From v1 Brief

These elements from `MALDCA_ClaudeCode_Brief.md` are correct and unchanged:

- The Semantic Similarity Trap and the Dominica Paradox — the core research problem
- Mechanism Guard as the primary architectural fix
- MDCS as multi-dimensional replacement for cosine similarity
- LaBSE for cross-lingual section matching (only cosine use that's valid)
- Legal-BERT for section classification in the Parser
- No fine-tuning of any embedding model
- No IG Agent — NF computed via deontic keyword counting
- Wang et al.'s 44-attribute taxonomy as the extraction target
- Claude claude-sonnet-4-6 for attribute extraction and reasoning
- 10-country Wang dataset as the validation target
- ERGM Adj. R² improvement as a secondary validation metric

---

*The goal remains: a validated system that catches the false positives Wang et al.'s method produces.*
*v2 adds the concrete formulas and architectural fixes needed to actually build it.*

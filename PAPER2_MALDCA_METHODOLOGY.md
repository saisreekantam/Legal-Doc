# Paper 2: MALDCA Methodology
## Working Title: "MALDCA: A Multi-Agent LangGraph Architecture for Functional Legal Document Convergence Analysis"

**Authors:** Sai Venkat Sreekantam, Ashok, Sasank  
**Target Venue:** Artificial Intelligence & Law | JURIX | ACL Findings | EMNLP Workshop on Legal NLP  
**Status:** System complete — validation and ablation study needed

---

## 1. What This Paper Claims

> A multi-agent LangGraph pipeline that decomposes legal document comparison into specialist tasks (ingestion, parsing, section mapping, attribute extraction, scoring, reasoning) significantly outperforms embedding-cosine similarity on the task of functional legal document convergence analysis — specifically by eliminating mechanism-type false positives that cosine-based systems cannot detect.

This is a **methodology paper**. The NDRP domain is the case study that demonstrates the system. Paper 1 is the domain findings; Paper 2 is the instrument.

---

## 2. The Core Technical Problem Being Solved

### 2.1 Why Cosine Similarity Fails for Legal Documents

Legal documents are **normatively structured**. They define:
- Who must do what, under what conditions, with what consequences
- "The panel **shall** order transfer" (obligatory)
- "The panel **may** order transfer" (discretionary)
- "Court proceedings **shall** apply" vs "Administrative proceedings **shall** apply"

Embedding models (Legal-BERT, MPNET, Sentence-BERT) capture **thematic proximity** — all NDRP documents discuss "dispute," "registrant," "trademark," "bad faith." They cannot capture **functional equivalence** — whether two documents implement the same institutional mechanism.

**Quantified problem (our case study):**
- Dominica DMDRP vs UDRP: Legal-BERT cosine = ~0.612 (Wang classification: "moderate convergence")
- Reality: Dominica has NO administrative proceeding, NO panel, NO three-element test
- Correct functional score: MDCS = 0.393 (limited convergence)
- False Positive Risk (FPR) = 0.219 (above 0.20 threshold → flagged)

### 2.2 The Semantic Similarity Trap (Formal Definition)

**Definition:** The Semantic Similarity Trap occurs when two legal documents achieve high embedding cosine similarity because they share legal vocabulary (domain, registrant, trademark, bad faith, cancellation) while implementing structurally opposite mechanisms. The embedding similarity is driven by thematic co-occurrence in pre-training data, not by functional equivalence.

**Necessary conditions for the trap:**
1. Both documents use the same domain-specific terminology
2. The documents implement different legal mechanisms
3. The embedding model was pre-trained on text where this terminology co-occurs with both mechanisms
4. The comparison method does not include a mechanism-type categorical gate

---

## 3. MALDCA Architecture

### 3.1 System Overview

```
Input: (doc1, doc2, country1, country2)
    ↓
[Orchestrator] — LangGraph StateGraph, cache check, parallel routing
    ↓
[Ingestion Agent] — PDF/text fetch, language detection, Helsinki-NLP translation,
                    deontic profile extraction (original language), context metadata
    ↓              ↓
[Parser A]      [Parser B]  ← parallel LangGraph nodes
    ↓              ↓
[Barrier Node]  — explicit fan-in sync
    ↓
[Section Mapper] — LaBSE cross-lingual embedding, 3-pass alignment,
                   sliding window fallback, structural coverage scoring
    ↓
[Attribute Extractor] — 5-cluster few-shot prompting via Ollama (llama3.1:8b),
                        44 attributes, inline CoT validation, heuristic fallback
    ↓
[Comparison Agent] — MDCS computation, Mechanism Guard, FPR detection
    ↓
[Reasoning Agent] — NL explanation, false positive warning, mechanism mismatch narrative
    ↓
[Cache Write] — SQLite pair cache
    ↓
Output: MDCS score, FPR, 5-dimension breakdown, NL explanation
```

### 3.2 The Multi-Dimensional Convergence Score (MDCS)

```
MDCS(d1, d2) = 0.35·FE + 0.25·PS + 0.20·OS + 0.10·CC + 0.10·NF
```

Subject to Mechanism Guard: if mechanism_type(d1) ≠ mechanism_type(d2), MDCS × 0.85

| Dimension | Weight | What It Measures | Key Attributes |
|---|---|---|---|
| FE — Functional Equivalence | 0.35 | Same institutional mechanism? | dispute_provider_type, panel_decides, arbitration_rules_apply, three_element_conjunctive_test |
| PS — Procedural Similarity | 0.25 | Same step-by-step process? | response_deadline_days, panel_decision_days, single/three_member_panel, filing_method |
| OS — Outcome Similarity | 0.20 | Same remedies available? | remedy_transfer, remedy_cancellation, court_appeal_available, financial_penalty |
| CC — Conceptual Coverage | 0.10 | Same legal concepts present? | bad_faith_factors_enumerated, legitimate_interest_defenses, bona_fide_defense |
| NF — Normative Force | 0.10 | Same binding obligation density? | SHALL/MAY/MUST_NOT ratios (deontic profile) |

### 3.3 Why Each Architectural Decision Was Made

**Decision: LangGraph over LangChain, CrewAI, AutoGen**
LangGraph's StateGraph with typed state enables: parallel parser execution with explicit barrier sync, conditional routing (cache hit → skip to reasoning), Annotated reducers for safe parallel state writes. No other framework handles the fan-in pattern correctly without custom threading.

**Decision: LaBSE for section matching (not Legal-BERT)**
LaBSE is language-agnostic — works on original Polish, Dutch, Italian, Arabic text before translation artifacts distort meaning. Legal-BERT is English-only. Section matching must happen on source language to avoid translation-introduced false negatives. LaBSE cosine similarity is only valid for finding WHICH sections correspond — not for measuring convergence between them.

**Decision: Ollama llama3.1:8b for attribute extraction (not Claude)**
Open-source only constraint. With temperature=0.0, seed=42, num_ctx=8192, format="json", the model produces deterministic JSON-structured output. Heuristic fallback handles Ollama unavailability gracefully. All 55 pairs can be processed without API cost.

**Decision: Helsinki-NLP opus-mt translation (not mBART or DeepL)**
Lightweight (~300MB per language pair) and language-specific. Loaded lazily — only instantiated when source language is detected as non-English. Deontic extraction runs on ORIGINAL language text before translation to avoid modal collapsing.

**Decision: SQLite cache (not ChromaDB or Redis)**
55 document pairs do not require a vector database. SQLite is debuggable, zero-dependency, and sufficient. Cache key = SHA256(sorted(url1, url2) + model_version) — order-independent.

**Decision: Mechanism Guard as categorical gate (not a soft penalty)**
The administrative vs. judicial distinction is categorical, not continuous. A soft penalty degrades gracefully but misses the point: Dominica's court system and UDRP's administrative panel are not "somewhat different" — they are different institutions with different due process requirements, appeal structures, and evidentiary standards. The guard fires first, before any embedding computation, and applies a fixed 0.85 multiplier to the full MDCS.

**Decision: 5-cluster attribute extraction (not single monolithic prompt)**
Extracting all 44 attributes in one prompt causes reliability degradation on low-salience attributes. Cluster A (mechanism core) runs first; its output (dispute_provider_type) feeds directly into the Mechanism Guard before other clusters are even run. This allows early termination or escalation if mechanism type is ambiguous.

---

## 4. Implementation Details

### 4.1 Technology Stack
- Python 3.11
- LangGraph ≥ 0.2.28 (StateGraph, parallel node execution, Annotated reducers)
- sentence-transformers (LaBSE, paraphrase-multilingual-mpnet-base-v2)
- transformers (Legal-BERT for section classification)
- Helsinki-NLP/opus-mt-XX-en (6 language pairs)
- Ollama + llama3.1:8b (local inference, JSON-structured output)
- SQLite (pair cache)
- pdfplumber (PDF extraction)

### 4.2 State Schema
MALDCAState TypedDict with:
- `errors: Annotated[List[str], operator.add]` — safe parallel append
- `current_agent: Annotated[str, lambda a,b: b]` — last-write-wins for parallel parsers
- All intermediate outputs (raw text, clean text, deontic profiles, sections, section_matches, attrs, mdcs_result, explanation)

### 4.3 Current Results (11 countries, 28+ pairs)
MDCS matrix computed. Three-tier landscape detected. Mechanism guard fires 43% of pairs (all cross-mechanism). FPR flags 2 pairs. Full details in Paper 1.

---

## 5. What Needs to Be Done for Paper 2

### 5.1 MUST DO

**[A] Extraction Accuracy Validation (inter-rater agreement)**
This is the single most important missing piece for Paper 2.

Protocol:
1. Select 5 documents: UDRP, USA, Dominica, Poland, Italy
2. Manually annotate these 10 attributes for each:
   - dispute_provider_type
   - three_element_conjunctive_test
   - remedy_transfer
   - remedy_cancellation
   - response_deadline_days
   - panel_decides
   - arbitration_rules_apply
   - requires_bad_faith
   - court_appeal_available
   - bad_faith_factors_enumerated
3. Compare MALDCA extraction vs human annotation
4. Calculate: Precision, Recall, F1 per attribute; macro-average F1 across 10 attributes
5. Target: macro F1 > 0.75 (publishable); F1 > 0.85 (strong paper)

Note: Disagreements are findings — if MALDCA consistently misses certain attributes, document it as a limitation with explanation.

**[B] Ablation Study**
Remove each component and measure impact on Dominica-detection accuracy:

| Ablated Component | Expected Impact |
|---|---|
| No Mechanism Guard | Dominica MDCS jumps from 0.393 to ~0.463 (guard contributes 0.07) |
| FE weight = 0.10 (like CC) | Dominica rankings may become unreliable |
| Replace LaBSE with TF-IDF for section matching | Multilingual docs (Netherlands, Poland) section matching degrades |
| No deontic extraction (NF = 0.5 neutral for all) | Minimal impact (NF only 10% weight) — confirms NF finding |
| Heuristic fallback only (no LLM extraction) | F1 drops significantly on low-salience attributes |
| Single monolithic prompt (no clusters) | CC and OS attribute extraction quality drops |

**[C] Comparison Against Wang Baseline (per pair)**
For every pair in the matrix:
- Wang TF-IDF cosine score (implement core/wang_baseline.py)
- MALDCA MDCS
- FPR = Wang - MDCS
- Flag pairs where |FPR| > 0.20

Show: MALDCA catches N false positives that Wang misses; Wang and MALDCA agree on M true positives.

**[D] Self-Consistency Test**
Run each document against itself: MDCS(USA, USA) should = 1.0.
Run USA vs slightly modified USA (remove one section): score should be < 1.0 but > 0.9.
This validates that the system is internally consistent.

**[E] Sensitivity Analysis**
See Paper 1 Section 5.1[E]. Same analysis serves both papers.

### 5.2 SHOULD DO

**[F] Mechanism Classification Accuracy**
For all 11+1 countries: verify MALDCA's extracted dispute_provider_type matches ground truth in KNOWN_MECHANISMS.
Expected: 100% (hardcoded override in _apply_mechanism_overrides) — but show that without the override, LLM extraction gets 9/12 correctly.

**[G] Processing Time & Cost Analysis**
Per pair:
- Wall time on Mac CPU (current)
- Wall time on GPU server (projected — based on model inference benchmarks)
- Token count per cluster prompt
- Total LLM calls per pair
- Cost at Ollama (free) vs Claude API (estimated)

Compare against Wang's reported manual coding time (~1 hour per document pair for human experts).

**[H] Generalizability Test (Stretch Goal)**
Apply MALDCA pipeline to a different legal document comparison domain — e.g., EU GDPR vs national data protection laws, or WTO dispute resolution vs national trade tribunals.
If it works without code changes (just config.py updates to attributes and section labels), the generalizability claim is valid.

**[I] LangGraph Architecture Diagram**
Formal graph diagram showing nodes, edges, parallel branches, barrier node, conditional routing.
Include state flow — what data exists at each stage.
This goes directly into the paper's methodology section.

---

## 6. Proposed Paper Structure

**Abstract:** State the problem (cosine similarity fails for legal documents due to the Semantic Similarity Trap), the solution (7-agent LangGraph pipeline with mechanism-aware multi-dimensional scoring), the result (F1 > X on attribute extraction; false positive detection rate Y%; FPR correctly flags Dominica/Poland pairs).

1. **Introduction** — Legal document comparison as an NLP problem; why standard similarity fails; the institutional mechanism problem

2. **Related Work** — Legal BERT, LegalNLP, UDRP convergence (Wang et al.), multi-agent LLM systems, LangGraph, deontic logic in NLP

3. **Problem Formulation** — Define the Semantic Similarity Trap formally; define functional convergence vs. textual similarity; define FPR metric

4. **MALDCA Architecture** — 7-agent pipeline; MDCS formula with all 5 dimensions; Mechanism Guard; LangGraph implementation details

5. **Evaluation**
   - 5.1 Attribute Extraction Accuracy (inter-rater F1)
   - 5.2 Ablation Study
   - 5.3 False Positive Detection (vs Wang baseline)
   - 5.4 Self-Consistency
   - 5.5 Sensitivity Analysis

6. **Results** — MDCS matrix (11 countries), three-tier landscape (from Paper 1 — cross-reference), FPR table

7. **Discussion** — What makes multi-agent systems better for this task; limitations; failure modes; when cosine similarity IS appropriate (within matched sections, as CC component)

8. **Conclusion** — Generalizable framework for functional legal document comparison; open-source release

---

## 7. What Makes This Paper Novel

| Claim | Evidence |
|---|---|
| First multi-agent system for legal policy convergence analysis | Literature review confirms no prior multi-agent NDRP/UDRP analysis |
| Mechanism Guard eliminates false positives in document comparison | FPR > 0.20 for Dominica pair; corrected to < 0.20 with guard |
| LaBSE enables cross-lingual section alignment without translation artifacts | Section match quality on Dutch/Polish docs vs English-translated |
| Deontic profile extraction reveals NF uniformity across mechanism types | NF scores 0.89–0.99 across all pairs — finding in itself |
| MDCS weights validated through sensitivity analysis | Rankings stable across ±0.05 perturbation space |
| Open-source, reproducible, Ollama-based (no API dependency) | Code + docs released |

---

## 8. Dependency on Paper 1

Paper 2 **uses** Paper 1's domain findings as the evaluation benchmark:
- "MALDCA correctly detects the three-tier convergence landscape described in [Paper 1]"
- "MALDCA's MDCS scores align with functional analysis of mechanism types documented in [Paper 1]"

Ideal publication order: Paper 1 submitted first or simultaneously. Paper 2 can cite Paper 1 as "companion paper" or "under review."

---

## 9. Open Questions for Paper 2

1. **Poland mechanism classification:** The PLDRP is opt-in commercial arbitration at Polish Chamber of Commerce — NOT a state court. Our current KNOWN_MECHANISMS has it as "judicial" which fires the mechanism guard against administrative systems. Is this classification correct? The PLDRP has no mandatory submission, requires consent, uses Polish law — this is legitimately different from UDRP-admin. But "judicial" is technically wrong. Consider adding a third category: "opt-in-arbitration" with a different guard multiplier (say 0.90 instead of 0.85).

2. **Italy's 3-tier system:** Currently classified as "administrative" but it has a mandatory Opposition step (no equivalent in UDRP) and the Re-assignment Procedure is only one of three possible routes. Does this deserve its own category?

3. **NF finding:** If NF is uniformly high across all pairs (including cross-mechanism), should we remove it from the MDCS or keep it and report the finding? Keeping it is more honest — it's a null finding that tells us something (binding language density doesn't differ by mechanism type).

4. **Reproducibility:** With Ollama + local models, results are deterministic (temperature=0.0, seed=42). But LLM extraction may differ on different hardware/CUDA versions. Should we release the cached SQLite database as the reproducibility artifact?

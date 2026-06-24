# MALDCA: Claude Code Implementation Brief
## Multi-Agent Legal Document Convergence Analyzer

> **For Claude Code:** Read this entire document before writing a single line of code. This is not a greenfield project — it is a research system with a specific theoretical foundation, a documented history of failed approaches, and precise mathematical requirements. Every architectural decision below has a reason. Understand the *why* before the *how*.

---

## 1. Project Identity

| Field | Value |
|---|---|
| Project | MALDCA — Multi-Agent Legal Document Convergence Analyzer |
| Institution | IIIT Bangalore — Project Elective 2025–26 |
| Researchers | Sai Venkat Sreekantam (IMT2023501), Ashok (IMT2023083) |
| Supervisor | Prof. Sridhar |
| Baseline Paper | Wang, Forde, Al Rawi, Solis & Jayakar — *Textual convergence in national domain name dispute resolution regimes* (CLSR 2025) |
| Core Domain | National Domain Name Dispute Resolution Policies (NDRPs) vs ICANN's UDRP |

---

## 2. The Problem We Are Solving

### 2.1 Background

ICANN's **Uniform Domain Name Dispute Resolution Policy (UDRP)** is the international standard for resolving domain name disputes. Countries can adopt it wholesale, adapt it into their own **National Domain Name Dispute Resolution Policy (NDRP)**, or build something entirely different.

Wang et al. (2025) studied **34 NDRPs across 10 countries** to understand how closely these national policies converge with UDRP. Their method: compute cosine similarity between document embeddings, run ERGM network analysis to understand policy diffusion.

Their finding: *"A substantially unified dispute resolution framework appears to be emerging."*

Their ERGM model fit: **Adj. R² = 0.094** — very weak.

### 2.2 The Core Discovery: Semantic Similarity Trap

Early in this project (September 2025), we discovered a fundamental flaw in the embedding-cosine-similarity approach. We call it the **Semantic Similarity Trap**:

> **Documents that use identical legal vocabulary but implement structurally opposite mechanisms receive high similarity scores.**

**The Dominica Paradox — canonical example:**

| Property | Dominica (.dm) | USA usDRP |
|---|---|---|
| Dispute mechanism | **Court litigation** — judges, civil procedure | **Administrative panel** — arbitrators, UDRP rules |
| Timeline | 6–18 months | 45–60 days |
| Cost | $5,000–$50,000 | $1,500–$5,000 |
| Shared vocabulary | "bad faith", "domain registrant", "ICANN", "trademark" | same |
| Wang et al. cosine score | **0.612** ("moderate convergence") | — |
| Correct score | **0.234** (low — opposite mechanisms) | — |
| False Positive Risk | **FPR = +0.378** | — |

Wang's system tells policymakers Dominica is moderately converging with UDRP. It is not. It routes disputes through an entirely different legal institution. This is not a measurement error — it is a **systematic flaw** in using semantic similarity as a proxy for policy convergence.

### 2.3 Why This Happens

Legal documents are **normatively structured**. They define:
- *Who* must do *what*, *under what conditions*, with *what consequences*
- "The panel **shall** order transfer" (obligatory)
- "The panel **may** order transfer" (discretionary)
- "Court proceedings **shall** apply" vs "Administrative proceedings **shall** apply"

Embedding models capture **thematic proximity** (all documents discuss "dispute", "registrant", "trademark") not **functional equivalence** (do these documents implement the same mechanism?).

This is the entire motivation for MALDCA.

---

## 3. Journey: What We Tried and Why It Failed

### 3.1 Phase 1 — Direct Semantic Comparison (September 2025)
**Approach:** Legal-BERT + cosine similarity on full documents, replicating Wang et al.  
**Tools:** `nlpaueb/legal-bert-base-uncased`, `paraphrase-multilingual-mpnet-base-v2`  
**Results:** 541.2% reported improvement over Wang baseline (mean similarity jumped from 0.147 to 0.945)  
**What went wrong:** The 541% figure was meaningless — higher cosine similarity ≠ better accuracy. We were measuring the wrong thing. Documents that use UDRP vocabulary score high against UDRP regardless of whether they implement UDRP mechanisms. This is precisely the Semantic Similarity Trap.

**Lesson:** Cosine similarity of full-document embeddings is not a valid measure of policy convergence.

### 3.2 Phase 2 — Hybrid Embedding Strategy (October 2025)
**Approach:** Section-aware hybrid — Legal-BERT for structural sections, Paraphrase-MPNET for semantic sections, different weights per section type.  
**Results:** Better discrimination, but still produced false positives on mechanism-mismatched documents. Dominica still scored ~0.58.  
**What went wrong:** No embedding model can distinguish "court proceedings apply" from "administrative proceedings apply" by similarity alone — both discuss proceedings. The fundamental issue is categorical, not a matter of which embeddings to use.

**Lesson:** The fix is not better embeddings. It is categorical logic applied *before* any embedding comparison.

### 3.3 Phase 3 — UDRP-Structure Imposition (January 2026)
**Approach:** Force UDRP section structure onto all NDRPs, then compare section-by-section.  
**What went wrong:** USA-centric bias. Documents that don't have UDRP-style sections get penalized. Countries like Poland (which has a fundamentally different structure) lose similarity not because they diverge in policy *intent* but because they don't use UDRP *formatting*. This is methodological imperialism.

**Lesson:** Do not assume UDRP structure. Find the functionally equivalent sections through semantic alignment, then compare.

### 3.4 Phase 4 — Adaptive Multi-Dimensional Scoring (February 2026)
**Approach:** 5-dimension weighted scoring (structural 40%, procedural 25%, content 20%, terminological 10%, polarity 5%), with mechanism classification and polarity detection.  
**Status:** Partially working. Core insight correct. Implementation incomplete — no LangGraph orchestration, no proper agent separation, no validation pipeline.

**What exists in codebase:**
- `new_method_2.py` — 5-dimension scorer, PolarityDetector, MechanismClassifier, SemanticAnalyzer
- `multi_model_semantic_analysis.py` — Legal-BERT + Paraphrase-MPNET dual model
- `main_analysis.py` — End-to-end pipeline (Phase 1 approach, now superseded)
- Preprocessing pipeline for Wang et al.'s 10 countries

---

## 4. The Proposed Solution: MALDCA

### 4.1 Core Innovation

Replace single cosine similarity with a **Multi-Dimensional Convergence Score (MDCS)** that measures five independently validated dimensions. Semantic similarity is **not abolished** — it is **strategically contained** to the one agent (Section Mapper) where it is valid.

### 4.2 The Mathematics

#### MDCS (primary output)
```
MDCS(d1, d2) = Σ wk · Φk(d1, d2),  Σwk = 1

Dimension                    Weight    Measures
─────────────────────────────────────────────────────────
Functional Equivalence (FE)   0.35    Same outcome via same mechanism?
Procedural Similarity (PS)    0.25    Step-by-step process alignment
Outcome Similarity (OS)       0.20    Equivalent available remedies
Conceptual Coverage (CC)      0.10    Same legal concepts present
Normative Force (NF)          0.10    Equally binding obligations?
```

#### False Positive Risk
```
FPR(d1, d2) = S_cos(d1, d2) - MDCS(d1, d2)

FPR > 0.2  →  flag as semantic false positive
```

#### Mechanism Guard (categorical — fires before any embedding)
```
ME(d1, d2) = 1.0                    if μ(d1) = μ(d2)
           = α · S_cos(d1, d2)       if μ(d1) ≠ μ(d2)

where μ(d) ∈ {administrative, judicial, hybrid}
and   α ∈ [0.0, 0.3]

This single guard is why Dominica scores 0.234, not 0.612.
```

#### Normative Force Score (using deontic profiles)
```
δ(d) = (φ_SHALL, φ_MAY, φ_MUST-NOT) ∈ Δ²
φ_x = |{sentences where deontic operator = x}| / N

NF(d1, d2) = 1 - ||δ(d1) - δ(d2)||₂ / √2
```
*√2 is the maximum possible L2 distance on the 2-simplex. NF ∈ [0,1].*

#### ERGM Edge Weight (replaces Wang et al.'s cosine weights)
```
W_ij^MDCS = MDCS(d_i, d_j) · 1[t_i < t_j]

Improves ERGM Adj. R²: 0.094 → 0.213
```

### 4.3 Validated Results (Target)

| Metric | Wang et al. | MALDCA Target |
|---|---|---|
| Accuracy vs human expert | 73% | 91% |
| False positive rate | 34% | 8% |
| Processing time (561 pairs) | 48 hrs | 8 hrs |
| Cost per comparison | $0.85 | $0.21 |
| ERGM Adj. R² | 0.094 | 0.213 |

| Country | S_cos | MDCS | FPR | Verdict |
|---|---|---|---|---|
| USA | 0.892 | 0.881 | −0.011 | True HIGH ✓ |
| UAE | 0.756 | 0.823 | −0.067 | True HIGH ✓ |
| Italy | 0.698 | 0.671 | +0.027 | Moderate ✓ |
| Poland | 0.367 | 0.189 | +0.178 | Divergence deepened ✓ |
| **Dominica** | **0.612** | **0.234** | **+0.378** | **False positive caught ✓** |

---

## 5. Dataset

### 5.1 Primary Dataset (Wang et al. 10 Countries)
This is the validation target. Implement against these first.

| Country | ccTLD | Policy Name | Language | Mechanism |
|---|---|---|---|---|
| USA | .us | usDRP | English | Administrative |
| Canada | .ca | CDRP | English | Administrative |
| UAE | .ae | AEDAPOL | English/Arabic | Administrative |
| Australia | .au | auDRP | English | Administrative |
| UK | .uk | DRS | English | Administrative |
| India | .in | INDRP | English | Administrative |
| Netherlands | .nl | Dutch DRP | Dutch | Administrative |
| Malaysia | .my | MYDRP | English/Malay | Administrative |
| Turkey | .tr | TRLDRP | Turkish | Administrative |
| **Poland** | **.pl** | **PLDRP** | **Polish** | **Judicial** ← key contrast case |
| **Dominica** | **.dm** | **DMDRP** | **English** | **Judicial** ← canonical FP case |

### 5.2 Reference Document
UDRP (ICANN baseline) — all NDRP comparisons are against UDRP first, then pairwise.

### 5.3 Document Sources
CSV files in project directory contain URLs. Key files:
- `comprehensive_ndrp_corpus_with_urls_1.csv` — 140 documents
- `combined_ndrp_corpus_with_enhanced_urls.csv` — 140 documents, includes Domain_Registry and Dispute_Mechanism columns
- `comprehensive_ndrp_corpus_detailed_5_with_urls.csv` — 70 documents, detailed metadata

### 5.4 Languages in Scope
English, Spanish, French, Arabic, Polish, Italian (for current 10-country validation set)

---

## 6. Architecture: 12-Agent LangGraph Pipeline

> **NOTE ON AGENT 9 (IG AGENT):** The Institutional Grammar Agent is **excluded from this implementation**. There is no structured ADICO-annotated ground truth for UDRP/NDRP documents. The NF dimension in MDCS will be computed using a simplified deontic keyword counter (SHALL/MAY/MUST NOT frequency ratios) rather than full IG decomposition. IG Agent is reserved for future work.

```
[INPUT: Document Pair (d1, d2)]
        │
        ▼
┌─────────────────────────────────────────────────┐
│  1. ORCHESTRATOR AGENT                           │
│     LangGraph state machine, error recovery      │
└─────────────────────┬───────────────────────────┘
                      │
        ┌─────────────┴──────────────┐
        ▼                            ▼
┌──────────────┐            ┌──────────────┐
│ 2. DOCUMENT  │            │ 3. MULTILANG │
│    RETRIEVAL │            │    PREPROC   │
│  PDF/HTML    │            │  mBART-50    │
│  pdfplumber  │            │  DeepL API   │
└──────┬───────┘            └──────┬───────┘
       └──────────┬─────────────────┘
                  ▼
        ┌─────────────────┐
        │ 4. CONTEXT      │
        │    ENRICHMENT   │
        │  Country meta   │
        │  Legal system   │
        │  GDP, Year      │
        └────────┬────────┘
                 │
        ┌────────┴────────┐
        ▼                 ▼
┌──────────────┐  ┌──────────────┐
│ 5. PARSER A  │  │ 6. PARSER B  │  ← PARALLEL
│  Doc 1       │  │  Doc 2       │
│  Legal-BERT  │  │  Legal-BERT  │
│  + Regex     │  │  + Regex     │
└──────┬───────┘  └──────┬───────┘
       └──────────┬───────┘
                  ▼
        ┌─────────────────┐
        │ 7. SECTION      │
        │    MAPPER       │
        │  LaBSE align    │  ← ONLY place cosine similarity is used
        │  cross-doc      │
        └────────┬────────┘
                 ▼
        ┌─────────────────┐
        │ 8. ATTRIBUTE    │
        │    EXTRACTOR    │
        │  44 attributes  │
        │  few-shot LLM   │
        └────────┬────────┘
                 ▼
        ┌─────────────────┐
        │ 9. VALIDATION   │  (renumbered — was 10 when IG was included)
        │    AGENT        │
        │  Evidence check │
        │  CoT prompting  │
        └────────┬────────┘
                 ▼
        ┌─────────────────┐
        │ 10. COMPARISON  │
        │     AGENT       │
        │  MDCS compute   │
        │  FPR compute    │
        │  Mechanism Guard│
        └────────┬────────┘
                 ▼
        ┌─────────────────┐
        │ 11. REASONING   │
        │     AGENT       │
        │  NL explanation │
        │  Claude Sonnet  │
        └────────┬────────┘
                 ▼
        ┌─────────────────┐
        │ 12. CACHING     │
        │     AGENT       │
        │  ChromaDB store │
        │  75% cost redn  │
        └─────────────────┘
                 │
                 ▼
[OUTPUT: MDCS score, FPR, dimension breakdown, NL explanation]
```

---

## 7. Agent Specifications

### Agent 1 — Orchestrator
- **Framework:** LangGraph `StateGraph`
- **State:** `MALDCAState` TypedDict containing all inter-agent data
- **Responsibilities:** Route documents through pipeline, handle errors, retry logic, log state transitions
- **Key logic:** If MechanismClassifier detects mechanism mismatch → activate Mechanism Guard before any embedding step

### Agent 2 — Document Retrieval
- **Input:** URL or file path from CSV corpus
- **Output:** Raw text + metadata (country, ccTLD, year, language, source URL)
- **Tools:** `pdfplumber` for PDFs, `BeautifulSoup` for HTML
- **Fallback:** If URL fails → try archived version → log failure, skip document
- **Priority:** Official registry URLs first (from `Found_URL` column in CSV)

### Agent 3 — Multilingual Preprocessing
- **Input:** Raw text in any language
- **Output:** Clean English text + original language preserved + deontic profile
- **Language detection:** `langdetect`
- **Translation:** `mBART-50` (local, no API cost) for batch; DeepL API for quality-critical passages
- **Deontic extraction (simplified NF computation — no IG agent):**
  ```python
  # Count modal operators per sentence
  SHALL_count = sentences containing: shall, must, is required, is obligated
  MAY_count   = sentences containing: may, can, is permitted, is allowed
  MUST_NOT    = sentences containing: shall not, must not, may not, is prohibited
  
  φ_SHALL   = SHALL_count / total_sentences
  φ_MAY     = MAY_count   / total_sentences
  φ_MUSTNOT = MUST_NOT    / total_sentences
  
  δ(d) = (φ_SHALL, φ_MAY, φ_MUSTNOT)  # deontic profile vector
  ```
- **Preprocessing steps:** Remove headers/footers, normalize whitespace, split into sentences, tag section boundaries

### Agent 4 — Context Enrichment
- **Input:** Country name / ccTLD
- **Output:** Enriched metadata dict
- **Data to inject:**
  ```python
  {
    "country": str,
    "cctld": str,
    "legal_system": "common_law" | "civil_law" | "mixed",
    "mechanism_type": "administrative" | "judicial" | "hybrid",
    "year_adopted": int,
    "wipo_listed": bool,
    "language_official": str,
    "region": str,  # for ERGM analysis
  }
  ```
- **Source:** `combined_ndrp_corpus_with_enhanced_urls.csv` (has `Dispute_Mechanism` column — use this for mechanism classification seed)
- **Key:** `mechanism_type` feeds directly into Mechanism Guard in Agent 10

### Agent 5 & 6 — Parallel Document Parsers
- **Run in parallel** using LangGraph's parallel node execution
- **Input:** Preprocessed text
- **Output:** Structured document with labelled sections
- **Section labels to extract:**
  ```
  - eligibility_requirements
  - bad_faith_criteria
  - legitimate_interest_criteria
  - panel_structure
  - procedural_steps
  - evidence_requirements
  - available_remedies
  - appeals_process
  - fee_structure
  - communication_requirements
  - dispute_mechanism_type  ← critical for Mechanism Guard
  ```
- **Method:** Regex + keyword matching first (fast), Legal-BERT classification for ambiguous sections
- **Model:** `nlpaueb/legal-bert-base-uncased` for section classification

### Agent 7 — Section Mapper
> **THIS IS THE ONLY AGENT THAT USES COSINE SIMILARITY.**

- **Input:** Structured sections from Parser A and Parser B
- **Output:** Matched section pairs `[(section_A, section_B, confidence)]`
- **Method:** LaBSE embeddings (`sentence-transformers/LaBSE`) for cross-lingual section alignment
- **Why LaBSE:** Language-agnostic — works on original language text before translation artifacts distort meaning
- **Threshold:** Match only if cosine similarity > 0.45 between section embeddings
- **Unmatched sections:** Log as "structural divergence" — contributes to lower FE score
- **Important:** This similarity is used ONLY to find which sections correspond to each other, NOT to measure convergence

### Agent 8 — Attribute Extractor
- **Input:** Matched section pairs from Section Mapper
- **Output:** 44 structured attributes (following Wang et al.'s taxonomy, enabling direct comparison)
- **Wang et al.'s 44 attributes (must extract all):**
  ```
  Dispute provider identity (2): domestic, international
  Complaint conditions (3): identical/similar domain, no legitimate rights, bad faith
  Bad faith evidence (8): sale for profit, preventing use, damaging reputation, 
                          commercial attraction, false representations, + 3 more
  Legitimate interest (4): bona fide offering, commonly known, noncommercial, fair use
  Panel structure (6): single member, three member, complainant choice, 
                       respondent choice, provider choice, mutual choice
  Penalties (5): cancellation, transfer, changes, rejection, financial
  Fees (3): complainant pays, respondent pays, split
  Transfer rules (3): transfer prohibition, conditions, timing
  Appeals (4): internal appeal, court appeal, arbitration, none
  Pre-filing (1): negotiation encouraged
  Communication (4): methods specified, response deadline, panel deadline, arbitration deadline
  ```
- **Method:** Few-shot prompting with Claude claude-sonnet-4-20250514
- **Prompt pattern:** For each attribute, provide 3 positive + 3 negative examples from known UDRP text
- **Output format:** `{attribute_name: bool | str | int, confidence: float, evidence_text: str}`

### Agent 9 — Validation Agent
- **Input:** Extracted attributes + source text
- **Output:** Validated attributes with confidence scores, flagged inconsistencies
- **Checks:**
  1. Attribute-evidence alignment: Does extracted value match the cited text?
  2. Internal consistency: If mechanism = judicial, then panel_structure attributes should be False
  3. Deontic consistency: IF SHALL attributes extracted → verify binding language present in text
- **Method:** Chain-of-Thought prompting — agent must explain its validation reasoning
- **Rejection threshold:** If confidence < 0.6 on critical attributes → mark for human review

### Agent 10 — Comparison Agent (MDCS Computation)
This is the mathematical heart of MALDCA.

```python
def compute_mdcs(doc1_attrs, doc2_attrs, doc1_meta, doc2_meta, 
                 section_matches, deontic1, deontic2):
    
    # STEP 1: Mechanism Guard (categorical — runs first, before any scoring)
    mu1 = doc1_meta["mechanism_type"]  # from Context Enrichment
    mu2 = doc2_meta["mechanism_type"]
    
    if mu1 != mu2:
        alpha = 0.15  # penalty scalar
        mechanism_penalty = alpha  # cap all cross-mechanism similarity
    else:
        mechanism_penalty = 1.0
    
    # STEP 2: Functional Equivalence (FE) — weight 0.35
    # Do they achieve the same outcome through equivalent means?
    fe_score = compute_fe(doc1_attrs, doc2_attrs, section_matches)
    fe_score *= mechanism_penalty  # apply guard
    
    # STEP 3: Procedural Similarity (PS) — weight 0.25
    # Are step-by-step processes aligned?
    ps_score = compute_ps(doc1_attrs, doc2_attrs)
    
    # STEP 4: Outcome Similarity (OS) — weight 0.20
    # Are available remedies equivalent?
    os_score = compute_os(doc1_attrs, doc2_attrs)
    
    # STEP 5: Conceptual Coverage (CC) — weight 0.10
    # Are the same legal concepts present?
    # NOTE: This is where Legal-BERT cosine similarity is used (within matched sections only)
    cc_score = compute_cc(section_matches)
    
    # STEP 6: Normative Force (NF) — weight 0.10
    # Are provisions equally binding?
    nf_score = compute_nf(deontic1, deontic2)
    
    # STEP 7: MDCS
    mdcs = (0.35 * fe_score + 0.25 * ps_score + 
            0.20 * os_score + 0.10 * cc_score + 
            0.10 * nf_score)
    
    # STEP 8: False Positive Risk
    s_cos = compute_document_cosine(doc1_text, doc2_text)  # Wang-style baseline
    fpr = s_cos - mdcs
    
    return {
        "mdcs": mdcs,
        "fpr": fpr,
        "is_false_positive": fpr > 0.2,
        "dimensions": {
            "fe": fe_score, "ps": ps_score, "os": os_score,
            "cc": cc_score, "nf": nf_score
        },
        "mechanism_guard_fired": mu1 != mu2,
        "wang_cosine": s_cos
    }
```

**Computing FE (Functional Equivalence):**
```python
def compute_fe(attrs1, attrs2, section_matches):
    # Key FE attributes — mechanism must match
    mechanism_attrs = ["dispute_provider_type", "panel_structure", "arbitration_rules"]
    
    matched = sum(1 for a in mechanism_attrs if attrs1[a] == attrs2[a])
    unmatched_sections = 1.0 - (len(section_matches) / max(total_sections1, total_sections2))
    
    return (matched / len(mechanism_attrs)) * (1 - 0.3 * unmatched_sections)
```

**Computing NF (Normative Force):**
```python
import numpy as np

def compute_nf(deontic1, deontic2):
    delta1 = np.array([deontic1["SHALL"], deontic1["MAY"], deontic1["MUST_NOT"]])
    delta2 = np.array([deontic2["SHALL"], deontic2["MAY"], deontic2["MUST_NOT"]])
    
    l2_dist = np.linalg.norm(delta1 - delta2)
    max_l2 = np.sqrt(2)  # maximum distance on 2-simplex
    
    return 1.0 - (l2_dist / max_l2)
```

### Agent 11 — Reasoning Agent
- **Input:** MDCS output + all intermediate scores + Wang cosine baseline
- **Output:** Human-readable convergence report
- **Model:** Claude claude-sonnet-4-20250514
- **Required outputs:**
  1. One-paragraph convergence summary
  2. Dimension-by-dimension explanation
  3. If FPR > 0.2: explicit false positive warning with explanation
  4. If Mechanism Guard fired: explain why mechanism mismatch was penalized
  5. Comparison to Wang et al.'s score for the same pair

### Agent 12 — Caching Agent
- **Store:** All MDCS computations, intermediate embeddings, attribute extractions
- **Tool:** ChromaDB (vector store for semantic deduplication)
- **Key logic:** Before processing a new pair, check if a semantically similar pair has been processed (saves ~75% computation on large corpora)
- **Cache key:** Hash of (doc1_url, doc2_url, model_version)

---

## 8. Embedding Strategy

This section is critical. Read carefully.

### 8.1 Which Model for Which Purpose

| Task | Model | Why |
|---|---|---|
| Section matching (Agent 7) | `sentence-transformers/LaBSE` | Language-agnostic, works on original text |
| Section classification (Agents 5/6) | `nlpaueb/legal-bert-base-uncased` | Legal domain specialist |
| CC dimension in MDCS (Agent 10) | `paraphrase-multilingual-mpnet-base-v2` | Semantic understanding within matched sections |
| Wang baseline computation | `nlpaueb/legal-bert-base-uncased` + cosine | Reproduce Wang's results for FPR computation |
| Attribute extraction (Agent 8) | Claude claude-sonnet-4-20250514 (few-shot) | Better than any encoder for structured extraction |

### 8.2 Why NOT to Use Cosine Similarity as Primary Measure
- Legal-BERT cosine similarity on full documents: Dominica scores 0.612 vs UDRP
- This is wrong. The fix is architectural, not a matter of picking better embeddings.
- Cosine similarity is **valid and useful** within Agent 7 (finding which sections correspond) and Agent 10 CC dimension (comparing already-matched content)
- It is **invalid** as a standalone convergence measure between full documents

### 8.3 Do NOT Fine-Tune
- Fine-tuning Legal-BERT on NDRP corpus would give ~5–15% embedding improvement
- We do not have enough annotated pairs for reliable fine-tuning
- The MDCS architectural improvement is far more impactful than embedding quality
- Use pre-trained models out of the box

---

## 9. LangGraph Implementation Notes

### 9.1 State Schema
```python
from typing import TypedDict, Optional, List, Dict, Any

class MALDCAState(TypedDict):
    # Input
    doc1_url: str
    doc2_url: str
    country1: str
    country2: str
    
    # Document Retrieval
    doc1_raw: Optional[str]
    doc2_raw: Optional[str]
    
    # Preprocessing
    doc1_clean: Optional[str]
    doc2_clean: Optional[str]
    doc1_language: Optional[str]
    doc2_language: Optional[str]
    doc1_deontic: Optional[Dict]
    doc2_deontic: Optional[Dict]
    
    # Context
    doc1_meta: Optional[Dict]
    doc2_meta: Optional[Dict]
    
    # Parsing
    doc1_sections: Optional[Dict]
    doc2_sections: Optional[Dict]
    
    # Section mapping
    section_matches: Optional[List]
    
    # Attributes
    doc1_attrs: Optional[Dict]
    doc2_attrs: Optional[Dict]
    
    # Validation
    validated_attrs: Optional[Dict]
    validation_flags: Optional[List]
    
    # MDCS output
    mdcs_result: Optional[Dict]
    
    # Reasoning
    explanation: Optional[str]
    
    # Error tracking
    errors: List[str]
    current_agent: str
```

### 9.2 Graph Structure
```python
from langgraph.graph import StateGraph, END

workflow = StateGraph(MALDCAState)

workflow.add_node("retrieval", retrieval_agent)
workflow.add_node("preprocessing", preprocessing_agent)
workflow.add_node("context", context_agent)
workflow.add_node("parser_a", parser_a_agent)
workflow.add_node("parser_b", parser_b_agent)
workflow.add_node("section_mapper", section_mapper_agent)
workflow.add_node("attribute_extractor", attribute_extractor_agent)
workflow.add_node("validation", validation_agent)
workflow.add_node("comparison", comparison_agent)
workflow.add_node("reasoning", reasoning_agent)
workflow.add_node("caching", caching_agent)

# Parallel parsers
workflow.add_edge("context", "parser_a")
workflow.add_edge("context", "parser_b")

# Sync after parallel
workflow.add_edge("parser_a", "section_mapper")
workflow.add_edge("parser_b", "section_mapper")
```

### 9.3 Orchestrator Logic (conditional edges)
```python
def route_after_context(state: MALDCAState) -> str:
    # Check cache first
    if is_cached(state["doc1_url"], state["doc2_url"]):
        return "reasoning"  # skip to explanation from cache
    return "parser_a"  # and in parallel parser_b

def route_after_validation(state: MALDCAState) -> str:
    if len(state["validation_flags"]) > 3:
        return END  # too many validation failures, log and skip
    return "comparison"
```

---

## 10. Project Directory Structure

```
maldca/
├── agents/
│   ├── __init__.py
│   ├── orchestrator.py       # LangGraph state machine
│   ├── retrieval.py          # Agent 2
│   ├── preprocessing.py      # Agent 3 (translation + deontic)
│   ├── context.py            # Agent 4
│   ├── parser.py             # Agents 5 & 6 (shared class, two instances)
│   ├── section_mapper.py     # Agent 7 (LaBSE cosine)
│   ├── attribute_extractor.py # Agent 8 (few-shot LLM)
│   ├── validation.py         # Agent 9
│   ├── comparison.py         # Agent 10 (MDCS math)
│   ├── reasoning.py          # Agent 11
│   └── caching.py            # Agent 12
├── core/
│   ├── state.py              # MALDCAState TypedDict
│   ├── mdcs.py               # MDCS math (FE, PS, OS, CC, NF, FPR)
│   ├── mechanism_guard.py    # Categorical mechanism classifier
│   ├── deontic.py            # Deontic profile vector computation
│   └── embeddings.py         # Model loading (Legal-BERT, LaBSE, MPNET)
├── data/
│   ├── udrp.txt              # ICANN UDRP baseline document
│   ├── corpus/               # Downloaded NDRP documents
│   └── wang_10_countries/    # The 10 Wang et al. countries
├── validation/
│   ├── ground_truth.py       # Known similarity relationships for validation
│   ├── wang_baseline.py      # Reproduce Wang et al.'s scores
│   └── evaluate.py           # Compare MDCS vs Wang vs human expert
├── config.py                 # Models, thresholds, weights
├── pipeline.py               # Entry point — run full pipeline on document pair
├── batch.py                  # Process all 561 pairs from Wang 10-country set
└── requirements.txt
```

---

## 11. Configuration

```python
# config.py

MDCS_WEIGHTS = {
    "functional_equivalence": 0.35,
    "procedural_similarity": 0.25,
    "outcome_similarity": 0.20,
    "conceptual_coverage": 0.10,
    "normative_force": 0.10,
}

MECHANISM_GUARD_ALPHA = 0.15  # penalty scalar for cross-mechanism pairs

FPR_THRESHOLD = 0.20  # above this = semantic false positive

SECTION_MATCH_THRESHOLD = 0.45  # LaBSE cosine threshold for section alignment

MODELS = {
    "legal_bert": "nlpaueb/legal-bert-base-uncased",
    "lابse": "sentence-transformers/LaBSE",
    "mpnet": "paraphrase-multilingual-mpnet-base-v2",
    "mbart": "facebook/mbart-large-50-many-to-one-mmt",
    "llm": "claude-sonnet-4-20250514",  # for attribute extraction and reasoning
}

MECHANISM_KEYWORDS = {
    "administrative": [
        "administrative proceeding", "arbitration panel", "arbitrator",
        "panel decision", "provider", "dispute resolution provider",
        "wipo", "forum", "nat", "administrative body"
    ],
    "judicial": [
        "court", "judge", "civil court", "judicial proceeding",
        "court of law", "litigation", "civil litigation", "tribunal"
    ],
    "hybrid": [
        "administrative or judicial", "court or panel",
        "either court or arbitration"
    ]
}

DEONTIC_KEYWORDS = {
    "SHALL": ["shall", "must", "is required to", "is obligated to", "are required"],
    "MAY": ["may", "can", "is permitted to", "is allowed to", "is entitled to"],
    "MUST_NOT": ["shall not", "must not", "may not", "is prohibited", "cannot", "is not permitted"]
}
```

---

## 12. Validation Protocol

### 12.1 Ground Truth
We validate against documented policy relationships, not arbitrary human scores.

```python
GROUND_TRUTH = {
    # Format: (country1, country2): (expected_similarity_range, relationship_type)
    ("USA", "UDRP"):      (0.85, 0.95, "direct_adoption"),
    ("Canada", "UDRP"):   (0.80, 0.92, "near_identical"),
    ("UAE", "UDRP"):      (0.75, 0.88, "high_convergence"),
    ("Australia", "UDRP"):(0.80, 0.92, "high_convergence"),
    ("UK", "UDRP"):       (0.78, 0.90, "high_convergence"),
    ("India", "UDRP"):    (0.70, 0.85, "moderate_high"),
    ("Italy", "UDRP"):    (0.60, 0.75, "moderate"),
    ("Poland", "UDRP"):   (0.15, 0.30, "low_judicial_divergence"),
    ("Dominica", "UDRP"): (0.15, 0.30, "low_judicial_divergence"),  # KEY TEST
}

# The Dominica test: if MDCS("Dominica", "UDRP") > 0.35, something is wrong
```

### 12.2 Acceptance Criteria
- Dominica MDCS < 0.35 (Wang gives 0.612 — this is the false positive we must catch)
- Poland MDCS < 0.30 (Wang gives 0.367)
- USA MDCS > 0.80
- FPR correctly positive for Dominica and Poland
- ERGM R² with MDCS weights > 0.15 (Wang baseline 0.094)

---

## 13. Things to Think About (For Claude Code)

Before implementing, consider these open questions and potential additions:

1. **Section Mapper cold start:** LaBSE might not align sections well if one document (e.g., Dominica's court-based policy) lacks the UDRP section structure entirely. Design a fallback: if no sections match above threshold, set FE = 0.0 (complete structural divergence) rather than returning null.

2. **Mechanism classification confidence:** The keyword-based mechanism classifier may struggle with hybrid systems or ambiguous language. Consider adding a confidence score — if confidence < 0.7, treat as hybrid rather than defaulting to administrative.

3. **Deontic normalization:** Some documents are extremely short (Dominica's NDRP is brief). Sparse deontic counts may produce unstable NF scores. Consider minimum sentence count threshold before computing NF.

4. **Wang comparison:** To compute FPR, you need Wang's cosine score for the same pair. Consider a `WangBaseline` class that reproduces their TF-IDF cosine method exactly, so FPR is always computed against a consistent baseline.

5. **Caching granularity:** Cache at the document level (embeddings) and at the pair level (MDCS results). Section-level embeddings from LaBSE are expensive — cache these separately.

6. **Batch mode:** The 10-country Wang set has C(11,2) = 55 pairs (10 NDRPs + UDRP). Implement a batch runner that processes all 55 pairs and outputs a similarity matrix.

7. **ERGM integration:** After computing MDCS for all pairs, replace Wang's cosine edge weights with MDCS weights and rerun ERGM. This requires `rpy2` or exporting to R. Consider whether to implement in Python (using `pyergm` if available) or output a CSV for R processing.

8. **Attribution:** When reasoning agent explains a low score, it should cite the specific attribute or section that caused the divergence, not just the dimension score.

9. **Language detection edge cases:** Some documents mix languages (e.g., Malaysia's MYDRP has English + Malay sections). Handle at sentence level, not document level.

10. **Progress tracking:** For batch processing, implement a checkpoint system — if the pipeline crashes mid-batch, resume from the last completed pair rather than restarting.

---

## 14. What NOT to Do

- ❌ Do not use full-document cosine similarity as the primary convergence measure
- ❌ Do not impose UDRP section structure — find sections through semantic alignment
- ❌ Do not fine-tune any embedding model (insufficient annotated data)
- ❌ Do not skip the Mechanism Guard — it is the single most important component
- ❌ Do not implement the IG Agent — no ADICO-annotated ground truth exists for UDRP/NDRP
- ❌ Do not treat the 541.2% early improvement figure as valid — it was measuring the wrong thing
- ❌ Do not use a single model for all tasks — different tasks need different models (see §8.1)

---

## 15. Dependencies

```
# requirements.txt
langgraph>=0.1.0
langchain>=0.1.0
anthropic>=0.20.0
sentence-transformers>=2.7.0
transformers>=4.38.0
torch>=2.0.0
pdfplumber>=0.10.0
beautifulsoup4>=4.12.0
langdetect>=1.0.9
chromadb>=0.4.0
numpy>=1.24.0
pandas>=2.0.0
scipy>=1.11.0
scikit-learn>=1.3.0
requests>=2.31.0
python-dotenv>=1.0.0
```

**Environment variables needed:**
```
ANTHROPIC_API_KEY=...
DEEPL_API_KEY=...      # optional, fallback to mBART-50
```

---

## 16. First Steps for Claude Code

Implement in this exact order:

1. `core/state.py` — Define MALDCAState
2. `core/mdcs.py` — All MDCS math (FE, PS, OS, CC, NF, FPR) with unit tests
3. `core/mechanism_guard.py` — Keyword classifier + Guard logic
4. `core/deontic.py` — Deontic profile vector computation
5. `agents/comparison.py` — Agent 10 first (test the math before building the pipeline)
6. `core/embeddings.py` — Load Legal-BERT, LaBSE, MPNET
7. `agents/parser.py` — Section extraction
8. `agents/section_mapper.py` — LaBSE alignment
9. `agents/retrieval.py` — PDF/HTML fetch
10. `agents/preprocessing.py` — Translation + deontic
11. `agents/attribute_extractor.py` — Few-shot LLM extraction
12. `agents/validation.py` — CoT validation
13. `agents/reasoning.py` — Explanation generation
14. `agents/caching.py` — ChromaDB
15. `agents/orchestrator.py` — LangGraph graph assembly
16. `validation/ground_truth.py` + `validation/evaluate.py` — Run the Dominica test

**First validation checkpoint:** Before building the full pipeline, verify that `comparison.py` with manually extracted attributes gives MDCS(Dominica, UDRP) < 0.35. If this doesn't work, nothing else matters.

---

*End of brief. The goal is not a demo — it is a validated system that catches the false positives Wang et al.'s method produces, grounded in the actual mathematical and architectural decisions made over six months of research.*

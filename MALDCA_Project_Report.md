# MALDCA: Multi-Agent Legal Document Convergence Analyzer
## Agentic AI for Cross-Jurisdictional UDRP/NDRP Policy Analysis

**Course:** Natural Language Processing & Deep Learning — Semester Project  
**Institution:** International Institute of Information Technology, Bangalore  

**Contributors:**
- Saivenkat Sreekantam (IMT2023501)
- Ashok (IMT2023083)
- Sasank (IMT2023120)

---

## Abstract

Cross-jurisdictional analysis of domain name dispute resolution policies is a legally complex, computationally difficult problem. Prior work (Wang et al., 2020) relied on monolingual cosine similarity of raw policy text, producing high-confidence false positives — most notably classifying Dominica's judicial dispute mechanism as functionally equivalent to the ICANN UDRP administrative model. This semester we built **MALDCA** (Multi-Agent Legal Document Convergence Analyzer), a seven-agent LangGraph pipeline that decomposes policy comparison into specialist tasks: ingestion, multilingual parsing, semantic section mapping, LLM attribute extraction, multi-dimensional scoring, mechanism-awareness, and narrative reasoning. Applied to 11 national ccTLD dispute policies (55 country pairs), MALDCA produces explainable, mechanism-aware convergence scores that resolve all known false positives from prior work and reveal a three-tier convergence landscape across legal systems.

---

## 1. Introduction

### 1.1 The Problem

The ICANN Uniform Domain Name Dispute Resolution Policy (UDRP) is the global baseline for domain name cybersquatting disputes. Most countries have adopted national variants (NDRPs) for their country-code top-level domains (ccTLDs). Whether these NDRPs are legally equivalent to the UDRP — and to each other — has direct implications for forum shopping, mutual recognition, and the global coherence of internet governance.

Determining convergence between two legal policy documents is non-trivial:
- Policies are written in different languages (Arabic, Dutch, Polish, Turkish, Malay, Italian)
- Documents follow different structural conventions (Policy vs. Rules vs. Guidelines)
- The same surface language can describe fundamentally different legal mechanisms
- Remedies, procedural timelines, and evidentiary standards vary in legally significant ways

### 1.2 The Prior Semester Problem: Dominica-USA False Positive

In the previous semester's cross-lingual analysis, we computed Wang et al.-style cosine similarity between Dominica's DMDRP and the US UDRP. The result was a similarity score of **0.58** — suggesting moderate convergence. This was a **false positive**: Dominica's dispute mechanism is a **judicial court proceeding**, while the UDRP uses an **administrative arbitration panel**. These are fundamentally different legal instruments. A court proceeding has different due process requirements, appeal structures, evidentiary standards, and binding force than an administrative panel decision.

The root cause was that Wang et al.'s cosine similarity over tf-idf/sentence embeddings is a **surface-level lexical measure**. Both documents use similar legal vocabulary ("domain name," "registrant," "complainant," "bad faith") regardless of the underlying procedural mechanism. The similarity measure cannot distinguish **what the vocabulary describes**.

### 1.3 This Semester: The Agentic Approach

Rather than patching a single similarity function, we rethought the architecture entirely. We built MALDCA — a multi-agent pipeline where each agent is a specialist with a well-defined responsibility. The insight is that legal document comparison is not a single task; it is a composition of subtasks that require different capabilities: document understanding, section alignment, attribute extraction, legal reasoning, and explanation generation. Decomposing the problem into agents allows each component to be independently improved, cached, and validated.

---

## 2. Background and Related Work

### 2.1 Wang et al. (2020)

Wang et al. studied ccTLD NDRP convergence across 10 countries using cosine similarity of document embeddings. Their key findings were:
- Most NDRPs show moderate-to-high surface similarity with the UDRP
- Common-law countries cluster more closely with UDRP than civil-law countries
- Non-English policy documents showed higher divergence (partially an artifact of translation quality)

**Limitations identified:**
1. Single-score cosine similarity collapses all dimensions of legal equivalence into one number
2. Surface similarity cannot detect mechanism-type mismatches (administrative vs. judicial)
3. No mechanism to detect or flag false positives
4. Multilingual documents require translation preprocessing that introduces noise
5. No explainability — the score alone cannot inform policy recommendations

### 2.2 Why Agentic AI is the Right Architecture

Traditional NLP pipelines for document comparison are monolithic: embed → compare → score. This works for homogeneous corpora (e.g., news articles) but fails for legal policy documents because:

1. **Legal documents require structured extraction, not just similarity.** Whether a policy uses a "three-element conjunctive test" or allows "financial penalties" cannot be recovered from embedding distance — it requires reading and parsing.

2. **Different sub-tasks require different models.** Multilingual section detection is best handled by a cross-lingual embedding model (LaBSE). Attribute extraction from legal text requires instruction-following LLM capability. Deontic density (SHALL/MAY/MUST NOT frequencies) is a regex task. No single model excels at all of these.

3. **Intermediate results should be cached and reused.** In a 55-pair batch, each document appears in up to 10 pairs. A monolithic pipeline re-processes every document for every pair. Agents with shared state caches eliminate redundant computation.

4. **Decisions must be explainable.** A convergence score without justification is insufficient for legal or policy research. The reasoning agent generates natural language explanations grounded in extracted attributes.

5. **Failure modes must be detectable.** Surface similarity can silently produce false positives. The mechanism guard and FPR detector are specialist agents that flag problematic pairs — a capability impossible in a monolithic cosine scorer.

---

## 3. System Architecture: MALDCA

MALDCA is implemented as a **LangGraph stateful graph** with seven specialist agents communicating through a shared typed state object. The pipeline is orchestrated by a master agent that routes execution, handles cache hits, and enforces the barrier synchronization between parallel parser nodes.

```
┌─────────────────────────────────────────────────────────┐
│                     Orchestrator                        │
│   (routing · cache check · barrier sync · caching)     │
└────────────────┬────────────────────────────────────────┘
                 │
    ┌────────────▼────────────┐
    │     Ingestion Agent     │
    │  fetch · translate ·    │
    │  deontic extract · lang │
    └──────┬──────────┬───────┘
           │          │
    ┌──────▼──┐  ┌────▼──────┐
    │ Parser  │  │  Parser   │   ← parallel nodes
    │  doc1   │  │   doc2    │
    └──────┬──┘  └────┬──────┘
           └────┬─────┘
    ┌───────────▼──────────────┐
    │     Section Mapper       │
    │  LaBSE · alignment ·     │
    │  coverage scoring        │
    └───────────┬──────────────┘
    ┌───────────▼──────────────┐
    │   Attribute Extractor    │
    │  Ollama llama3.1:8b ·    │
    │  44 binary/graded attrs  │
    └───────────┬──────────────┘
    ┌───────────▼──────────────┐
    │    Comparison Agent      │
    │  MDCS · mechanism guard  │
    │  FPR detection           │
    └───────────┬──────────────┘
    ┌───────────▼──────────────┐
    │     Reasoning Agent      │
    │  narrative explanation · │
    │  tier classification     │
    └──────────────────────────┘
```

### 3.1 Agent Descriptions

#### Agent 1: Orchestrator (`agents/orchestrator.py`)

The orchestrator is the entry point and control hub. It:
- Checks the SQLite pair-level cache before running any computation
- On cache hit: routes directly to the reasoning agent (returning cached explanation)
- On cache miss: routes to ingestion, then manages the parallel parser barrier
- After comparison: caches the result with model version key
- Implements LangGraph conditional edges for routing

#### Agent 2: Ingestion Agent (`agents/ingestion.py`)

Handles document acquisition, language detection, cleaning, and deontic extraction.

- **Input:** URL or local file path (PDF or TXT)
- **PDF extraction:** Uses `pdfplumber` to extract text from all pages with layout preservation
- **Language detection:** `langdetect` on the first 200 characters; defaults to "en" for short texts
- **Translation:** Helsinki-NLP `opus-mt-{src}-en` MarianMT models, loaded lazily per language. Supports Polish, Dutch, Turkish, Arabic, Malay, Italian, French, German
- **Deontic extraction:** Applied to the **original-language text** (before translation) using multilingual keyword lists (SHALL/MAY/MUST_NOT) per language in `config.py`. Counts are normalized by total sentence count
- **Caching:** Writes raw text, clean text, language, deontic profile, and metadata to `document_texts` SQLite table. Subsequent pairs involving the same document skip fetch/translate entirely

#### Agent 3: Parser Agent (`agents/parser.py`) — Dual parallel nodes

Extracts 11 canonical legal sections from each document using a 3-pass strategy:

**Pass 1 — Header matching:** Regex patterns over table-of-contents lines and section headers. Fast and exact when headings are present.

**Pass 2 — LaBSE semantic search:** Encodes each paragraph using `sentence-transformers/LaBSE` and compares to canonical section label embeddings. Retrieves the best-matching paragraph above a threshold (0.45 cosine, 0.35 sliding-window fallback).

**Pass 3 — LLM extraction (Ollama llama3.1:8b):** For labels still missing after Passes 1+2, sends the full document to the LLM with a structured JSON prompt asking it to extract the section text verbatim. Uses `format: "json"` grammar-constrained decoding (temperature=0.0, seed=42) to eliminate JSON parse failures. Extracted sections are validated against the source document — sections with no verbatim overlap are discarded as hallucinations.

The 11 canonical sections are: `eligibility_requirements`, `bad_faith_criteria`, `legitimate_interest_criteria`, `panel_structure`, `procedural_steps`, `evidence_requirements`, `available_remedies`, `appeals_process`, `fee_structure`, `communication_requirements`, `dispute_mechanism_type`.

**Caching:** Parsed sections are written to `document_sections` table keyed by `(doc_hash, parser_version)`. A `PARSER_VERSION` constant (`v1.1`) invalidates stale caches when parser logic changes.

#### Agent 4: Section Mapper (`agents/section_mapper.py`)

Aligns the 11 sections across the two documents using semantic similarity — the critical bridge between structural parsing and attribute comparison.

- Encodes all sections using `sentence-transformers/LaBSE` (cross-lingual, so Dutch sections align with English sections correctly)
- Computes pairwise cosine similarity between all section pairs across the two documents
- **Direct match:** Same canonical label, cosine ≥ 0.45 → direct alignment
- **Direct weak:** Same label, 0.35 ≤ cosine < 0.45 → weak alignment, lower weight
- **Cross-label match:** Different labels but high cosine — catches cases where e.g. a country calls "appeals_process" something MALDCA labels "procedural_steps"
- **Unmatched:** Sections present in one document but absent in the other — penalizes coverage score
- Computes `coverage_ratio` (matched sections / 11) and `direct_mean_score` for use in CC dimension
- **Embedding cache:** Section embeddings stored as `{label: np.ndarray}` pickle in `document_embeddings` table, keyed by `(doc_hash, "labse_v1.1")`. In a 55-pair batch, each document is encoded exactly once

#### Agent 5: Attribute Extractor (`agents/attribute_extractor.py`)

Extracts 44 binary/graded legal attributes from each document using `llama3.1:8b` via Ollama. Attributes span all five MDCS dimensions:

**Functional Equivalence (8 attributes):**
`dispute_provider_type`, `three_element_conjunctive_test`, `binding_on_registrar`, `mandatory_submission_for_registrant`, `complainant_must_have_trademark`, `panel_decides`, `arbitration_rules_apply`, `scope_ccTLD_only`

**Procedural Similarity (8 attributes):**
`response_deadline_days`, `panel_decision_days`, `single_member_panel_available`, `three_member_panel_available`, `complainant_can_select_size`, `respondent_can_select_size`, `filing_method_online`, `registrar_lockdown_during_proceeding`

**Outcome Similarity (8 attributes):**
`remedy_transfer`, `remedy_cancellation`, `court_appeal_available`, `mutual_jurisdiction_clause`, `remedy_financial_penalty`, `remedy_costs_awarded`, `default_decision_if_no_response`, `implementation_waiting_period_days`

**Conceptual Coverage (7 attributes):**
`bad_faith_factors_enumerated`, `legitimate_interest_defenses_listed`, `bona_fide_offering_defense`, `commonly_known_by_name_defense`, `noncommercial_fair_use_defense`, `reverse_domain_hijacking_provision`, `abuse_of_process_provision`

Each attribute is scored 0.0 / 0.5 / 1.0 by the LLM with a brief justification. Attributes where the LLM confidence is below 0.6 are flagged for review. The LLM uses grammar-constrained JSON output (`format: "json"`, temperature=0.0) to prevent parse failures on structured extraction.

#### Agent 6: Comparison Agent (`agents/comparison.py`)

Computes the **Multi-Dimensional Convergence Score (MDCS)**:

```
MDCS_raw = 0.35·FE + 0.25·PS + 0.20·OS + 0.10·CC + 0.10·NF

MDCS = MDCS_raw × mechanism_penalty
```

**Dimension weights (v2.0):**

| Dimension | Weight | Justification |
|-----------|--------|---------------|
| Functional Equivalence (FE) | 0.35 | Mechanism type is the most legally determinative factor |
| Procedural Similarity (PS) | 0.25 | Timelines and panel structure drive due process equivalence |
| Outcome Similarity (OS) | 0.20 | Available remedies determine practical utility |
| Conceptual Coverage (CC) | 0.10 | Blend of semantic section coverage + attribute coverage |
| Normative Force (NF) | 0.10 | Deontic profile (SHALL/MAY/MUST_NOT) captures binding obligation density |

**CC dimension** blends two signals:
- `semantic_cc`: LaBSE coverage_ratio × direct_mean_score from the section mapper
- `attr_cc`: Average attribute match across the 7 CC-specific attributes from the extractor
- Final CC = 0.6 × semantic_cc + 0.4 × attr_cc

**NF dimension:** Euclidean distance between the deontic frequency vectors [SHALL, MAY, MUST_NOT] of both documents, converted to similarity via `NF = 1 − distance`.

**Mechanism Guard:** Before scoring FE, applies ground-truth mechanism overrides from `KNOWN_MECHANISMS`. For a judicial mechanism country, the attributes `dispute_provider_type="court"`, `panel_decides=False`, `arbitration_rules_apply=False` are forced — regardless of what the LLM extracted. This prevents LLM hallucination from inflating FE scores for judicial systems. When a cross-mechanism pair is detected, applies a **×0.85 penalty** to MDCS_raw.

**False Positive Rate (FPR):** Computes `FPR = max(0, wang_cosine − MDCS)`. If FPR > 0.20, the pair is flagged as a **semantic false positive** with severity classification — the core fix for the Dominica-USA problem.

#### Agent 7: Reasoning Agent (`agents/reasoning.py`)

Generates a natural language explanation for each pair result using `llama3.1:8b`. The prompt includes:
- Both countries, their legal systems, and mechanism types
- All five MDCS dimension scores with sub-attribute breakdowns
- Whether the mechanism guard fired, and what penalties were applied
- FPR flag and severity if applicable
- Convergence tier (structural divergence → strong convergence)

The output is a 3–5 sentence narrative that references specific legal attributes to explain the score. Cached alongside the MDCS result so repeated runs serve the explanation instantly.

---

## 4. Multi-Layer Caching Architecture

A critical engineering contribution is the **four-layer SQLite cache** (`core/cache.py`) that makes large batch runs tractable:

| Layer | Table | Key | Content |
|-------|-------|-----|---------|
| 1 | `pair_results` | SHA-256(sorted URLs + model_version) | MDCS result JSON + explanation |
| 2 | `document_texts` | SHA-256(URL) | raw_text, clean_text, language, deontic profile |
| 3 | `document_sections` | SHA-256(URL) + parser_version | 11-section dict |
| 4 | `document_embeddings` | SHA-256(URL) + "labse_v1.1" | {label: np.ndarray} pickle |

In the 55-pair batch over 11 countries, each document appears in exactly 10 pairs. Without caching, document processing (fetch + translate + parse + embed) would be repeated 10 times per document. With the cache:
- **Layer 2** eliminates redundant fetches and translation (expensive for non-English docs)
- **Layer 3** eliminates redundant LLM parser calls (Pass 3 takes ~60s per document)
- **Layer 4** eliminates redundant LaBSE encoding (GPU/CPU time for 10 sections × 768 dims)
- **Layer 1** enables instant re-runs: the full 55-pair batch completes in under 5 seconds from warm cache

The cache uses `PARSER_VERSION = "v1.1"` as a composite key suffix for layers 3 and 4, ensuring that updating parser logic automatically invalidates stale section/embedding caches without requiring manual cleanup.

---

## 5. The Dominica-USA Fix in Detail

### Previous Semester Result (Wang-style cosine)
```
Dominica vs USA:  cosine similarity = 0.58  →  "moderate convergence"
```
This was flagged as suspicious but had no principled mechanism to detect or penalize it.

### MALDCA Result
```
Dominica vs USA:  MDCS = 0.3933  →  "limited convergence"
  FE  = 0.200  (mechanism mismatch: court vs. administrative_body)
  PS  = 0.575  (some procedural overlap in timelines)
  OS  = 0.600  (transfer/cancellation available in both)
  CC  = 0.351  (low conceptual coverage — Dominica lacks bad_faith enumeration)
  NF  = 0.938  (similar SHALL/MAY density)
  Mechanism guard fired: ×0.85 penalty applied
  FPR = 0.1872  (wang_cosine 0.5805 >> MDCS 0.3933)
```

**Why FE dropped to 0.200:** The mechanism override forced `panel_decides=False`, `arbitration_rules_apply=False`, `dispute_provider_type="court"` for Dominica. Against USA's administrative panel attributes (`panel_decides=True`, `arbitration_rules_apply=True`, `dispute_provider_type="administrative_body"`), FE = 0.200 — correctly reflecting a fundamental structural mismatch.

**Why FPR = 0.1872 is significant:** Wang's cosine similarity of 0.5805 would have placed this pair in the "partial convergence" tier. MALDCA's MDCS of 0.3933 places it in "limited convergence." The FPR of 0.187 correctly identifies that surface vocabulary similarity is misleading here — both documents talk about domain names, registrants, and dispute resolution, but in completely different legal frameworks.

### The UAE-Poland Validation

A similar false-positive risk existed for UAE vs. Poland (UAE: administrative; Poland: judicial):

```
UAE vs Poland:  Pre-fix MDCS = 0.4546  (before mechanism overrides)
UAE vs Poland:  Post-fix MDCS = 0.3359  (structural divergence)
  FE dropped:  0.750 → 0.100  (mechanism override applied to both sides)
  Mechanism guard fired
```

The pre-fix score of 0.4546 would have been interpreted as partial convergence. The corrected score of 0.3359 correctly places UAE-Poland in structural divergence, consistent with their fundamentally different legal architectures.

---

## 6. Results

### 6.1 Full 11×11 MDCS Matrix

Analysis of 55 country pairs across 11 jurisdictions (Australia, Canada, Dominica, Ireland, Italy, Netherlands, Poland, Taiwan, UAE, UK, USA). All scores are MDCS ∈ [0, 1].

```
           AUS    CAN    DOM    IRL    ITA    NLD    POL    TWN    UAE    UK     USA
Australia 1.000  0.681  0.442  0.706  0.641  0.661  0.325  0.682  0.639  0.656  0.681
Canada    0.681  1.000  0.428  0.717  0.639  0.664  0.385  0.587  0.725  0.686  0.721
Dominica  0.442  0.428  1.000  0.402  0.494  0.373  0.496  0.456  0.408  0.391  0.393
Ireland   0.706  0.717  0.402  1.000  0.599  0.705  0.361  0.615  0.747  0.757  0.787
Italy     0.641  0.639  0.494  0.599  1.000  0.581  0.341  0.636  0.588  0.560  0.604
Nether.   0.661  0.664  0.373  0.705  0.581  1.000  0.373  0.671  0.673  0.678  0.664
Poland    0.325  0.385  0.496  0.361  0.341  0.373  1.000  0.280  0.336  0.329  0.372
Taiwan    0.682  0.587  0.456  0.615  0.636  0.671  0.280  1.000  0.616  0.591  0.574
UAE       0.639  0.725  0.408  0.747  0.588  0.673  0.336  0.616  1.000  0.722  0.766
UK        0.656  0.686  0.391  0.757  0.560  0.678  0.329  0.591  0.722  1.000  0.763
USA       0.681  0.721  0.393  0.787  0.604  0.664  0.372  0.574  0.766  0.763  1.000
```

### 6.2 Convergence Tier Distribution (55 pairs)

| Tier | MDCS Range | Count | Pairs |
|------|-----------|-------|-------|
| Strong convergence | ≥ 0.80 | 0 | — |
| Moderate convergence | 0.65–0.79 | 22 | 40% |
| Partial convergence | 0.50–0.64 | 13 | 24% |
| Limited convergence | 0.35–0.49 | 14 | 25% |
| Structural divergence | < 0.35 | 5 | 9% |

### 6.3 Cluster Analysis

**Cluster 1 — Common-Law Administrative Core (MDCS 0.72–0.79):**  
Ireland, UK, USA, UAE, Canada form a tight cluster of common-law or administratively aligned systems with UDRP-modeled NDRPs. Top pairs:
- Ireland ↔ USA: **0.787** (both modeled directly on ICANN UDRP; shared FE=0.85, OS=0.875)
- UK ↔ USA: **0.763** (Nominet DRS closely mirrors UDRP panel structure)
- Ireland ↔ UK: **0.757** (near-identical administrative panel frameworks)
- UAE ↔ USA: **0.766** (ADRP strongly UDRP-derived despite civil-mixed legal system)

**Cluster 2 — Civil-Law Administrative Systems (MDCS 0.58–0.71):**  
Netherlands, Italy, Taiwan, and Australia show partial convergence with the core cluster. All are administrative mechanisms but with civil-law procedural influences or regional adaptations:
- Australia scores 0.68 with the common-law core (AUDRP is explicitly UDRP-derived)
- Netherlands (civil law) still scores 0.66–0.71 — SIDN's policy closely follows UDRP structure
- Taiwan scores 0.57–0.68 — TWNIC UDRP adaptation with some procedural departures
- Italy scores 0.56–0.64 — Registro.it guidelines-based format reduces alignment

**Cluster 3 — Judicial Outliers (MDCS 0.28–0.50):**  
Poland and Dominica are isolated from all administrative systems. Poland is the most divergent country in the corpus, with its lowest pair being Poland ↔ Taiwan at **0.2802** — the lowest score in the entire 55-pair matrix. Dominica scores consistently in the 0.39–0.50 band against administrative systems due to mechanism guard penalties.

Notably, **Poland ↔ Dominica = 0.4960** — the highest score for both countries — because both are judicial outliers that share procedural vocabulary around court proceedings, even though their legal systems are otherwise very different (civil vs. common law).

### 6.4 Mechanism Guard and FPR Statistics

- **18 pairs (33%) triggered the mechanism guard** — all involving Poland or Dominica against administrative-mechanism countries
- **4 pairs flagged as semantic false positives** (FPR > 0.20):
  - Poland ↔ Taiwan: FPR = 0.2224 (wang_cosine 0.503, MDCS 0.280)
  - Australia ↔ Poland: FPR = 0.2429 (wang_cosine 0.568, MDCS 0.325)
  - Poland ↔ UK: FPR flagged
  - Poland ↔ USA: FPR flagged
- In every flagged case, Wang's cosine similarity would have **over-estimated convergence by 0.15–0.25 MDCS points**

### 6.5 Selected Dimension-Level Results

| Pair | FE | PS | OS | CC | NF | MDCS | Note |
|------|----|----|----|----|----|----|------|
| Ireland ↔ USA | 0.85 | 0.70 | 0.87 | 0.73 | 0.95 | 0.787 | Top pair — near-identical UDRP models |
| UAE ↔ USA | 0.80 | 0.60 | 0.89 | 0.64 | 0.94 | 0.766 | High OS: same remedy set |
| Netherlands ↔ Ireland | 0.70 | 0.65 | 0.75 | 0.68 | 0.95 | 0.705 | Civil law NL aligns well functionally |
| Australia ↔ Taiwan | 0.60 | 0.55 | 0.80 | 0.77 | 0.97 | 0.682 | High CC: both enumerate bad-faith factors |
| Italy ↔ Taiwan | 0.55 | 0.65 | 0.75 | 0.39 | 0.93 | 0.636 | Low CC: Italy guidelines format lacks coverage |
| Dominica ↔ USA | 0.20 | 0.58 | 0.60 | 0.35 | 0.94 | 0.393 | Guard fired; FPR=0.187 |
| Poland ↔ Taiwan | 0.10 | 0.58 | 0.20 | 0.15 | 0.96 | 0.280 | Lowest pair; FPR=0.222 |

### 6.6 Normative Force Patterns

NF scores are uniformly high (0.88–0.99) across all pairs — indicating that all NDRP documents share similar deontic obligation density regardless of legal system. This is expected: policy documents in all languages use strong modal obligation language. The NF dimension correctly contributes to convergence for cross-legal-system pairs without inflating the overall score, since the 0.10 weight prevents it from masking substantive differences in FE and OS.

---

## 7. Novelty and Contributions

### 7.1 Multi-Dimensional Convergence Score (MDCS)

Prior work used a single cosine similarity score. MDCS decomposes legal convergence into five semantically meaningful dimensions, each independently interpretable. A researcher can now ask: "Do these two countries converge procedurally but diverge functionally?" — a question cosine similarity cannot answer.

### 7.2 Mechanism-Aware Scoring with Ground-Truth Override

The mechanism guard is the primary technical fix for the Dominica-USA false positive. By combining:
1. A curated ground-truth `KNOWN_MECHANISMS` dictionary
2. LLM-extracted `dispute_mechanism_type` as fallback
3. Hard attribute overrides before FE scoring
4. A ×0.85 cross-mechanism penalty

...the system produces principled penalization that cannot be gamed by surface vocabulary overlap.

### 7.3 Semantic False Positive Rate (FPR) Detection

`FPR = max(0, wang_cosine − MDCS)` is a novel diagnostic that quantifies how much a naive similarity approach over-estimates convergence for a given pair. FPR > 0.20 triggers a flag with severity classification. This makes the system self-auditing: it can identify which pairs Wang et al. would have mis-classified and by how much.

### 7.4 Multilingual Deontic Extraction on Native Text

Deontic keywords (SHALL/MAY/MUST_NOT) are applied to the **original language text** before translation, using language-specific keyword lists for 8 languages. Applying deontic extraction after translation would introduce errors because translation models do not reliably preserve modal obligation strength (e.g., Dutch "dient" and "moet" can both translate to "must" but carry different legal weight in their original context).

### 7.5 Three-Pass Hierarchical Section Parser

The cascade of header regex → LaBSE semantic search → LLM extraction is novel in its design: it uses LLM capability only where cheaper methods fail, and validates LLM output by requiring verbatim overlap with the source document. This eliminates hallucinated section text while recovering sections that rule-based parsers miss in non-standard document formats (Italy's guidelines, Poland's court rules).

### 7.6 Cross-Lingual Section Alignment via LaBSE

Using LaBSE for section alignment means that Dutch sections in the Netherlands SIDN policy are aligned with English sections in the UDRP without requiring translation as a preprocessing step. This is a significant improvement over Wang et al.'s approach of translating all documents to English first, which introduces translation artifacts into the similarity computation.

### 7.7 Explainable Results via Reasoning Agent

Every pair result includes a natural language narrative grounded in extracted attributes. This is essential for a legal/policy research context where the score alone is insufficient — reviewers need to understand *why* two policies score as they do.

### 7.8 Production-Grade Multi-Layer Cache

The four-layer SQLite cache with version-keyed invalidation makes the system practical for iterative research: adding a new country requires only processing the new documents (Layer 2–4 miss), while all existing pairs are served from Layer 1 cache. The full 55-pair matrix regenerates in under 5 seconds from warm cache.

---

## 8. Why Agentic AI Outperforms Traditional NLP for this Task

| Capability | Traditional NLP (Wang et al.) | MALDCA Agentic Pipeline |
|------------|-------------------------------|------------------------|
| Score granularity | Single cosine score | 5 dimensions × sub-attributes |
| Mechanism awareness | None | Ground-truth override + guard |
| False positive detection | None | FPR metric + severity classification |
| Multilingual support | Translate-then-embed (lossy) | Native-language deontic + LaBSE cross-lingual |
| Explainability | None | LLM narrative per pair |
| Section alignment | Full-document embedding | LaBSE semantic section alignment |
| Attribute extraction | None | 44 binary/graded legal attributes |
| Caching/efficiency | N/A | 4-layer cache; O(n) not O(n²) processing |
| Failure detection | None | Hallucination filter; FPR flag; confidence thresholds |
| Extensibility | Re-run everything | Add country → only new pairs computed |

The agentic architecture is specifically suited to this problem because legal document comparison is **compositional**: the overall judgment depends on the outputs of multiple specialist analyses that cannot be collapsed into a single neural forward pass. LangGraph's stateful graph framework enforces the correct data flow, handles parallel parser execution with barrier synchronization, and provides the routing logic needed to skip cached sub-computations.

---

## 9. Technical Stack

| Component | Technology |
|-----------|-----------|
| Agent orchestration | LangGraph (LangChain) |
| LLM (extraction + reasoning) | Ollama `llama3.1:8b` (local, no API cost) |
| Cross-lingual embeddings | `sentence-transformers/LaBSE` |
| PDF extraction | `pdfplumber` |
| Translation | Helsinki-NLP `opus-mt-{lang}-en` (HuggingFace) |
| Language detection | `langdetect` |
| Caching | SQLite (4 tables, version-keyed) |
| Batch runner | Custom Python (`batch_run.py`) |
| Output formats | CSV (matrix + dimensions), JSON (full results), TXT (summary) |

---

## 10. Limitations and Future Work

**Limitations:**
1. `KNOWN_MECHANISMS` requires manual curation — an LLM-extracted mechanism type without ground-truth verification could fail for new countries with ambiguous document structure
2. LLM attribute extraction (llama3.1:8b local) has non-zero hallucination rate on legal text; higher-capability models (GPT-4, Claude) would improve extraction accuracy
3. The 44-attribute schema was designed for UDRP-adjacent policies; applying MALDCA to non-ICANN dispute frameworks (e.g., WIPO arbitration, UNCITRAL rules) would require schema extension
4. Weight sensitivity analysis (bounds defined in `WEIGHT_SENSITIVITY_BOUNDS`) has not been formally evaluated — a robustness study varying weights within bounds is needed

**Future Work:**
1. Extend corpus to all 10 Wang et al. countries (India, Malaysia, Turkey not yet included)
2. Add WIPO UDRP case outcome data to validate whether high MDCS predicts consistent ruling patterns across jurisdictions
3. Fine-tune a legal-domain attribute extractor on annotated NDRP text to reduce LLM hallucination rate
4. Build an interactive dashboard for side-by-side pair comparison with section-level drill-down

---

## 11. Conclusion

MALDCA demonstrates that agentic AI — where specialist agents collaborate through a shared typed state — fundamentally outperforms monolithic NLP similarity approaches for multi-dimensional legal document comparison. By decomposing the problem into ingestion, parsing, alignment, extraction, scoring, mechanism-awareness, and reasoning, the pipeline produces scores that are accurate, explainable, and self-auditing.

The core result of this semester is the principled resolution of the Dominica-USA false positive that plagued the previous semester's cosine-similarity approach. MALDCA's mechanism guard, combined with the FPR detector, correctly classifies Dominica (judicial) and Poland (judicial) as structurally divergent from the administrative-mechanism majority — a result that aligns with legal reality and contradicts Wang et al.'s surface-similarity findings.

Across 11 countries and 55 pairs, MALDCA reveals a three-tier convergence landscape: a common-law administrative core (Ireland, UK, USA, UAE, Canada) with MDCS 0.72–0.79; a civil-law administrative periphery (Netherlands, Australia, Taiwan, Italy) with MDCS 0.58–0.68; and judicial outliers (Poland, Dominica) that are structurally divergent from all administrative systems, with MDCS 0.28–0.50. No country pair achieves "strong convergence" (≥ 0.80), suggesting that even the most UDRP-aligned NDRPs retain meaningful local departures — a finding with direct implications for forum shopping risk assessment in international domain name disputes.

---

## Appendix A: MDCS Weight Justification

| Dimension | Weight | Legal Rationale |
|-----------|--------|----------------|
| Functional Equivalence | 0.35 | The dispute mechanism type (administrative vs. judicial) is the single most determinative factor for whether two policies can be considered equivalent. An administrative panel decision and a court judgment have different enforceability, appeal paths, and due process requirements. |
| Procedural Similarity | 0.25 | Response deadlines, panel composition rules, and filing procedures directly affect whether a complainant in one jurisdiction could predict the experience in another — the core of procedural harmonization. |
| Outcome Similarity | 0.20 | Whether transfer, cancellation, financial penalties, and costs are available determines the practical utility of a policy for trademark holders. |
| Conceptual Coverage | 0.10 | Semantic section coverage measures structural completeness. Policies that address more of the 11 canonical sections are more comprehensive but comprehensive coverage alone does not equal functional equivalence. |
| Normative Force | 0.10 | Deontic density (SHALL/MAY/MUST_NOT ratios) captures binding obligation strength. High normative force similarity means both documents make similar legal commitments, but this is a surface-level signal subordinate to mechanism type. |

## Appendix B: Country-Level Profile Summary

| Country | Mechanism | Legal System | Language | Doc Type | Mean MDCS |
|---------|-----------|-------------|----------|----------|-----------|
| Ireland | Administrative | Common Law | EN | Policy | 0.653 |
| UK | Administrative | Common Law | EN | Policy | 0.651 |
| USA | Administrative | Common Law | EN | Policy | 0.649 |
| UAE | Administrative | Mixed | AR | Policy | 0.641 |
| Canada | Administrative | Mixed | EN | Policy | 0.638 |
| Netherlands | Administrative | Civil Law | NL | Regulations | 0.622 |
| Australia | Administrative | Common Law | EN | Rules | 0.618 |
| Taiwan | Administrative | Civil Law | EN (trans.) | Policy | 0.581 |
| Italy | Administrative | Civil Law | IT | Guidelines | 0.572 |
| Dominica | Judicial | Common Law | EN | Policy | 0.424 |
| Poland | Judicial | Civil Law | PL | Rules | 0.348 |

*Mean MDCS computed over all pairs involving that country (excluding self-pair).*

---

*Report compiled from MALDCA pipeline results — 55 pairs, 11 countries, model version v2.0, parser version v1.1.*  
*Pipeline runtime: ~48 minutes for all 27 new pairs; <5 seconds from warm cache.*

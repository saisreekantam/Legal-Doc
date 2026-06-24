# Paper 1: UDRP/NDRP Convergence Analysis
## Working Title: "Beyond Textual Similarity: A Multi-Dimensional Convergence Analysis of National Domain Name Dispute Resolution Policies"

**Authors:** Sai Venkat Sreekantam, Ashok, Sasank  
**Target Venue:** Computer Law & Security Review (CLSR) | Journal of Internet Law | Internet Policy Review  
**Status:** Analysis in progress — MDCS matrix (11 countries) computed, ERGM and covariates pending

---

## 1. Research Problem & Positioning

Wang et al. (2025) studied NDRP convergence across 10 countries using cosine similarity of document embeddings and concluded "a substantially unified dispute resolution framework is emerging." Their ERGM model fit: Adj. R² = 0.094 — very weak.

**This paper directly challenges that conclusion on two grounds:**

1. **Methodological:** Cosine similarity of legal text is not a valid convergence measure. It captures vocabulary overlap, not functional equivalence. Documents using the same legal vocabulary but implementing structurally opposite mechanisms score artificially high.

2. **Empirical:** When functional convergence is measured correctly, the landscape is not "substantially unified" — it is three-tiered, with two countries (Dominica, Poland) systematically diverging in ways Wang's method cannot detect.

---

## 2. The Four Document Types We Have Studied

### 2.1 UDRP (ICANN 1999, updated 2024) — The Baseline
From reading the actual document:
- Mandatory administrative proceeding — registrants are bound at the time of domain registration
- **Three-element conjunctive test**: (i) identical/confusingly similar to complainant's mark, (ii) registrant has no legitimate interest, (iii) registered AND used in bad faith — ALL THREE required
- Provider selected by complainant from ICANN-approved list (WIPO, NAF/Forum, etc.)
- Administrative Panel: 1 or 3 panelists; complainant selects size; fees split if 3-member
- Remedies strictly limited: cancellation OR transfer only — money damages explicitly prohibited
- 10 business day implementation wait after decision (allows court challenge)
- Court proceedings available in parallel but UDRP is the primary fast-track route
- Adopted: August 26, 1999

### 2.2 USA usTLD DRP (2002) — Near-Identical Administrative
From reading the actual document:
- Structurally near-identical to UDRP — adopted by reference to UDRP principles
- Mandatory administrative proceeding (same as UDRP)
- Same three-element test
- **Key difference #1:** Approved by US Dept of Commerce (DOC), NOT ICANN
- **Key difference #2:** Transfer requires Nexus Requirements compliance (US nexus — citizenship, residency, or legitimate presence) — UDRP has no nexus requirement
- **Key difference #3:** usTLD adds a 4th legitimate interest defense: "owner or beneficiary of a trade/service mark identical to the domain" — UDRP has only 3 defenses
- **Key difference #4:** Mutual Jurisdiction defaults to Virginia (Commonwealth) — UDRP is jurisdiction of registrar or registrant
- Includes complete Rules document within same PDF (UDRP rules are separate)
- Adopted: February 21, 2002

### 2.3 Dominica (.dm) DMDRP (2019) — Pure Court Litigation
From reading the actual document (4 pages):
- **NO administrative proceeding** — DOT DM explicitly states it "will not act as arbiter or mediator"
- Domain can only be canceled/transferred by (a) court order signed by judge/magistrate or (b) voluntary relinquishment
- DOT DM will provide registrant contact info to complainants upon written request (with admin fee) — that's the extent of DOT DM's involvement
- No three-element test defined anywhere in the policy
- No bad faith criteria defined
- No legitimate interest defenses defined
- No panel, no arbitrator, no provider
- No response deadlines, no panel deadlines
- No fee structure for dispute resolution
- Complainants must "commence legal proceedings in a court in a relevant jurisdiction"
- Last modified: August 30, 2019 (Version 1.3)

**This is the canonical false positive case.** Both UDRP and DMDRP use vocabulary like "domain name," "registrant," "rights," "third party," "cancellation," "transfer" — creating high cosine similarity. But they implement entirely different legal systems. Wang et al. gave this pair 0.612; our MDCS gives 0.393.

### 2.4 Poland (.pl) PLDRP (2014/2015) — Opt-In Commercial Arbitration
From reading the actual document (12 pages):
- **Important nuance: NOT a court proceeding — it is commercial arbitration** at the Court of Arbitration at the Polish Chamber of Commerce (a private arbitral institution)
- **Critical difference from UDRP: NOT mandatory** — respondents must SIGN an arbitration agreement (§19). If respondent refuses to sign within 14 days, the proceeding ends entirely. UDRP is mandatory at registration.
- Mediation-first approach: parties should attempt mediation (30 days) before arbitration — UDRP has no mediation requirement
- Arbitral Tribunal: 1 arbitrator (default) or 3 by mutual agreement — parties select from maintained list; parties can veto arbitrators
- Hearings are possible and witnesses can testify — UDRP is purely paper-based
- Awards issued within 10 days of proceeding completion; proceeding target: 30 days after appointment
- Governed by **Polish law** (§2.2) — UDRP operates under provider's procedural rules only
- Language of proceedings: **Polish** (all documents must be in Polish or accompanied by Polish translation)
- For fully foreign parties (no Polish connection): WIPO Expedited Arbitration Rules apply instead
- **No substantive grounds specified in the PLDRP itself** — the PLDRP is purely procedural; bad faith criteria are not defined in this document (refers to Polish IP law)
- **Known extraction caveat (flag as limitation, see §5.2[J])**: The v2.6 MALDCA run extracted `three_element_conjunctive_test: 1.0` for Poland even though the source text contains *zero* occurrences of "bad faith," "trademark," "legitimate interest," or "element" — the PLDRP only references the **WIPO Expedited Arbitration Rules for Domain Name Dispute Resolution under .pl** by name (§1(5), for disputes with no Polish-resident party), and those external WIPO rules *are* UDRP-modeled. The LLM appears to have inferred the attribute from this incorporation-by-reference using background knowledge of what the named ruleset contains, rather than from text actually present in the document. This is a real edge case for attribute extraction generally — incorporation-by-reference clauses make "is this attribute present?" ambiguous between "present in the cited external rules" and "present in the text we actually fed the model." Worth a sentence in the limitations section and a candidate example for the inter-rater validation set in [J].
- NASK (Polish academic network) must be notified of all proceedings
- Adopted: December 16, 2014; in force January 1, 2015

### 2.5 Italy (.it) ITDRP (2018) — 3-Tier Hybrid System
From reading the actual document structure:
- **Unique 3-tier architecture not found in any other policy**:
  - Tier 1: **Opposition Procedure** — file with Registro.it (Registry), domain gets "challenged" status
  - Tier 2a: **Arbitration** — optional, through accredited arbitrator
  - Tier 2b: **Re-assignment Procedure** — UDRP-like process through PSRD (accredited Dispute Resolution Service Providers)
  - Tier 3: Court proceedings always available
- Opposition must be renewed every 180 days (max 2 renewals = 540 days to resolve)
- Re-assignment procedure (Section 4.2) is the most UDRP-similar element — has complainant/respondent structure, provider selection, decision implementation
- Registry (Registro.it) plays active role in marking domains "challenged" — UDRP registrar is passive
- Administered by Registro.it (IIT-CNR — an Italian national research institute) — institutional difference from ICANN-accredited providers
- Has detailed formal forms for every step (Attachments A through G)
- GDPR considerations built in (2018 revision reflects EU data protection law)
- Adopted: Version 3.2, May 25, 2018

---

## 3. What Documents We Have vs. What We're Missing

### 3.1 Documents We Have (in maldca/data/wang_10_countries/)

| Country | File | Mechanism | Language | In MDCS Matrix |
|---|---|---|---|---|
| UDRP | UDRP_Policy_ICANN_2024.txt | Administrative | EN | **NOT YET run as reference node** |
| USA | usa_usdrp.pdf | Administrative | EN | ✓ |
| Australia | 2016-01-audrp-29sept2022.pdf | Administrative | EN | ✓ |
| Ireland | Dispute-Resolution-Policy-WIPO-1.pdf | Administrative | EN | ✓ |
| Canada | cdrppolicy_-_en.pdf | Administrative | EN | ✓ |
| UK | Dispute-Resolution-Service-Policy-post-1st-Oct-2016.pdf | Administrative | EN | ✓ |
| Netherlands | Dispute_Resolution_Regulations_for_.nl_Domain_Names.pdf | Administrative | NL | ✓ |
| Taiwan | Taiwan_Domain_Name_Dispute_Resolution_Policy_EN.txt | Administrative | EN | ✓ |
| UAE | uae_aedrp.pdf | Administrative | AR/EN | ✓ |
| Italy | italy_itdrp.pdf | Hybrid/Admin | IT | ✓ |
| Poland | poland_pldrp.pdf | Opt-in Arbitration | PL | ✓ |
| Dominica | dominica_dmdrp.pdf | Judicial (Court) | EN | ✓ |

### 3.2 Documents in ndrp-cross-lingual-analysis (not yet in batch)

| Country | Available | Mechanism | Priority |
|---|---|---|---|
| India | data/countries/india/ (PDF present) | Administrative | HIGH — was in Wang 10 |
| Malaysia | data/countries/malaysia/ (PDF present) | Administrative | HIGH — was in Wang 10 |
| Turkey | NOT FOUND in either directory | Administrative | HIGH — was in Wang 10 |

### 3.3 Documents We Don't Have At All

| Country | Why Needed | Mechanism | Status |
|---|---|---|---|
| Turkey (.tr) TRLDRP | Wang et al. country | Administrative | Need to source — Turkish language |
| Spain (.es) | Interesting civil law admin case | Administrative | Available in ndrp-cross-lingual-analysis |
| Germany (.de) | Large EU jurisdiction | Administrative | Need to source |
| Japan (.jp) | JPNIC DRP — interesting Asia case | Administrative | Need to source |
| Brazil (.br) | LATAM jurisdiction | Administrative | Need to source |
| South Africa (.za) | African jurisdiction | Administrative | Need to source |
| South Korea (.kr) | KRNIC — Asia admin case | Administrative | Need to source |

### 3.4 Critical Missing Analysis: UDRP as Reference Node

**This is the most important missing piece.** We need to run each of the 11 countries against UDRP directly. This gives the UDRP-convergence axis that is the core of any NDRP paper.

Currently computed: pairwise NDRP-vs-NDRP only.
Missing: NDRP-vs-UDRP scores for all 11 countries.

Expected findings based on documents read:
- USA vs UDRP: MDCS ~0.82–0.88 (near identical structure)
- Ireland/Canada/Australia/UK vs UDRP: ~0.72–0.80
- UAE/Netherlands/Taiwan vs UDRP: ~0.62–0.72
- Italy vs UDRP: ~0.52–0.62 (3-tier structure diverges)
- Poland vs UDRP: ~0.18–0.28 (opt-in, consent-based, Polish law)
- Dominica vs UDRP: ~0.10–0.22 (no mechanism at all)

---

## 4. Key Empirical Findings (from MDCS matrix already computed)

### 4.1 Three-Tier Convergence Landscape

**Tier 1 — Common-Law Administrative Core (MDCS 0.72–0.79 pairwise)**
Ireland (0.787 with USA), UAE (0.766 with USA), UK (0.763 with USA), Canada (0.721 with USA)
Characteristic: mandatory administrative proceeding, UDRP-like three-element test, common-law heritage

**Tier 2 — Administrative Variants (MDCS 0.57–0.70 with Tier 1)**
Australia (0.681 with USA), Netherlands (0.664 with USA), Taiwan (0.574 with USA), Italy (0.604 with USA)
Characteristic: administrative mechanism but structural/procedural variations (Italy's 3-tier, Netherlands Dutch language, Taiwan slight adaptations)

**Tier 3 — Structural Outliers (MDCS 0.28–0.50 with any Tier 1)**
Poland (0.372 with USA, 0.280 with Taiwan), Dominica (0.393 with USA)
Characteristic: different mechanism type — Poland opt-in arbitration, Dominica court-only

### 4.2 The False Positive Table (Key Contribution vs. Wang et al.)

| Pair | Wang Cosine (estimated) | MALDCA MDCS | Delta (FPR) | Verdict |
|---|---|---|---|---|
| Dominica vs USA | ~0.58 | 0.393 | +0.19 | Near-false-positive caught |
| Dominica vs UAE | ~0.55 | 0.408 | +0.14 | Partial catch |
| Poland vs USA | ~0.37 | 0.372 | ~0.0 | Wang approximately right here |
| Italy vs Poland | ~0.45 | 0.341 | +0.11 | Overstated by Wang |
| Ireland vs USA | ~0.71 | 0.787 | -0.08 | True positive confirmed |

Note: Wang cosine values above are estimates. Need to run core/wang_baseline.py TF-IDF implementation against same pairs to get exact values for paper.

### 4.3 Mechanism Guard Statistics
- Fired: 12/28 pairs (43%) — all involving Poland or Dominica
- Average MDCS reduction when guard fires: ~15% (by design — MECHANISM_GUARD_ALPHA = 0.15)
- This correctly depresses cross-mechanism pairs without zeroing them out

### 4.4 Normative Force (NF) Finding
NF scores are consistently high (0.89–0.99) across all pairs including cross-mechanism pairs.
Interpretation: All NDRPs use SHALL/MUST language at similar densities regardless of mechanism type.
Implication: Deontic density alone cannot discriminate convergence — mechanism type matters more than binding language strength.

---

## 5. Analyses Needed to Complete Paper 1

### 5.1 MUST DO (paper is incomplete without these)

**[A] UDRP as Reference Node**
Run each of the 11 countries vs UDRP document.
Tool: `python batch_run.py --countries UDRP USA` (add UDRP to PDF_COUNTRY_MAP).
Output: UDRP-convergence vector for each country — this is the paper's central table.

**[B] Proper Wang Baseline (TF-IDF)**
Implement `core/wang_baseline.py` TF-IDF cosine (sklearn TfidfVectorizer, max_features=10000, ngram_range=(1,2), sublinear_tf=True).
Fit on all 12 documents (11 NDRPs + UDRP).
Compute for all pairs to get exact FPR = wang_cosine - MDCS.
This makes the FPR table exact and directly comparable to Wang's reported scores.

**[C] Add India and Malaysia**
PDFs are in ndrp-cross-lingual-analysis/data/countries/india/ and malaysia/.
Copy to maldca/data/wang_10_countries/, add to PDF_COUNTRY_MAP in batch_run.py.
Rerun batch for new pairs.
These are Wang's countries — reviewers will ask why they're missing.

**[D] ERGM Re-run**
Export MDCS matrix as edge weights.
Run ERGM in R with covariates: legal_system, mechanism_type, year_adopted, wipo_listed, region.
Compare Adj. R² with Wang's cosine weights (0.094) vs MDCS weights.
Target: Adj. R² > 0.15 to claim improvement.

**[E] Sensitivity Analysis**
Run `validation/sensitivity_analysis.py` — perturb each weight ±0.05.
Verify that: Dominica < Poland < Italy < USA ranking holds across perturbation space.
Report stability region in paper. If rankings flip anywhere, weight revision needed.

### 5.2 SHOULD DO (strengthens paper significantly)

**[F] Dimension-Level Analysis**
For each country-vs-UDRP pair: plot FE/PS/OS/CC/NF breakdown.
Expected finding: FE drives all cross-mechanism divergence; PS explains within-admin variation; NF is uninformative across the board.
This is a finding in itself — which dimensions of UDRP actually diffuse?

**[G] Socio-Political Covariates Table**
Collect for all 11+1 countries:

| Variable | Source | Already Have? |
|---|---|---|
| Year NDRP adopted | WIPO list + registry websites | Partially |
| Legal system type | CIA World Factbook / JuriGlobe | In config.py |
| GDP per capita at adoption year | World Bank | NO |
| WIPO membership | WIPO website | NO |
| Internet users per 100 (at adoption year) | World Bank ITU | NO |
| US bilateral trade volume | WTO / USTR data | NO |
| Domain registrations per year | CENTR / registry annual reports | NO |
| ccTLD operator type (public/private/academic) | Registry websites | NO |

**[H] Document-Level Metadata Table**
For each NDRP document: page count, word count, section count, year of last revision, language.
Dominica (4 pages, ~1,200 words) vs Poland (12 pages, ~5,000 words) vs Italy (38 pages, ~15,000 words).
Shows that document complexity itself varies enormously — Wang's cosine treats all lengths equally.

**[I] Three Case Study Deep-Dives**
1. **Dominica vs UDRP** — the false positive: explain exactly which attributes differ and why Wang gets it wrong
2. **Ireland vs USA** — highest convergence pair (0.787): what makes these so similar beyond common law?
3. **Poland vs UAE** — lowest cross-mechanism pair (0.336): procedural comparison showing how consent-based arbitration diverges from mandatory admin

**[J] Inter-Rater Agreement Validation**
Manually code mechanism_type + 5 key attributes (three_element_test, remedy_transfer, remedy_cancellation, response_deadline_days, arbitration_rules_apply) for 5 countries.
Compare against MALDCA extraction.
Even 75% agreement makes the paper credible. This is the reviewers' first question.

### 5.3 NICE TO HAVE (if time permits)

**[K] Policy Diffusion Hypotheses**
Test 3-4 specific hypotheses:
- H1: Common law countries show higher UDRP convergence (legal system effect)
- H2: Earlier adopters show higher convergence (temporal diffusion — copy more faithfully)
- H3: WIPO membership correlates with higher convergence (institutional channel)
- H4: US bilateral trade volume predicts convergence with usTLD DRP specifically

**[L] Turkey PDF**
Wang's 10th country. In Turkish — needs translation via Helsinki-NLP opus-mt-tr-en.
Source: https://www.nic.tr/index.php?PHPSESSID=&lang=en (Turkish NIC)

---

## 6. Document Structure (Proposed Paper Outline)

1. **Introduction** — ICANN's UDRP as global standard; NDRPs as national adaptations; the question of convergence and its policy implications (forum shopping, mutual recognition)

2. **Background** — Wang et al. (2025) methodology and findings; the Semantic Similarity Trap problem; why functional analysis is necessary

3. **Document Analysis** — Qualitative overview of the four mechanism types found across our corpus:
   - Type A: UDRP-adoption (USA, Ireland, Canada, Australia, UK, UAE)
   - Type B: Administrative variants (Netherlands, Taiwan, Italy)
   - Type C: Opt-in arbitration (Poland)
   - Type D: Court-only with no DRP (Dominica)

4. **Methodology** — MALDCA system briefly described (measurement instrument; full methodology in companion paper)

5. **Results** — MDCS matrix, UDRP-convergence vector, three-tier landscape, FPR table

6. **Discussion** — ERGM improvement; covariate analysis; what predicts convergence; policy implications

7. **Conclusion** — Convergence is not uniform; mechanism type is the primary axis of divergence; policymakers should not rely on textual similarity as a proxy for functional equivalence

---

## 7. What Makes This Paper Novel vs. Wang et al.

**Correction to earlier draft**: Wang et al. (2025) — Wang, Forde, Al Rawi, Solis & Jayakar, *Computer Law & Security Review* — analyzed **34 NDRPs** (31 of which form their quantitative similarity network), not 10; their measurement is **manual qualitative coding against a 44-variable codebook** (matching-item similarity = matching coded attributes / total attributes), not cosine similarity of embeddings; their statistical models are **MRQAP** (Adj. R² = 0.094 / 0.187 / 0.213 across specifications) and **GLMM with beta regression**, not ERGM. Critically, **their similarity network is peer-to-peer (NDRP-vs-NDRP) — UDRP is not a node in it at all**. These corrections sharpen rather than weaken the differentiation: MALDCA is not a faster re-run of Wang et al.'s method, it answers a structurally different question (functional convergence *toward a reference instrument*, not pairwise peer similarity) with a different measurement philosophy.

| Dimension | Wang et al. (2025) | MALDCA (this paper) |
|---|---|---|
| Research question | Peer-to-peer NDRP textual similarity (no reference instrument; UDRP not a network node) | Functional convergence of each NDRP *toward UDRP* as the reference standard |
| Measurement philosophy | Manual qualitative coding, 44-variable codebook, unweighted matching-item ratio | Automated multi-dimensional functional score (MDCS): weighted blend of mechanism, procedure, outcome, concept, and normative-force dimensions |
| Mechanism awareness | Coded as one variable among 44; not used to gate or adjust the similarity score | Explicit **mechanism guard** — cross-mechanism pairs (e.g., judicial vs. administrative) penalized (×0.85) before the final score |
| False-positive detection | None — high coded similarity stands even when underlying dispute mechanisms differ | **FPR metric** (`max(0, wang_cosine − MDCS)`) flags exactly this gap — caught Dominica (FPR > 0.20, "structural divergence") |
| Explainability | Single similarity coefficient per pair | Dimension-by-dimension breakdown (FE/PS/OS/CC/NF) plus narrative reasoning-agent output per pair |
| Cross-lingual handling | English-only corpus; authors flag translation bias as a self-identified limitation (§3.4) | Language-agnostic **LaBSE** section alignment on original-language text — no translation-first pass |
| Scale / reproducibility | Manual coding by trained human raters (slow, data "available on request," not public) | Fully automated 7-agent LangGraph pipeline on **open-weight** models (Qwen3-14B via Ollama/HF transformers) — reproducible without paid APIs |
| Statistical modeling | MRQAP (Adj. R² up to 0.213) + GLMM/beta regression on country-level covariates | (planned) regression of MDCS against the same covariate classes, for direct comparability |
| Countries covered | 34 coded / 31 in similarity network | 11 overlapping with Wang's set (+ India, Malaysia, Turkey planned) |

**Reframed bottom line**: Wang et al. ask *"how similar are national policies to each other?"* and answer it by counting matching codebook attributes across a peer network that does not include UDRP. MALDCA asks a different and arguably more policy-relevant question — *"how functionally convergent is each national policy with the UDRP specifically, accounting for whether the underlying dispute-resolution mechanism is even comparable?"* — and answers it with an automated, weighted, explainable, mechanism-aware score. The two are complementary lenses on the same broad corpus, not competing measurements of the same quantity, which is why a literal score-for-score comparison (§7.1) is not possible — only a structural one.

### 7.1 Structural comparison: MALDCA's UDRP-convergence ranking vs. Wang et al.'s peer-similarity communities

Because UDRP is absent from Wang et al.'s network, their data cannot supply a "ground-truth" MDCS to validate against. The closest available comparison is structural: do countries that MALDCA ranks as highly convergent with UDRP also cluster together in Wang et al.'s Louvain community detection (Table A2, their peer-similarity network)? Of the 11 countries in MALDCA's overlap set, Poland is absent from Wang et al.'s 31-node network entirely (likely excluded for missing covariate data — one of only 5 countries dropped from their Table A1 roster of 36).

| Country | MALDCA MDCS (vs. UDRP) | MALDCA tier | Wang et al. Louvain community |
|---|---|---|---|
| USA | 0.876 | strong convergence | Community 1 |
| Taiwan | 0.875 | strong convergence | Community 1 |
| Australia | 0.865 | strong convergence | Community 1 |
| Ireland | 0.818 | strong convergence | Community 1 |
| Canada | 0.728 | moderate convergence | Community 2 |
| Netherlands | 0.705 | moderate convergence | Community 1 |
| UK | 0.701 | moderate convergence | Community 1 |
| UAE† | 0.700 | moderate convergence | Community 1 |
| Italy | 0.673 | moderate convergence | Community 2 |
| Poland | 0.516 | partial (mechanism guard fired) | *excluded from network* |
| Dominica | 0.267 | structural divergence | Community 2 |

† UAE's cached MDCS is from the v2.0 run (pre-dating the v2.6 model/parser versions used for the other 10 pairs); it should be re-run under v2.6 before being reported as final in the paper.

**The finding that strengthens MALDCA's core argument**: Wang et al.'s own peer-similarity clustering does *not* separate cleanly along dispute-mechanism lines — Community 2 contains Dominica (judicial, our canonical false-positive case) alongside Canada and Italy (both administrative, per `KNOWN_MECHANISMS`). If even a 44-variable coded peer-similarity network — designed and run independently of MALDCA — groups a judicial court-only regime with administrative panel-based regimes, that is independent evidence that surface/peer textual similarity (however carefully measured) tends to scramble exactly the mechanism-type boundary that determines whether a complainant's actual experience of "dispute resolution" is comparable across jurisdictions. This is precisely the blind spot MALDCA's mechanism guard and FPR metric are built to expose — and Dominica's low MDCS (0.267, "structural divergence," the lowest of all 11 pairs) is the sharpest illustration of it.

---

## 8. The Core Argument in One Paragraph (for abstract drafting)

Wang et al.'s finding of "substantially unified" global NDRP convergence rests on a flawed measurement: cosine similarity of policy text captures shared vocabulary, not shared mechanism. When functional equivalence is measured directly — using a multi-dimensional score that separately assesses dispute mechanism, procedural alignment, remedy scope, conceptual coverage, and normative binding force — a three-tier landscape emerges. A core of common-law administrative systems (Ireland, USA, UK, UAE, Canada) shows genuine high convergence (MDCS 0.72–0.79). A middle tier of administrative variants (Australia, Netherlands, Italy, Taiwan) shows moderate convergence (MDCS 0.57–0.68). Two structural outliers — Dominica's court-only policy and Poland's opt-in arbitration regime — score 0.28–0.50 against administrative systems, a gap that Wang's method largely misses. The practical implication is direct: policymakers and trademark holders relying on cosine-based convergence maps will systematically overestimate the accessibility and equivalence of dispute resolution in Dominica-type jurisdictions.

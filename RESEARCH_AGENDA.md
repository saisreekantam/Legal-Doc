# MALDCA Research Agenda — What the Paper(s) Should Cover

This doc lays out the full set of analyses available to us, organized into tracks, and recommends which belong in Paper 1 (convergence analysis), Paper 2 (methodology/architecture), or future work. It folds in everything Jayakar/Wang et al. (2025, *CLSR*) did — so we can either replicate it on our richer measurement, extend it, or explicitly position against it — plus analyses they did *not* do that our pipeline now makes possible.

Two reference axes run through everything below:
- **Axis 1 — Convergence-to-UDRP** (MALDCA's core question): how functionally close is each NDRP to the ICANN reference standard? *(Wang et al. did not ask this — UDRP is not a node in their network.)*
- **Axis 2 — Peer-to-peer NDRP similarity** (Wang et al.'s question): how similar is country X's policy to country Y's policy? *(This is what their 31-node Louvain network measures.)*

MALDCA can answer both — Axis 1 is what we've built; Axis 2 just requires running the same MDCS pipeline on country-vs-country pairs instead of country-vs-UDRP pairs. That reuse is the single highest-leverage extension available to us.

---

## Track A — UDRP Convergence Analysis (Axis 1) — ALREADY BUILT, EXPAND COVERAGE

**Status**: Done for 11 countries (USA, Canada, UAE, Australia, Ireland, UK, Netherlands, Italy, Taiwan, Poland, Dominica). This is MALDCA's headline contribution — a question Wang et al. never asked.

**What's left**:
- Re-run UAE on v2.6 (currently stale v2.0 cache) for full version consistency.
- Add India, Malaysia, Turkey (already in `KNOWN_MECHANISMS`/`KNOWN_LEGAL_SYSTEMS`/`KNOWN_LANGUAGES` — config is ready, just need source documents and a batch run) — brings us to 14, all administrative-leaning except Poland/Dominica, widening the legal-system and language spread (adds Hindi/English mixed, Bahasa Malaysia, Turkish).
- Possibly extend toward Wang's full 34-country roster opportunistically (Belgium, Kazakhstan, Iceland, Greece, South Africa, Serbia, Hong Kong, Vietnam, China, Finland, Israel, Slovenia, Algeria, Lithuania, Estonia, Mexico, Switzerland, Saudi Arabia, etc.) — even a partial expansion (say to ~20) meaningfully strengthens any regression/clustering work in Tracks C and F.

**Output**: §2/§4 of Paper 1 (already drafted), the MDCS ranking table, three-tier landscape narrative.

---

## Track B — Peer-to-Peer NDRP Similarity Network (Axis 2) — REPLICATE JAYAKAR ON OUR METHOD

This is the most direct "do what Jayakar did, but better" move, and the natural complement to Track A.

**What it is**: Run MALDCA's MDCS pipeline on country-vs-country pairs (e.g., USA-vs-Canada, Poland-vs-Italy, …) instead of country-vs-UDRP. For N countries that's N(N-1)/2 pairs — expensive at full scale (34 countries → 561 pairs), so we should:
1. Start with our existing 11 (55 pairs) — fully tractable in one batch run.
2. Build the same kind of weighted similarity network Wang et al. built (their Figure 1), but with **MDCS** as the edge weight instead of unweighted matching-item ratio / cosine similarity.
3. Run **Louvain community detection** on our network and directly compare our communities to Wang's Table A2 communities for the overlapping countries.

**Why this matters**: It turns our "structural comparison" in PAPER1 §7.1 (MDCS ranking vs. Wang's communities — an apples-to-oranges comparison) into an apples-to-apples one: *our* peer-similarity network vs. *their* peer-similarity network, both measuring the same Axis-2 quantity, but ours weighted/mechanism-aware and theirs unweighted/manually-coded. Differences in resulting community structure become directly attributable to measurement philosophy — a much stronger empirical claim than anything we can currently make.

**Output**: A new §(Paper 1 or Paper 2) — "Replicating Wang et al.'s Peer Network with a Richer Similarity Measure" — with a side-by-side community comparison and a discussion of which pairs/edges differ most and why (likely exactly the cross-mechanism pairs our guard targets).

---

## Track C — Predictor / Covariate Regression (replicate + extend Jayakar's MRQAP & GLMM)

Jayakar's Table 2 (MRQAP, Adj. R² 0.094–0.213) and Table 3 (GLMM/beta regression — significant predictors: Government Effectiveness, Control of Corruption, region, development status, legal-system match) are their headline statistical results. We should:

1. **Reproduce their regression on MDCS instead of their coded similarity score** — same predictor set (WGI Government Effectiveness & Control of Corruption, region, income/development classification, legal-system family from `KNOWN_LEGAL_SYSTEMS`, language). If MDCS is a better-fitting / more theoretically grounded dependent variable, our Adj. R² should be reportable against their 0.094–0.213 baseline directly — a concrete, numeric "our measurement explains more variance" claim (or, if it doesn't, an honest and still-interesting finding).
2. **Add predictors they didn't have**: dispute-mechanism type (administrative/judicial/hybrid — a categorical variable our pipeline produces natively via the mechanism guard), MDCS sub-dimension scores (FE/PS/OS/CC/NF) as separate DVs — does "Government Effectiveness" predict *procedural* convergence more than *normative* convergence? That's a finer-grained question than Jayakar could ask with a single aggregate score.
3. **MRQAP on the Track-B peer network** for a like-for-like replication of their Table 2 specifically.

**Output**: A genuinely novel empirical contribution — multi-dimensional regression that decomposes *which kind* of convergence each covariate predicts, something a single aggregate similarity score structurally cannot support.

---

## Track D — Mechanism-Type Typology & Cross-Mechanism Analysis

Wang et al. coded dispute-mechanism as one of 44 flat variables; we treat it as a first-class structural gate (`mechanism_guard.py`, ×0.85 penalty, `MECHANISM_KEYWORDS` classifier for administrative/judicial/hybrid).

**Analyses**:
- Build the explicit **typology table** (administrative / judicial / hybrid / opt-in-arbitration) across all countries in our corpus, with a short profile of each type's procedural shape.
- **Within-type vs. cross-type convergence**: do administrative-vs-administrative pairs cluster tightly (high MDCS, low FPR) while cross-type pairs systematically show the FPR gap? This is the empirical backbone of the mechanism-guard's justification — currently argued narratively (Dominica, Poland) but not yet shown as a systematic pattern across all pairs.
- **Guard-fired audit**: for every pair where the mechanism guard fires, report the raw MDCS, the penalized MDCS, and the FPR — a transparency table that doubles as an ablation (“what would the score look like without the guard?”).

**Output**: Strengthens the methodological case for the guard in Paper 2, and supplies the systematic evidence Track A currently only illustrates anecdotally.

---

## Track E — Temporal / Diachronic Analysis (Jayakar flagged this as their own gap — §3.4 limitation #4)

Table A1 gives effective years for all 36 NDRPs (2000–2021). Wang et al. explicitly say "no temporal dynamics analysis" was attempted. We can:
- Plot **MDCS-vs-UDRP convergence against policy adoption year** — is there a "wave" effect (early adopters look more UDRP-like because UDRP itself was new and dominant in 1999–2002; later adopters may show either stronger convergence — UDRP became the de facto template — or *more* divergence — local adaptation/backlash)?
- Cross-reference against UDRP's own 1999 adoption and any major amendments — is there a "pre-/post-UDRP-maturity" split in convergence scores by adoption year?
- This is explicitly a gap Wang et al. admit they didn't fill — claiming it gives us a clean, citable point of extension ("Wang et al. (2025, §3.4) identify temporal dynamics as unexplored; we address this directly using the effective-year metadata in their own Table A1").

**Output**: A short but high-novelty section that costs us nothing extra in pipeline runs (we already have the scores; we just need the year metadata, which Jayakar's own appendix supplies).

---

## Track F — Cross-Lingual / Translation-Bias Analysis (Jayakar flagged this too — §3.4 limitation #1)

Wang et al. ran an **English-only** analysis and explicitly worry about translation bias. MALDCA's whole cross-lingual design (LaBSE section alignment on original-language text, no translation-first pass, `DEONTIC_KEYWORDS` coded per-language for pl/nl/tr/ar/ms/it) exists specifically to avoid this. We can make that difference *measurable*:

- **Ablation**: run the same country pairs through a translation-first pipeline (translate → embed → compare, mirroring Wang et al.'s approach) vs. MALDCA's native LaBSE alignment, and quantify the divergence in resulting scores. Poland, Netherlands, Turkey, UAE, Malaysia, Italy, Taiwan are our non-English-source cases — exactly where this matters.
- Report which attributes/dimensions are most sensitive to translation noise (likely deontic-modal classification — "shall" vs. "may" — which is exactly what `DEONTIC_KEYWORDS` is designed to capture per-language before any translation occurs).

**Output**: Directly answers a limitation the source paper names itself — strong "related work, but we close this gap" framing for Paper 1 or Paper 2.

---

## Track G — Dimension-Level Decomposition & Profiling

MDCS's 5 sub-dimensions (FE 0.35 / PS 0.25 / OS 0.20 / CC 0.10 / NF 0.10) are something no prior aggregate-similarity measure can offer. Possible analyses:
- **Cluster countries by dimension *profile*** (vector of 5 sub-scores) rather than by aggregate MDCS — two countries with the same overall score (e.g., Netherlands 0.705 / UK 0.701) might get there via very different combinations (one high on procedure/low on outcome, the other the reverse). This produces a richer typology than a single ranked list.
- **Identify which dimension drives the largest variance** across the corpus — is convergence mostly a story about *functional equivalence* (FE, the heaviest-weighted dimension), or do countries diverge more on, say, *normative force* (NF — binding vs. advisory) while looking similar on procedure?
- **Sensitivity check**: re-rank countries under the `WEIGHT_SENSITIVITY_BOUNDS` extremes (already defined in `config.py`) — does the three-tier landscape (strong/moderate/structural-divergence) survive reasonable reweighting, or is it an artifact of the chosen 0.35/0.25/0.20/0.10/0.10 split? This is a natural robustness section reviewers will ask for.

**Output**: A genuinely new analytical capability that the paper can present as "things you simply cannot do with a single cosine-similarity number."

---

## Track H — Systematic False-Positive / Semantic-Mimicry Audit

Currently the FPR metric (`max(0, wang_cosine − MDCS)`, threshold 0.20) has caught Dominica as the headline example. We should turn this into a *systematic* finding rather than a single anecdote:
- Compute FPR for **every** pair in the corpus (both Track A UDRP-pairs and Track B peer-pairs) and report the full distribution — how many pairs cross the 0.20 "semantic false positive" threshold, and what do they have in common (mechanism mismatch? legal-system mismatch? language?).
- This is the empirical proof that "textual similarity overstates functional convergence" is a *general* phenomenon, not a cherry-picked Dominica story — which is the single strongest rebuttal to a "your one example is an outlier" review comment.

**Output**: A distribution plot + summary table that converts Dominica from "an example" into "the most extreme instance of a measurable, corpus-wide pattern."

---

## Track I — Validation Against Wang et al.'s Coded Data (gold-standard, contingent)

Their data-availability statement says coded data is obtainable from the corresponding author (Ryan Yang Wang, ywang4@lsu.edu) on request. If obtained:
- Run **inter-rater agreement** between MALDCA's automated attribute extraction and their human-coded 44-variable dataset (the codebook maps ~1:1 onto our attribute schema — noted in §5.2[J] of Paper 1) — e.g., Cohen's κ or Krippendorff's α per variable.
- This would be the single most credible validation MALDCA could have — "our automated agent agrees with trained human coders at level X" is a much stronger claim than any internal consistency check.

**Output**: Contingent on a successful data request — flag as a stretch goal / future-work item if the request doesn't pan out in time, but worth sending the email regardless (low cost, high potential payoff).

---

## Track J — Narrative Synthesis from the Reasoning Agent

The 7th agent (reasoning) produces a natural-language explanation per pair — a capability no prior work in this space has. Rather than treating this as pipeline output to discard after the score is computed:
- **Aggregate and theme** the reasoning-agent narratives across all pairs — what *kinds* of justifications recur (e.g., "shares the three-element bad-faith test but lacks a binding-transfer remedy")? Light qualitative coding of the agent's own outputs turns them into a corpus-level finding about *why* convergence happens or fails, not just *how much*.
- Spot-check a sample against the source documents for faithfulness (a lightweight manual audit — "does the agent's stated reason actually appear in the text?") — this doubles as a sanity check on hallucination risk, which reviewers will likely probe given the open-weight-model constraint.

**Output**: Turns an engineering byproduct (explainability) into a qualitative-analysis contribution that pairs naturally with the quantitative MDCS story — "not just which countries converge, but *why*, in the agent's own words, audited for faithfulness."

---

## Recommended Prioritization

**For Paper 1 (Convergence Analysis) — do these:**
1. Track A completion (UAE rerun, +India/Malaysia/Turkey) — low cost, directly extends existing work
2. Track B (peer network replication) — highest-leverage single addition; turns §7.1's awkward cross-axis comparison into a clean like-for-like one
3. Track E (temporal) and Track F (cross-lingual ablation) — both are *named gaps in Jayakar's own paper*; closing them is the cleanest "here is what we add" framing available
4. Track H (systematic FPR audit) — converts the Dominica anecdote into a corpus-wide pattern; directly answers the obvious reviewer pushback

**For Paper 2 (Methodology / Architecture) — do these:**
5. Track D (mechanism typology + guard-fired audit) — belongs with the architecture description of `mechanism_guard.py`
6. Track G (dimension decomposition + weight-sensitivity robustness check) — a methodological deep-dive into what MDCS's 5 dimensions buy you
7. Track J (reasoning-agent narrative synthesis + faithfulness audit) — pairs naturally with the multi-agent architecture description

**Stretch / contingent / future work:**
8. Track C (full MRQAP/GLMM replication) — valuable but statistically heavy; a reduced version (simple regression on our 11–14 countries) could fit Paper 1, the full replication on an expanded country set is more realistically a Paper 2 or follow-up piece
9. Track I (validation against Wang's coded data) — send the data request now (low cost), but treat the analysis itself as contingent on a timely reply

---

## One-line summary of the overall pitch

> Wang et al. (2025) asked "how similar are national domain-dispute policies to *each other*?" using manual coding and an aggregate similarity score, and found a "substantially unified" peer landscape (Adj. R² ≈ 0.09–0.21). MALDCA asks the complementary and more policy-relevant question — "how functionally convergent is each policy with the *actual international reference standard (UDRP)*, and along which specific dimensions?" — using an automated, weighted, mechanism-aware, explainable, cross-lingual, open-weight pipeline. Where our corpora overlap, we can also *replicate* their peer-similarity question on our richer measurement (Track B) and show where and why the two lenses diverge — most sharply at exactly the cross-mechanism pairs (Dominica, Poland) that a flat aggregate score is structurally blind to.

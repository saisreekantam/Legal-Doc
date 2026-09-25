# Flaws in Legal Document Comparison: what breaks, what we built, and what we measured

**Consolidated findings.** Three systems are assessed here:

1. **Text-similarity comparison** — pooled embeddings and lexical overlap, the
   dominant approach in the literature.
2. **MALDCA** — the multi-agent system we have, comparing documents over 44
   hand-authored attributes.
3. **iggen** — the Institutional Grammar system we propose, inducing its
   comparison dimensions from the corpus.

Every number below is measured on the 27-document NDRP corpus unless stated
otherwise. Retracted claims are marked as such and kept in place; §6 collects
them, because the corrections are part of the evidence.

---

## 0. The one-paragraph version

Pooled embedding similarity fails at legal structural comparison for a
mechanical reason: **institutional comparison is dominated by what a document
*lacks*, and attention is a presence-weighted operator that cannot represent
absence.** MALDCA fixes this by supplying 44 hand-written questions, reaching
AUC 0.994 — but the questions *are* the domain knowledge, so it cannot move to
a new corpus, and its scoring credits shared absence, which we show is
independently pathological. iggen replaces the fixed schema with an induction
procedure and reaches **AUC 0.960 for conformity-to-a-reference on jurisdictions
never seen during induction**, with no domain schema at all. Symmetric
convergence between arbitrary jurisdictions stays near 0.80 held out and
resisted six separate interventions. The residual gap to MALDCA is **not**
explained by relevance weighting, which we tested directly.

---

# Part I — Flaws in text-similarity comparison

## 1.1 The empirical picture

From `paper2_findings.md`, positive class = same-mechanism pairs, n=351:

| System | AUC | Δsep | What it encodes |
|---|---|---|---|
| BERTScore (mBERT) | 0.382 | −0.024 | **below chance** |
| BM25 | 0.404 | −0.002 | **below chance** |
| Legal-BERT | 0.433 | −0.037 | legal *topic* |
| MPNet-multilingual | 0.604 | +0.031 | general semantics |
| LaBSE | 0.640 | +0.045 | cross-lingual propositional content |
| MDCS_raw | 0.979 | +0.343 | 44 hand-written attributes |
| MALDCA | 0.994 | +0.403 | + mechanism guard |

Two results in that table are not weak signals — they are **inverted** ones.

## 1.2 Six mechanisms of failure

**F1 — Attention cannot represent absence, and absence is the signal.**
Softmax always sums to one: attention redistributes weight across tokens *that
exist*. There is no attention pattern meaning "the panel clause is not in this
document". Yet every gold feature in the expert rubric (F1–F5) is a presence
bit, the discriminative cases are the zeros (Dominica, Kazakhstan, Kuwait,
Vietnam all code `[0,0,0,0,0]`), and the rubric
`SC = Σ wᵢ·min(Fᵢ_A, Fᵢ_B)` is a **conjunction over absences**. FE alone reaches
AUC 0.990. *Presence-weighted operator, absence-dominated task.*

**F2 — Pooling dilutes the operative clause.** The clause deciding mechanism
type is 20–50 tokens inside an 8,000–20,000 token document: 0.2–0.5% of the
sequence. The measured consequence is a **total dynamic range of 0.075 cosine
across the entire structural spectrum**:

| Group | LaBSE mean |
|---|---|
| Admin–Admin (n=231) | 0.589 |
| Cross-mechanism (n=110) | 0.541 |
| Judicial–Judicial (n=10) | 0.514 |

Note also LaBSE's **F1 of 0.779 against AUC 0.640** — on a 69%-positive task,
that F1 is roughly what a constant "yes" predictor gets. It is riding the class
prior, not ranking.

**F3 — Anisotropy.** Contrastively trained encoders occupy a narrow cone; the
0.514–0.589 band *is* that cone. The representation can separate "domain-name
policy" from "recipe blog", not "administrative panel" from "civil court".

**F4 — Domain pretraining amplifies the confound.** Legal-BERT (0.433) is
*worse* than general multilingual LaBSE (0.640) because it encodes legal
**topic** with high fidelity, and two documents discussing identical topics
through opposite mechanisms therefore score *higher*. BM25 below chance is the
same phenomenon in pure form: **within a policy family, cross-mechanism pairs
share more vocabulary than same-mechanism pairs.** Surface similarity and
structural similarity are negatively correlated.

**F5 — Connectives, negation and deontic scope carry the meaning.** One token
inverts an institution: `shall`→`may`, `and`→`or` in a conjunctive test,
`complainant`↔`respondent`, inserting `not`. And the naive fix does not work —
MALDCA's NF dimension, which counts modal verbs, scores **AUC 0.562**, its
weakest. *Deontic frequency is not deontic structure.*

**F6 — No cross-document attention.** A dual encoder computes `cos(f(A), f(B))`
where `f` never sees the other document; every decision about what to keep in
768 dimensions is made without knowing what it will be compared against.

## 1.3 A concrete implementation defect

[`maldca/agents/section_mapper.py:53`](maldca/agents/section_mapper.py#L53)
states "LaBSE tokenises to 512 tokens" and truncates input at 1,500 characters.
The installed model's `sentence_bert_config.json` sets **`max_seq_length: 256`**
(verified on disk). Roughly 30–45% of every section fed to the section mapper is
silently discarded, and the discarded tail is disproportionately the operative
language. **The published LaBSE baseline is therefore weaker than an honest
implementation would give** — fix before publishing, or a reviewer will.

## 1.4 The claim that is *not* supportable

"Transformers fail at legal text" is false, and our own system disproves it:
iggen runs on Qwen3-14B and reaches 0.96. The defensible claim is at the level
of the **operator**, not the architecture:

> Pooled dual-encoder similarity is the wrong operator for absence-dominated
> relational structure, and no amount of legal-domain pretraining fixes it.

---

# Part II — Flaws in MALDCA, the multi-agent system we have

## 2.1 The 44 attributes *are* the domain knowledge

[`attribute_extractor.py:277`](maldca/agents/attribute_extractor.py#L277)
literally asserts `len(ATTRIBUTES) == 44`. That list is what MALDCA knows, and
it produces two published failures that are direct consequences:

| Failure | Magnitude | Cause |
|---|---|---|
| Judicial × judicial over-estimation | **+0.521** vs expert 0.000 | 44 UDRP-shaped questions have nothing to ask about non-UDRP policies; every discriminative slot goes `false` on both sides and boilerplate dimensions float the score |
| Cross-script under-estimation | **−0.206** (Estonia×Serbia, Estonia×Turkey) | text-similarity dimensions leak back in for Cyrillic/Turkish |

Applying MALDCA to a new domain means authoring and validating a new codebook:
weeks of expert time before the first number.

## 2.2 The scoring credits shared absence — and that is pathological

MDCS divides by a **fixed 44-slot vector** in which both-absent counts as
agreement. We tested this directly: same codings, same 162 induced dimensions,
same profiles, same agreement function, **only the denominator changed**.

| Denominator | mean same | mean cross | Δsep | AUC |
|---|---|---|---|---|
| union, absence-aware | 0.086 | 0.031 | **+0.055** | **0.812** |
| fixed slots, MDCS-style | 0.671 | 0.743 | **−0.072** | **0.332** |

The fixed-slot version produces numbers in MDCS's familiar range **and is below
chance with negative separation** — cross-mechanism pairs score *higher* than
same-mechanism pairs. With ~160 dimensions and ~15–31 present per document,
~130 slots are absent-in-both per pair and each earns full credit, so sparse
documents collect the most. Sparse × sparse is exactly judicial × judicial.

> This reproduces MALDCA's +0.521 error from first principles, on independent
> data, as a pure consequence of crediting shared absence.

It holds across **all eight** clustering representations we tested (fixed-slot
AUC 0.272–0.332, every Δsep negative). Absence-aware comparison is not a tuning
choice; it is a requirement.

## 2.3 A category error: convergence ≠ conformity

Two different quantities were conflated:

| | Symmetric | Question |
|---|---|---|
| `convergence(A,B)` | yes | How alike are these two institutions? |
| `conformity(A,R)` | no | How much of R's profile does A implement? |

MALDCA's expert rubric measures **conformity** (crediting only shared positive
features against the UDRP); MDCS measures something closer to **convergence**.
Two judicial policies that both route disputes to court genuinely *are*
mutually convergent while conforming to the UDRP at ~0. Part of the +0.521 is
therefore a category mismatch, not a system defect. Reporting both dissolves it.

## 2.4 The schema spans two instruments

Verified by grep on the UDRP **Policy** text:

| Term | Occurrences |
|---|---|
| `three-member` | 0 |
| `single-member` | 0 |
| `deadline` | 0 |
| `qualification` | 0 |
| `twenty (20) days` | 0 |

**~17 of the 44 attributes describe content that is not in the Policy at all** —
they live in the UDRP **Rules**, a separate instrument. If MALDCA extracted all
44 from each country's single policy file, those values came from somewhere
other than the text. This is a validity question for paper 2.

It generalizes into a corpus-level property we named **incorporation by
reference**:

| Document | Externalizes procedure to | Induced dimensions |
|---|---|---|
| UDRP Policy | UDRP Rules | 22 |
| Ireland (IEDR) | WIPO `.ie` Rules of Procedure | 7 |
| Vietnam | Decree 72/2013, Law on IT Art. 76 | 0 |

Any document-level comparison is confounded by whether a jurisdiction publishes
one instrument or two.

## 2.5 Corpus defects found

- **`usa_usdrp.pdf` and `ustld2007_33_appg_usdrp_0.pdf` are byte-identical**
  (MD5 `22019aab…`, 188,241 bytes). Removed before the iggen run; **whether it
  contaminated the original MALDCA run is open** — if so, one "country pair"
  was a document against itself.
- **Vietnam is not the instrument.** `vietnam_vndrp.txt` is 2,420 bytes of
  summary that defers to Decree 72/2013 and Law on IT Art. 76. Paper 1's
  headline anomaly — "Vietnam is a critical anomaly … MALDCA classifies it as
  divergent" — rests on the thinnest, most derivative document in the corpus.
- **`Dispute_Resolution_Policy_WIPO_1.pdf` is Ireland**, not a WIPO template
  (45 mentions of `.ie`, 17 of `IEDR`). Legitimate member, misleading filename.
- **South Africa** is a poor OCR of a government gazette (237 provisions, mean
  205 chars, heavy front-matter noise).

---

# Part III — The IG system we propose

## 3.1 Architecture

```
ingest → segment → IG code (T1) → induce (T2) → profile → compare (T3) → report
```

| Tier | What | Domain knowledge |
|---|---|---|
| **1** | IG 2.0 decomposition: every provision → `A/D/I/Bdir/Bind/Cac/Cex/O` (regulative) or `E/F/P/M/…` (constitutive) | **none** |
| **2** | Schema induction: cluster statements by institutional function, keep the discriminative clusters | **none** |
| **3** | Dimension weights and reference choice | ~1 hour, *optional* |

Tier 3 is deliberately not automated. Comparative law holds that salience is
relative to the purpose of comparison; a system that picks weights silently is
not more general, only less honest.

## 3.2 The three design decisions that matter

**The clustering key excludes the deontic.** Two documents addressing "transfer
of the disputed name" — one obliging it, one permitting it — must land in the
*same* dimension so the comparison stage can score their deontic
**dis**agreement. Folding the deontic into the key would split them and the
divergence would vanish silently.

**Shared absence earns no credit.** Only dimensions present in at least one
document enter the average. Two documents are not alike because they both fail
to regulate something. §2.2 shows what happens otherwise.

**Convergence and conformity are computed and reported separately.**

## 3.3 What it fixes, mechanism by mechanism

| Failure | Fix |
|---|---|
| F1 absence | typed slot vector where `false` is a first-class value |
| F2 dilution | each dimension is a *query*; conditional attention restores signal-to-noise |
| F5 connectives | AND/OR and deontic force are dedicated typed fields |
| F6 relational | comparison happens **symbolically, outside the network**, over presence/deontic/actor |

**The unifying claim:** attention is excellent at *conditional extraction* and
hopeless at *unconditional compression*. A pooled vector must serve all queries
at once and serves none at full resolution. MALDCA replaces pooling with
querying, using a hand-written query list; iggen induces the query list.

---

# Part IV — What we measured

## 4.1 One document, no attribute list

`UDRP_Policy_ICANN_2024.txt` alone: 20 provisions → 66 IG statements → 60
institutional → **34 distinct institutional functions**, **22 distinct actors**.
Deontic force found: must 39, must_not 9, may 6. Named unprompted: *Evidence of
Bad Faith Registration*, *Mandatory Administrative Proceeding Initiation*,
*Domain Name Transfer to Another Holder*, *Waiting Period Specification*,
*Exclusive Remedies Clause*.

## 4.2 Full corpus, and the held-out test

27 documents · 1,820 provisions · 2,742 statements · 402 LLM calls · 68 min.

| Configuration | in-sample AUC | **LODO AUC** | in-sample conf | **LODO conf** |
|---|---|---|---|---|
| 162 dims, no merge | 0.812 | **0.799** | 0.890 | 0.850 |
| 35 dims, fine base + merge | 0.853 | **0.797** | 0.960 | **0.960** |
| 45 dims, fine base + merge | 0.853 | **0.783** | 0.960 | 0.930 |

Leave-one-**document**-out, because the jurisdiction is the unit of
generalization: a statement-level split would leak a jurisdiction's drafting
conventions across the boundary.

**Convergence: the two-stage gain was overfitting** (0.853 → 0.797, *below* the
unmerged baseline). **Conformity: the gain is entirely real** (0.960 → 0.960,
+11 points over baseline, zero degradation).

## 4.3 Six interventions, five null

| Intervention | Effect on convergence AUC |
|---|---|
| clustering-key composition (8 keys) | +0.023 in-sample, ~0 held out |
| actor normalization (3 modes + cannot-link) | +0.003 |
| Cac in comparison | −0.013 to +0.003 (but **+0.02 conformity**) |
| extraction-quality filtering | −0.02 to −0.18 |
| linkage / threshold sweeps | ±0.03 |
| hierarchical merging | +0.041 in-sample, **0 held out** |

**The ~0.80 held-out convergence ceiling is robust to representation.**

## 4.4 The oracle: relevance is not the missing ingredient

Same dimensions, same profiles, **only the weights change**:

| Weighting | AUC |
|---|---|
| uniform | 0.853 |
| **schema oracle** (weight = similarity to nearest of the 44 attribute texts) | **0.845** |
| fitted oracle, LODO weights | 0.885 |
| fitted oracle, in-sample **ceiling** | 0.906 |

Two findings. The **44 attribute descriptions carry no usable relevance
signal** — weighting by them slightly *hurts*. And even a perfect in-sample
relevance oracle caps at 0.906:

```
induced, uniform           0.853
  + oracle relevance LODO  0.885   +0.032
  + oracle in-sample       0.906   +0.053  ← absolute ceiling
MDCS_raw                   0.979
MALDCA                     0.994
```

**Relevance accounts for at most ~38% of the gap, ~23% held out.** The clean
"representation learning vs task-defined relevance" story does not hold: the
hand-coded attributes also encode distinctions the induced representation does
not contain — plausibly the typed, normalized cross-document comparability of a
slot like `three_element_conjunctive_test`, which a cluster of surface phrases
approximates but does not equal.

## 4.5 IG extraction quality — selectively, not uniformly, noisy

Blind, provision-level, stratified pilot (n=13 provisions / 15 statements;
**Claude-adjudicated, a model judging a model**):

**Segmentation F1 0.90 · statement-type accuracy 100%**

| Component | F1 exact | Used by iggen for |
|---|---|---|
| **D** — Deontic | **0.92** | comparison |
| **Cac** — Condition | **0.88** (P=1.00) | nothing (until Tier 1) |
| **A** — Actor | **0.82** | comparison |
| Bdir — Object | 0.42 | **clustering key** |
| I — Aim | 0.32 | **clustering key** |

> **The clustering key is built from the coder's two least reliable components;
> the three most reliable are used downstream or not at all.**

The coder is **not uniformly noisy — it is selectively noisy, in precisely the
components induction consumes.** That also retro-explains why quality filtering
hurt: filtering on *presence* of Object/Deontic removed statements without
improving the *correctness* of the key. Completeness was never the problem.

Automated completeness audit over 2,339 institutional statements: 52.1% no
Object, 28.4% no Deontic despite being typed regulative/constitutive, 13.8%
≤2-word function phrase, 8.1% non-party-looking actor.

## 4.6 Where the missing matches are

992 unmatched dimensions across 20 same-mechanism pairs:

| Diagnosis | Share |
|---|---|
| clustering failure (nearest counterpart ≥0.75) | **1%** |
| borderline (0.55–0.75) | **55%** |
| absent or extraction miss (<0.55) | **44%** |

Hard clustering failure is negligible. Combined with §4.3, the likeliest
explanation for the convergence ceiling is not representational: **documents in
this corpus genuinely instantiate different institutional function sets.**

## 4.7 Are the induced dimensions legal functions?

Blind adjudication of 24 clusters (ids, labels, document names, configuration
all withheld):

| Verdict | Clusters | Size-weighted share |
|---|---|---|
| `same` — one institutional function | 13 (54%) | 58.3% |
| `partial` — coherent core, some members belong elsewhere | 8 (33%) | 24.8% |
| `different` — no single function | 3 (13%) | 16.9% |

**Size-weighted functional coherence 0.707.** Member precision 0.779.

**All three failures are extraction artifacts, not clustering failures**:
"the following declaration"/"the following evidence"; "the procedure" ×4; and a
60-member cluster mixing *making*, *implementing* and *publishing* a decision
with bare "the decision" fragments. That is `I` F1 = 0.32 surfacing exactly
where predicted.

Successes are real and cross-lingual: equal-treatment provisions merged across
English and German, evidence-admissibility across English and German, response
submission across English, Serbian and Turkish.

## 4.8 Two routes to parsimony are not equivalent

| Route | dims | intra-sim | separation | % sep<0 |
|---|---|---|---|---|
| Loosen the statement threshold | 65 | 0.462 | **−0.214** | **97%** |
| Induce fine, merge whole dimensions | 45 | **0.697** | **+0.110** | 33% |

Same count, opposite quality. Loosening sweeps statements into blobs; merging
joins already-coherent groups. **Parsimony achieved by over-merging is not
parsimony.** (The AUC gain from this did not survive LODO — see §4.2 — but the
*cluster-quality* difference is real and measured.)

## 4.9 Cross-lingual role induction, and why surface similarity inverts

Actor normalization by surface similarity merged **opposite parties**:
`registrant`+`registrar`, `we`+`you`, `complainant`+`complaint`. Functional
clustering failed the other way — one "role" absorbed 1,091 statements across
24 documents.

The fix is a **cannot-link constraint**: two distinct actors named in the *same
document* are by construction different roles. Structural fact about legal
drafting, not domain knowledge. Result:

| Role | Docs | Merged surface forms |
|---|---|---|
| complainant | 21 | `complainant`, `beneficiary`, `der gesuchsteller`, `şikâyetçi` |
| registrant | 16 | `registrant`, `регистрант`, `die registerbetreiberin` |
| parties | 14 | `parties`, `странке`, `die parteien`, `i̇lgili taraflar` |

English, German, Serbian and Turkish role names merged with **no translation
and no lexicon**. Cross-document roles rose 97 → 214. **And AUC did not move.**

That surface similarity merges `registrant` with `registrar` is Part I's thesis
reproduced inside our own pipeline: *the most lexically confusable strings in
legal text are the ones denoting opposite institutional roles.*

---

# Part V — Flaws in iggen itself

Stated plainly, because they bound every claim above.

1. **Convergence does not beat the simple baseline out of sample.** 0.797 vs
   0.799. Only *conformity* generalizes.
2. **Induced clusters are only partly legal functions** — 0.707 size-weighted
   coherence, and the adjudicator was a model, not a human.
3. **Geometric coherence is circular.** Separation scores an embedding-derived
   clustering with the embedding that produced it. So is attribute recovery —
   which is why recovery swung 93%/66%/36% across a 0.10 change in an arbitrary
   cosine cutoff and **must not be quoted**.
4. **Requires a corpus, not a pair.** ~15+ comparable documents before cluster
   discriminativeness is meaningful. This generalizes to *corpus-level
   comparative institutional analysis*, not "compare these two documents".
5. **Extraction quality bounds everything and is measured only at n=13.**
   A missed statement becomes a false absence, which the scorer treats as full
   divergence.
6. **Functional equivalence is unmodelled.** A specialized IP tribunal and a
   UDRP panel may be functionally equivalent while structurally distinct; iggen
   would call that divergence. This is the hard core of comparative law.
7. **Absolute convergence values are not comparable to MDCS** — different
   denominators (§2.2). Compare Δsep and AUC, never the raw level.

---

# Part VI — Corrections and retractions

Kept deliberately; the corrections are evidence.

| Claim | Status |
|---|---|
| "65 dimensions is a smaller, more reusable institutional vocabulary" | **Retracted.** Coherence fell (intra 0.674→0.462, 97% of clusters negatively separated). It was over-merging. |
| "Two-stage merging gives AUC 0.853" | **In-sample only.** LODO gives 0.797, below baseline. The conformity gain (0.960) survives. |
| "Contentless extractions dilute the clusters" | **Falsified.** Every quality filter monotonically *reduced* AUC. |
| "Actor normalization will convert the conformity gain into a convergence gain" | **Falsified.** +0.003. |
| "Relevance weighting explains the MALDCA gap" | **Falsified.** ≤38% of it, ceiling 0.906. |
| "The 0.812 is not hallucination-driven noise" | **Softened.** `I` at F1 0.32 is half the clustering key; selective noise remains a live explanation. |
| "The first configuration whose clusters are actually coherent" | **Softened** to "positive average geometric separation, size-weighted separation modest (+0.014)". |

Two of my own tools also produced false positives, both fixed: a corpus
identity check that rejected Turkey's valid statute on a wrong regex, and a
statute-marker check that rejected Saudi Arabia's PDPL for enumerating as
"1-", "2-".

---

# Part VII — What is established, and what is next

| Question | Status |
|---|---|
| Do pooled embeddings capture legal structure? | **No** — 0.640, and BM25/BERTScore are *inverted* |
| Is it a model-selection problem? | **No** — domain pretraining makes it worse |
| Can IG extraction recover usable structure? | **Yes** — ~0.80 held out, no schema |
| Is extraction completeness the bottleneck? | **No** |
| Is the coder uniformly noisy? | **No — selectively noisy, in the components induction uses** |
| Does shared-absence crediting cause pathology? | **Yes** — invariant across 8 representations |
| Does conformity generalize to unseen jurisdictions? | **Yes** — 0.960 |
| Does symmetric convergence? | **At baseline level** — 0.797 |
| Do the 44 attributes buy *relevance*? | **Only ≤38% of the gap** |
| Are induced dimensions legal functions? | **Partly** — 0.71, model-adjudicated |
| Does the procedure transfer across domains? | **Untested** — corpus assembled, see below |

## The claim that survives

> Institutional-function dimensions induced from a corpus with **no domain
> schema**, compared under absence-aware scoring, identify conformity to a
> reference instrument at **AUC 0.960 on jurisdictions never seen during
> induction** — against 0.850 for unmerged induction and 0.640 for pooled
> multilingual embeddings. Symmetric convergence between arbitrary
> jurisdictions remains ≈0.80 held out and resisted six interventions.

## Outstanding, in priority order

1. **Human dual-coded annotation**, 200–300 statements. The single highest-value
   item: cluster failures trace to extraction failures, so extraction numbers
   carry more weight than anything else, and the pilot is n=13 with a model
   judge.
2. **Human adjudication of `coherence_sheet_final.md`** (24 clusters, generated
   and blind).
3. **Cross-domain transfer.** Corpus assembled: **12 usable data-protection
   statutes (5 EU-adequate, 6 not) plus GDPR as reference**, with EU adequacy
   decisions as the external label — the direct analogue of mechanism type.
   Below the 15-document floor, so a pilot with wide intervals. 16 jurisdictions
   are gaps, mostly bot-protected official portals.
4. **Stop representation engineering.** Six interventions, one surviving
   held-out gain, and the oracle bounds what relevance can add. The remaining
   gap is a finding to characterize, not a target to close.

---

## Appendix — artifact map

| Document | Contents |
|---|---|
| [`ATTENTION_FAILURE_LEGAL_STRUCTURE.md`](ATTENTION_FAILURE_LEGAL_STRUCTURE.md) | Part I in full, plus a probe suite design |
| [`LITERATURE_BASELINES_LANDSCAPE.md`](LITERATURE_BASELINES_LANDSCAPE.md) | Prior work, baselines to run, the generalization argument |
| [`iggen/results/RESULTS.md`](iggen/results/RESULTS.md) | First full 27-document run |
| [`iggen/results/DIAGNOSIS.md`](iggen/results/DIAGNOSIS.md) | §2.2 denominator ablation, §4.6 missing-match decomposition, corpus defects |
| [`iggen/results/ANNOTATION_QUALITY.md`](iggen/results/ANNOTATION_QUALITY.md) | §4.5 extraction pilot |
| [`iggen/results/EXPERIMENT1_KEYS.md`](iggen/results/EXPERIMENT1_KEYS.md) | Clustering-key matrix (contains a retraction) |
| [`iggen/results/TIER1.md`](iggen/results/TIER1.md) | Actor normalization, Cac, coherence |
| [`iggen/results/TIER2.md`](iggen/results/TIER2.md) | Hierarchical merging (contains a retraction) |
| [`iggen/results/TIER3_VALIDATION.md`](iggen/results/TIER3_VALIDATION.md) | Adjudication, LODO, oracle |
| [`iggen/README.md`](iggen/README.md) | Architecture and design rationale |

Pipeline: `iggen/agents/` (7 agents) · `iggen/eval/` (12 experiments) ·
`iggen/tools/` (corpus acquisition + quality gates) · 27 offline tests, no LLM
or model download required.

# Getting this into ICLR: what the paper must contain

**Honest starting position.** Today the project has one strong, general,
mechanistically-explained result (absence-aware comparison), one solid
held-out transfer result (conformity AUC 0.960), an unusually rigorous set of
*negative* results, and a set of gaps that ICLR reviewers reject on reflexively:
n=27 documents, no confidence intervals anywhere, one LLM, one embedder,
n=13 human-ish annotation, and an IG representation that is 33–55%
non-conformant to its own specification.

The gap is closable, but not by adding more experiments to the current frame.
It needs a **different claim** — see §1 — and then roughly three tiers of work.

**A word on venue, said once.** The empirical object here is legal text, and
the strongest results are diagnostic. That is a natural ACL/EMNLP/NeurIPS
Datasets-and-Benchmarks paper. ICLR will accept it only if the contribution is
framed as a *general finding about representation and comparison*, with law as
the testbed rather than the subject. Everything below assumes that framing.

---

## 1. What the ICLR contribution actually is

Not "a system for comparing legal documents". That is an application paper and
ICLR will bounce it. The defensible ICLR-shaped claims, in order of strength:

### Claim A — Set-comparison metrics that credit shared absence invert under sparsity

The strongest thing we have, and it is not about law at all.

Measured: with induced dimensions held fixed, changing **only the denominator**
moves AUC from 0.812 to **0.332 — below chance, with negative separation**.
Cross-class pairs score *higher* than same-class pairs. The mechanism is
mechanical: with `D` dimensions and `k ≪ D` present per item, `D − |A ∪ B|`
slots are absent-in-both and each earns full credit, so sparser items collect
more. It held across **all eight** representations tested (0.272–0.332).

This is a general statement about Jaccard-style vs Hamming-style scoring over
sparse binary/typed profiles. It applies to any set-comparison metric —
recommender overlap, feature-set similarity, multi-label agreement, ontology
alignment. **This is the ICLR paper.**

### Claim B — Induced structure transfers where induced similarity does not

Under leave-one-*document*-out, symmetric convergence does not beat a trivial
baseline (0.797 vs 0.799) while reference-anchored conformity transfers intact
(0.960 vs 0.850). A clean dissociation between two comparison regimes over the
same representation.

### Claim C — A four-stage error decomposition for structured comparison

`Extraction → Representation → Induction → Comparison`, with each stage
isolated experimentally and the residual attributed. Six interventions on
stages 2–3 produced ≤+0.04; the denominator change at stage 4 produced −0.48.
That is a strong statement about *where the signal lives*.

### Claim D (weak alone) — Schema induction replaces a hand-authored codebook

Only ~⅓ of the gap to the hand-built schema is relevance weighting (oracle
ceiling 0.906 vs 0.994). Do not lead with this; it is a limitation section.

> **Recommended title framing:** *"Absence-Aware Comparison of Induced
> Structured Representations"*, with legal corpora as the testbed and a
> synthetic study establishing the mechanism.

---

## 2. Experiment hierarchy

Ordered by *marginal probability of acceptance per unit effort*. Tier 0 items
are not optional: each maps to a specific reviewer rejection we would otherwise
receive.

---

## TIER 0 — Blocking. Without these, reject.

### 0.1 Confidence intervals on every reported number ⚠️ **highest priority**
**Why:** Not one number in the project currently has an interval. ICLR
reviewers treat a bare AUC on n=27 as unreportable. Our own results already
swung 93%→36% on a threshold change, and the "best" merge config was a
best-of-24 selection.
**Do:** Bootstrap CIs (≥1,000 resamples) over documents, not pairs — pairs are
not independent. Report AUC ± 95% CI everywhere. Paired bootstrap for every
system comparison. DeLong or permutation tests for AUC differences.
**Cost:** ~2 days. **Risk:** several current "gains" (+0.023, +0.003) will
prove indistinguishable from zero. That is a *good* outcome — it converts them
from weak positives into clean negatives, which is what Claim C needs.

### 0.2 Seed and nondeterminism variance
**Why:** One run per configuration. LLM coding is stochastic even at
temperature 0 (batching, KV-cache, server-side nondeterminism).
**Do:** ≥5 independent coding runs of the same corpus; report variance in
extraction, induced dimension count, and downstream AUC. Fix and report seeds
for clustering.
**Cost:** ~5× current coding compute.

### 0.3 Corpus scale: 27 → 100+ documents
**Why:** "n=27" is a desk-reject line for an empirical ICLR paper, and our own
analysis says induction needs ≥15 *per corpus* for discriminativeness to mean
anything. 12 documents in the cross-domain pilot is worse.
**Do:** Target ≥100 documents across ≥3 domains. Domain-name policies (27
have), data-protection statutes (12 have, ~30 obtainable), plus one more —
EU directive transposition has the advantage of published prior work to
compare against.
**Cost:** The single largest line item. Acquisition is the bottleneck, not
compute — bot-protected official portals blocked 16 of 30 in the DP corpus.
**Mitigation:** budget for manual acquisition; treat the corpus itself as a
contribution and release it.

### 0.4 The missing baseline: single-prompt LLM
**Why:** Every baseline we report is an embedding model. **Nothing currently
separates "the architecture works" from "we used an LLM."** This is the first
question a reviewer asks, and we cannot answer it.
**Do:** Give the same LLM both documents and ask for a 0–1 score, no
decomposition. Also: LLM with chain-of-thought; LLM given the 44 attributes;
LLM as pairwise judge.
**Cost:** ~1 day. **Risk:** if a single prompt reaches 0.95, the architecture
claim collapses. **We need to know this before writing, not after review.**

### 0.5 Long-context embedding baselines
**Why:** Every embedding baseline caps at 256–512 tokens, and we found a real
truncation defect in the existing LaBSE baseline (`max_seq_length: 256` while
the code assumed 512). A reviewer will call the whole comparison an artifact.
**Do:** Re-run LaBSE correctly, then add ≥3 long-context embedders (jina-v3,
Qwen3-Embedding, voyage-law-2, E5-Mistral). Also a cross-encoder reranker over
section pairs.
**Cost:** ~2 days. **Prediction:** still ≤0.75, which is what makes the
critique architectural rather than an implementation complaint.

### 0.6 Human annotation at scale, dual-coded
**Why:** Current extraction evidence is n=13 provisions adjudicated by a
model. That is a pilot, and every downstream claim inherits it.
**Do:** 300 provisions, 2 independent human coders, report Krippendorff's α
per component, adjudicate disagreements. Use the existing blind
provision-level harness. Also human-adjudicate the 24-cluster coherence sheet.
**Cost:** ~2–3 weeks of annotator time. **Non-substitutable.**

---

## TIER 1 — The core contribution. This is the paper.

### 1.1 Synthetic study of the absence-inflation mechanism 🔬 **the centrepiece**
**Why:** Claim A is currently one empirical observation on one corpus. To be
an ICLR result it needs a controlled demonstration and an analytic statement.
**Do:**
- Generate synthetic profiles with controlled `D` (dimensions), `k` (density),
  class separation, and noise. Sweep `k/D` from 0.02 to 0.5.
- Show analytically that under shared-absence crediting, expected score is
  `1 − (|A △ B|/D)`, so it is dominated by density rather than by agreement,
  and derive the sparsity threshold at which class ordering inverts.
- Plot AUC vs `k/D` for both denominators; show the crossing point.
- Verify the predicted inversion point matches the real corpora.
**Payoff:** Turns an anecdote into a theorem-plus-experiment. This is what
makes it ICLR rather than a workshop note.

### 1.2 Generality of the absence result beyond law
**Why:** "General finding" must be shown on non-legal data.
**Do:** Reproduce the inversion on ≥2 public non-legal set-comparison tasks —
multi-label classification agreement (e.g. GoEmotions, MIMIC ICD codes),
recommender item-set overlap, ontology/schema matching benchmarks. Same
ablation: union vs fixed-slot denominator.
**Payoff:** Converts a legal-NLP finding into an ML finding. **Highest
leverage single experiment for ICLR fit.**

### 1.3 Four-stage error decomposition, formalized
**Do:** For each stage, an intervention and a measured Δ with CIs:
extraction (gold vs model codings on the annotated subset), representation
(key matrix, 8 variants), induction (linkage × threshold × merge), comparison
(denominator, deontic, actor, condition). Report a variance-decomposition
table. Include the **oracle upper bounds** at each stage — the relevance
oracle (0.906 ceiling) is already measured; add a gold-extraction oracle.
**Payoff:** The gold-extraction oracle is important and missing: *if we had
perfect IG codings, what AUC would we get?* That bounds everything.

### 1.4 Held-out protocol as a contribution
**Do:** Formalize leave-one-document-out for induced-schema methods, and show
what in-sample evaluation over-reports (we have a clean case: 0.853 → 0.797).
Add leave-one-*domain*-out once ≥3 domains exist.
**Payoff:** Methodological contribution reviewers respect, and it pre-empts
"you tuned on test".

---

## TIER 2 — Required ablations. Reviewers will ask for each by name.

| # | Ablation | Status | Note |
|---|---|---|---|
| 2.1 | Denominator (union vs fixed-slot) | **done**, 8 representations | needs CIs + synthetic |
| 2.2 | Clustering-key composition | **done**, 8 keys × 5 thresholds | needs CIs |
| 2.3 | Linkage × distance threshold | **done** | needs CIs |
| 2.4 | Two-stage merge vs threshold loosening | **done** | strong cluster-quality result |
| 2.5 | Actor normalization (3 modes + cannot-link) | **done** | null, keep as negative |
| 2.6 | Condition (Cac) in comparison | **done** | conformity-only gain |
| 2.7 | Extraction-quality filtering | **done** | negative, informative |
| 2.8 | **LLM coder ablation** | **missing** | ≥3 coders (Qwen3, Llama-3, GPT-class, a small model). Currently a single-model result — a serious hole |
| 2.9 | **Embedder ablation** | **missing** | LaBSE vs ≥3 alternatives for the function-phrase space |
| 2.10 | **Component ablation** | **missing** | drop each IG component in turn; which are load-bearing? |
| 2.11 | **Conformance-gate ablation** | **partly** | gated vs ungated coding; **must measure the recall cost** — the gate cut violations 45.5%→33.3% but extracted statements fell 22→12 on the same provisions |
| 2.12 | Corpus-size scaling curve | **missing** | AUC vs n documents; establishes the ≥15 floor empirically |
| 2.13 | Provision-segmentation ablation | **missing** | granularity is an unexamined free parameter |

---

## TIER 3 — Generalization. Determines whether the claim is general or local.

### 3.1 Cross-domain transfer (in progress)
Data protection, GDPR reference, EU adequacy as label. 12 usable documents —
**underpowered**; needs ~30. The corpus, quality gate and runner exist.

### 3.2 Leave-one-domain-out
Induce on domains A+B, evaluate on C, no re-tuning. The strongest possible
generalization evidence, and it needs ≥3 domains.

### 3.3 Cross-lingual evaluation, explicitly
We have an unexploited result: the cannot-link actor normalizer merged
`complainant`/`der gesuchsteller`/`şikâyetçi` across English, German and Turkish
with no translation and no lexicon. **Isolate this as its own experiment** —
cross-lingual role induction with a controlled monolingual-vs-multilingual
comparison. Reviewers like it and it is nearly free.

### 3.4 Zero-shot schema transfer
Induce dimensions on corpus A, project corpus B onto them, measure degradation
vs inducing natively on B. Tests whether the *schema* transfers or only the
*procedure*.

---

## TIER 4 — Rebuttal-proofing. Cheap, high return.

### 4.1 The diagnostic probe suite
From `ATTENTION_FAILURE_LEGAL_STRUCTURE.md`, still unrun and still the
sharpest available evidence:
- **Structural Sensitivity Ratio**: Δcosine under meaning-*inverting* edits
  (deontic flip, negation, actor swap, connective flip) vs meaning-*preserving*
  edits (paraphrase, reorder, translate-back). Prediction: **SSR < 1** — a
  paraphrase moves the embedding more than a one-token institutional inversion.
  One figure, model-agnostic, transfers to all of legal NLP.
- **Dilution curve**: embed the operative clause alone, pad with boilerplate,
  plot AUC vs context length. Separates *"the model doesn't know"* from
  *"pooling destroys it"* — and the answer determines the paper's framing.
- **Absence probe**: excise a clause, measure Δcosine vs Δ our-score.
- **Layer-wise probing**: is the structure present mid-network but lost at
  pooling?
**Cost:** ~1 week. **Value:** very high; these are the figures that make the
mechanism visible.

### 4.2 Statistical rigor package
Multiple-comparison correction across the ablation grid, effect sizes with CIs,
power analysis justifying corpus size, pre-registered analysis plan for the
final held-out evaluation.

### 4.3 Compute, cost and reproducibility
Full compute accounting (GPU-hours, tokens, $), model versions and dates, all
prompts verbatim in the appendix, seeds, the cache-key scheme, and a released
artifact (code + corpus + codings + annotations).

### 4.4 Failure analysis and limitations
We have unusually good material here — retracted claims, falsified hypotheses,
the 33–55% conformance rate. **Report it prominently.** Reviewers reward
demonstrated self-correction, and it pre-empts the harshest critique.

---

## TIER 5 — Optional; only if Tiers 0–3 land early.

- **5.1 Deontic-gated optimal transport** as a training-free structure-aware
  document similarity — a genuine architecture contribution, benchmarkable
  against the existing table.
- **5.2 Learned relevance weighting** beyond the closed-form oracle.
- **5.3 Human expert study**: can legal experts distinguish our conformity
  scores from expert judgment?
- **5.4 Fine-tuned IG coder** — would likely fix the 33% conformance rate, but
  changes the "no training" story.

---

## 3. Critical path

```
Tier 0.4 single-prompt LLM baseline   ← DO FIRST. May invalidate the framing.
        ↓
Tier 1.1 synthetic absence study      ← establishes the ICLR-shaped claim
        ↓
Tier 1.2 non-legal replication        ← makes it an ML paper
        ↓
Tier 0.1/0.2 CIs + seeds              ← makes every number defensible
        ↓
Tier 0.3 corpus scale ‖ Tier 0.6 annotation   (parallel, both slow)
        ↓
Tier 2.8–2.13 missing ablations
        ↓
Tier 3 generalization · Tier 4 probes
```

**Rough effort:** 4–6 months with one full-time researcher plus annotator time.
The irreducible serial constraints are corpus acquisition and human annotation.

---

## 4. Risks, stated plainly

| Risk | Likelihood | Mitigation |
|---|---|---|
| Single-prompt LLM matches the pipeline | **medium** | run it first (0.4); if it does, pivot to the diagnostic/absence paper, which does not depend on the pipeline winning |
| CIs erase most reported gains | **high** | expected; reframe as Claim C — the point becomes *where the signal is not* |
| Corpus cannot reach 100 documents | medium | scope to 2 domains, lead with the synthetic study |
| Reviewers see it as legal NLP, not ML | **high** | Tier 1.2 non-legal replication is the specific mitigation |
| 33% IG non-conformance undermines everything | medium | either fix by fine-tuning (5.4) or make it a measured limitation and show results are robust to it |
| Annotation shows extraction is worse than the pilot | medium | it is already the known bottleneck; report honestly and bound the claims |

---

## 5. What to cut

- **Do not** lead with "we beat MALDCA" — we do not, and the oracle shows why.
- **Do not** report the attribute-recovery numbers (93%/66%/36%) — the swing
  across a 0.10 threshold change means the cutoff decides the answer.
- **Do not** claim IG 2.0 codings until conformance is materially above today's
  33–55%.
- **Do not** present in-sample convergence AUC without the held-out figure
  beside it.

---

## 6. Minimum viable ICLR submission

If time is short, the smallest defensible paper is:

1. Synthetic absence-inflation study with the analytic threshold (1.1)
2. Non-legal replication on 2 public benchmarks (1.2)
3. Legal corpora as the applied testbed, with LODO and CIs (0.1, 1.4)
4. Single-prompt LLM and long-context embedding baselines (0.4, 0.5)
5. The four-stage decomposition with oracle bounds (1.3)
6. Honest limitations: conformance, scale, annotation (4.4)

That is a coherent ICLR paper about **comparison metrics over sparse
structured representations**, with legal document comparison as a demanding
real-world instance — rather than a legal-NLP system paper, which ICLR will
not take.

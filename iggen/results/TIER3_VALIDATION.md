# Validation: adjudication, held-out generalization, and the oracle

Three experiments run together, because each one bears on how the other two
should be read. **Two of the three overturn or sharply qualify a headline
number, and the third refutes the most attractive explanation of the remaining
gap.**

| Question | Answer |
|---|---|
| Are the induced dimensions legal functions? | Partly — 0.71 size-weighted functional coherence |
| Does the 0.853 survive unseen jurisdictions? | **No.** 0.853 → 0.797, at baseline level |
| Does the *conformity* gain survive? | **Yes, completely.** 0.960 → 0.960 |
| Is the MALDCA gap explained by relevance weighting? | **No** — relevance buys at most a third of it |

---

## 1. Blind cluster adjudication

24 clusters from the 35-dimension configuration, judged from member statements
alone — cluster ids, labels, document names, and configuration all withheld.
Judge: Claude, independent of the coder (qwen3:14b), from the statements only.
**This is a model judging a model and is not a substitute for human
adjudication.**

| Verdict | Clusters | Share | Statements | Size-weighted share |
|---|---|---|---|---|
| `same` — one institutional function | 13 | 54% | 235 | **58.3%** |
| `partial` — coherent core, some members belong elsewhere | 8 | 33% | 100 | 24.8% |
| `different` — no single function | 3 | 13% | 68 | **16.9%** |

| Metric | Value |
|---|---|
| Functional coherence, unweighted | 0.708 |
| **Functional coherence, size-weighted** | **0.707** ← primary |
| same-or-partial | 0.875 |
| Member precision (over displayed members) | 0.779 |

Size-weighted and unweighted coincide here by luck: the largest cluster (132
statements) is `same`, offsetting a 60-statement `different`. Reporting the
size-weighted figure remains the right practice.

### What the failures are

All three `different` clusters are **degenerate-extraction artifacts**, not
clustering failures:

| Cluster | n | Contents |
|---|---|---|
| — | 4 | "the following declaration", "the following evidence", "folgende Angaben enthalten" |
| — | 60 | "implement the decision", "make a decision", "render his decision", "publish the decision", "the decision" |
| — | 4 | "the procedure" ×4 |

Two are contentless spans with no institutional content; the third mixes three
genuinely distinct acts (making, implementing and publishing a decision) with
bare "the decision" fragments. **Cluster incoherence traces back to extraction
incoherence** — the annotation pilot's `I` F1 = 0.32 showing up downstream,
exactly where it would be expected to.

The `partial` clusters share one recurring pattern: correct topic, conflated
acts. Registry *modifying* a policy merged with registrant *being bound by*
modifications; *appointing a substitute* with *being appointed*; panel-size
election with consolidation requests. The successes are real too, and
cross-lingual: equal-treatment provisions merged across English and German,
evidence-admissibility across English and German, response submission across
English, Serbian and Turkish.

---

## 2. Leave-one-document-out — the 0.853 does not survive

Per fold: remove one jurisdiction, induce **and** merge on the remaining 26,
then project every document onto that schema and score only pairs involving
the held-out one. 27 folds × 26 pairs. The held-out jurisdiction is never seen
during induction or merging.

The document is the unit of generalization: a statement-level split would leak
a jurisdiction's drafting conventions and function distribution across the
boundary.

| Configuration | dims | in-sample AUC | **LODO AUC** | in-sample conf | **LODO conf** |
|---|---|---|---|---|---|
| `I+Bdir` d=0.45, no merge | 156 | 0.812 | **0.799** | 0.890 | 0.850 |
| `I+Bdir` d=0.30 → merge 35 | 35 | 0.853 | **0.797** | 0.960 | **0.960** |
| `I+Bdir` d=0.35 → merge 45 | 45 | 0.853 | **0.783** | 0.960 | 0.930 |

### Two findings, pulling in opposite directions

**The convergence gain was overfitting.** 0.853 → 0.797, which is *below* the
unmerged baseline's held-out 0.799. The +0.041 reported in
[`TIER2.md`](TIER2.md) does not generalize to unseen jurisdictions and should
not be claimed. Selecting base × target on the same 325 pairs used to report
the number was the exact risk flagged there, and it materialized.

**The conformity gain is entirely real.** 0.960 in-sample → **0.960 held out**,
against the baseline's 0.850 — a genuine **+11 points**, with zero degradation
out of sample. Held-out separation also improves (Δsep +0.120 vs +0.060).

So the two-stage method's value is not where TIER2 claimed it. It does not
make two arbitrary jurisdictions more comparable; it makes *conformity to a
reference* far more accurately measurable, and that property transfers to
jurisdictions the schema has never seen.

That is arguably the better result. Conformity is the quantity that matches
MALDCA's expert rubric (which credits only shared positive features against
the UDRP), so **0.960 held-out conformity with no domain schema** is the
number worth defending.

---

## 3. Oracle relevance — refutes the attractive explanation

Same induced dimensions, same profiles, **only the per-dimension weights
change**.

### 35-dimension configuration

| Weighting | AUC | Δsep | conformity |
|---|---|---|---|
| uniform (current iggen) | 0.853 | +0.120 | 0.960 |
| **schema oracle** — weight = similarity to nearest of the 44 attribute texts | **0.845** | +0.128 | 0.960 |
| fitted oracle, in-sample (ceiling, not a result) | 0.906 | +0.222 | 0.960 |
| **fitted oracle, LODO weights** | **0.885** | — | — |

### 162-dimension configuration

| Weighting | AUC | conformity |
|---|---|---|
| uniform | 0.812 | 0.890 |
| schema oracle | 0.804 | 0.870 |
| fitted oracle, in-sample | 0.904 | 0.980 |
| fitted oracle, LODO weights | 0.864 | — |

### What this settles

**The 44 attribute *descriptions* carry no usable relevance signal.** Weighting
induced dimensions by similarity to the nearest attribute text does not help —
it slightly hurts (0.853 → 0.845; 0.812 → 0.804). Consistent with the recovery
experiment: cosine matching between attribute text and induced dimensions is
unreliable in both directions.

**Fitted relevance helps, but cannot close the gap.** Even a *perfect
in-sample* relevance oracle caps at **0.906**, and the honest held-out version
reaches 0.885.

Decomposing the distance from uniform induction to MALDCA:

```
induced, uniform weights          0.853
  + oracle relevance (LODO)       0.885    +0.032
  + oracle relevance (in-sample)  0.906    +0.053   <- absolute ceiling
                                    ...
MDCS_raw (44 hand-coded attrs)    0.979
MALDCA full                       0.994
```

**Relevance weighting accounts for at most ~38% of the remaining gap
(0.053 of 0.141), and ~23% under honest held-out fitting.** The other ~60–75%
is not knowing *which* dimensions matter — it is in the representation itself.

This **refutes** the hypothesis that the schema's contribution is purely
task-defined relevance. The clean "representation learning vs task-defined
relevance" story does not hold: the hand-coded attributes are also encoding
distinctions the induced representation does not contain — plausibly the
typed, normalized, cross-document *comparability* of a slot like
`three_element_conjunctive_test`, which an induced cluster of surface phrases
approximates but does not equal.

---

## 4. Revised state of the evidence

| Question | Status |
|---|---|
| Do pooled embeddings capture this structure? | No — 0.640 |
| Can IG extraction recover usable structure? | Yes — 0.80 held out |
| Is extraction completeness the bottleneck? | No |
| Is actor normalization the bottleneck? | No (+0.003) |
| Is Cac unused signal? | Partly — conformity only |
| Does the clustering threshold explain it? | No |
| Does fine→merge help **convergence**? | **No, out of sample** (0.797 vs 0.799) |
| Does fine→merge help **conformity**? | **Yes, strongly and it generalizes** (0.960 vs 0.850) |
| Are induced clusters legally coherent? | Partly — 0.71 size-weighted; failures trace to extraction |
| Does shared absence cause pathology? | Yes — very strong, invariant across 8 representations |
| Is the MALDCA gap explained by relevance? | **No** — at most ⅓ of it |
| Does it generalize to unseen jurisdictions? | **Yes for conformity**, at baseline level for convergence |

### The claim that now survives

> Institutional-function dimensions induced from a corpus with **no domain
> schema**, compared under absence-aware scoring, identify conformity to a
> reference instrument at **AUC 0.960 on jurisdictions never seen during
> induction** — against 0.850 for unmerged induction and 0.640 for pooled
> multilingual embeddings. Symmetric convergence between arbitrary
> jurisdictions remains harder (≈0.80 held out) and is not improved by
> consolidation, actor normalization, condition matching, or relevance
> weighting.

### What should happen next

1. **Human dual-coded annotation** (200–300 statements). Now the single
   highest-value outstanding item: §1 shows cluster failures trace to
   extraction failures, so the extraction numbers carry more weight than
   before.
2. **Human adjudication of the coherence sheet** — §1 is a model judging a
   model.
3. **Do not make the two-stage merge the default for convergence.** §2 shows
   no held-out convergence benefit. Make it the default *for conformity*, where
   the benefit is large and transfers.
4. **Cross-domain transfer** (DPDP/GDPR) — the conformity result is the one
   worth testing there, since it is the one that generalizes.
5. **Stop representation engineering.** Six interventions, one surviving
   held-out gain, and the oracle bounds what relevance can add. The remaining
   gap is a finding to characterize, not a target to close.

---

## 5. Reproducing

```bash
source /var/tmp/maldca/env.sh && cd $MALDCA_ROOT/code
$PY -m iggen.eval.lodo   --statements $MALDCA_ROOT/results/best_statements.json \
      --configs 0.45:0 0.30:35 0.35:45
$PY -m iggen.eval.oracle --statements $MALDCA_ROOT/results/best_statements.json \
      --base-distance 0.30 --target 35
```

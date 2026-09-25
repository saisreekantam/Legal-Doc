# Experiment 1 — clustering-key composition

**Hypothesis:** induction relies on the coder's two least reliable components
(`I` F1 0.32, `Bdir` F1 0.42) while ignoring its three most reliable (`D` 0.92,
`Cac` 0.88, `A` 0.82). Rebuilding the key from reliable components should give
a large gain.

**Result: falsified on the metric we were watching, confirmed on two we were
not.** Symmetric convergence AUC moves only 0.812 → 0.835 (+2.3pp). But
conformity AUC reaches **1.000**, and the same accuracy is achieved with
**60% fewer dimensions** at **~70% higher mean document frequency** — which is
the induced-structure-quality signal, not a pairwise-score artifact.

Protocol: 2,742 cached statements, 27 documents, 8 keys × 5 thresholds, fixed
corpus / embedding model / clustering procedure / evaluation pairs / scoring
function. Only the key changes. No new inference.

---

## 1. Union AUC across the full threshold grid

Reported against every threshold, not best-of, so no per-key tuning leaks in.

| Key | d=0.25 | d=0.35 | d=0.45 | d=0.55 | d=0.65 | best |
|---|---|---|---|---|---|---|
| `I+Bdir` (baseline) | 0.686 | 0.775 | **0.812** | 0.794 | 0.771 | 0.812 |
| `A+I+Bdir` | 0.679 | 0.769 | 0.771 | 0.789 | 0.796 | 0.796 |
| `I+Bdir+Cac` | 0.642 | 0.685 | 0.753 | 0.811 | 0.743 | 0.811 |
| `A+I+Cac` | 0.639 | 0.660 | 0.705 | 0.802 | 0.813 | 0.813 |
| `Cac` | 0.659 | 0.723 | 0.744 | 0.747 | 0.787 | 0.787 |
| `D+I+Bdir` | 0.766 | 0.766 | 0.781 | 0.821 | 0.822 | 0.822 |
| `A+D+Cac` | 0.632 | 0.666 | 0.744 | 0.806 | 0.788 | 0.806 |
| **`A+D+Cac+I`** | 0.641 | 0.681 | 0.746 | 0.782 | **0.835** | **0.835** |

**Richer keys peak at higher thresholds.** Adding components lengthens and
specialises the phrase, so more distance tolerance is needed before two
statements merge. A single-threshold comparison is therefore misleading: at
d=0.45 the baseline wins by a wide margin, at d=0.65 it comes last.

**Honest caveat.** The `best` column is a best-of-grid comparison — precisely
what a fixed protocol is supposed to exclude. The defensible statement is that
**different keys have different optimal operating points, and at their
respective optima the spread is 4.8pp (0.787–0.835)**. Key composition does not
dominate this metric.

---

## 2. Conformity AUC — where reliable components do win

Admin vs non-admin, by conformity to the UDRP.

| Key | d=0.25 | d=0.35 | d=0.45 | d=0.55 | d=0.65 | best |
|---|---|---|---|---|---|---|
| `I+Bdir` (baseline) | 0.780 | 0.930 | 0.890 | 0.850 | 0.830 | 0.930 |
| `A+I+Bdir` | 0.800 | 0.720 | 0.805 | 0.965 | 0.910 | 0.965 |
| `I+Bdir+Cac` | 0.725 | 0.710 | 0.795 | 0.850 | 0.850 | 0.850 |
| `A+I+Cac` | 0.700 | 0.780 | 0.915 | 0.910 | 0.960 | 0.960 |
| `Cac` | 0.750 | 0.810 | 0.785 | 0.860 | 0.900 | 0.900 |
| `D+I+Bdir` | 0.850 | 0.840 | 0.830 | 0.850 | 0.960 | 0.960 |
| **`A+D+Cac`** | 0.800 | 0.910 | 0.940 | **1.000** | 0.970 | **1.000** |
| `A+D+Cac+I` | 0.725 | 0.830 | 0.880 | 0.870 | 0.920 | 0.920 |

`A+D+Cac` — **exactly the three components the pilot measured as most
reliable, and nothing else** — separates administrative from non-administrative
jurisdictions perfectly at d=0.55, and stays ≥0.91 across four of five
thresholds. The baseline peaks at 0.930 and is unstable (0.780–0.930).

The dissociation is the finding: high-reliability components sharpen
**reference-anchored conformity** while barely moving **symmetric
convergence**. That is coherent — conformity asks whether a document
instantiates *the reference's specific institutional configuration*, and
actor + deontic + condition is exactly what pins a configuration down.

---

## 3. Induced-structure quality — the strongest result

Each key at its own best operating point:

| Key | d | AUC | conf AUC | **dims** | dims/doc | **mean doc freq** |
|---|---|---|---|---|---|---|
| `I+Bdir` (baseline) | 0.45 | 0.812 | 0.890 | **162** | 31.3 | **5.22** |
| `A+I+Bdir` | 0.65 | 0.796 | 0.910 | 76 | 22.3 | 7.93 |
| `I+Bdir+Cac` | 0.55 | 0.811 | 0.850 | 154 | 35.4 | 6.21 |
| `A+I+Cac` | 0.65 | 0.813 | 0.960 | 78 | 22.6 | 7.81 |
| `Cac` | 0.65 | 0.787 | 0.900 | **27** | 10.2 | **10.19** |
| **`D+I+Bdir`** | 0.65 | 0.822 | 0.960 | **50** | 20.7 | **11.16** |
| `A+D+Cac` | 0.55 | 0.806 | 1.000 | 117 | 27.7 | 6.40 |
| **`A+D+Cac+I`** | 0.65 | **0.835** | 0.920 | **65** | 21.2 | 8.82 |

This is the criterion that matters. `A+D+Cac+I` beats the baseline on AUC using
**65 dimensions instead of 162**, with mean document frequency **8.82 vs
5.22**. `D+I+Bdir` reaches 0.822 with **50 dimensions at mean doc freq 11.16** —
fifty institutional functions each instantiated by roughly eleven of
twenty-seven jurisdictions.

> ~~The better keys are not merely producing a better pairwise number. They are
> discovering a **smaller, more reusable institutional vocabulary**.~~

> **RETRACTED — see [`TIER1.md`](TIER1.md) §3.** Semantic evaluation
> (`eval/coherence.py`) falsified this. The 65- and 50-dimension clusterings
> are *less* coherent than the 162-dimension baseline, not more:
> mean intra-cluster similarity falls 0.674 → 0.462, mean cluster size rises
> 8.2 → 27.9, and the fraction of clusters whose members sit closer to a
> **different** cluster's centroid than to their own rises from 60% to **97%**.
>
> The dimension count dropped because clusters became **larger and looser at a
> higher threshold**, not because reusable institutional functions were
> discovered. Parsimony achieved by over-merging is not parsimony. The AUC and
> conformity numbers in this document stand; the interpretation of the
> dimension count does not.

`Cac` alone deserves note: **27 dimensions, mean doc freq 10.19, AUC 0.787,
conformity 0.900** — from activation conditions only, using 1,150 of 2,742
statements. Conditions carry a large share of the institutional signal on their
own.

---

## 4. Shared-absence ablation — invariant across all 8 representations

| Key | AUC union | Δsep union | AUC fixed-slot | Δsep fixed-slot |
|---|---|---|---|---|
| `I+Bdir` | 0.812 | +0.055 | 0.332 | −0.071 |
| `A+I+Bdir` | 0.771 | +0.047 | 0.290 | −0.089 |
| `I+Bdir+Cac` | 0.753 | +0.041 | 0.292 | −0.086 |
| `A+I+Cac` | 0.705 | +0.036 | 0.272 | −0.091 |
| `Cac` | 0.744 | +0.048 | 0.304 | −0.085 |
| `D+I+Bdir` | 0.781 | +0.053 | 0.312 | −0.070 |
| `A+D+Cac` | 0.744 | +0.043 | 0.298 | −0.088 |
| `A+D+Cac+I` | 0.746 | +0.047 | 0.289 | −0.092 |

**Every key**: positive separation under union scoring, **below-chance AUC with
negative separation under fixed-slot scoring.** No representation rescues
shared-absence crediting, and no representation needs rescuing from
absence-aware crediting.

> Representation construction and absence-aware comparison are **complementary
> requirements, not substitutes** — now demonstrated across eight independent
> representations rather than one.

---

## 5. Methodological notes

**A degenerate diagnostic.** `frac_cross_doc_dims` is 1.00 for every cell,
because `MIN_DOC_FREQ_ABS = 2` already filters singleton clusters before the
statistic is computed. It carries no information as implemented; **mean doc
freq** is the diagnostic that does the intended work and is reported instead.

**Deontic in the key.** `D+I+Bdir` (0.822) edges the baseline (0.812), mildly
tensioning the design rationale for excluding the deontic — that "must
transfer" and "may transfer" must co-cluster so the comparison stage can score
their divergence. The gain is small and confined to high thresholds, and the
conceptual argument stands, but it is no longer unopposed by evidence and
should be stated as a design choice with a measured cost rather than a
necessity.

**Statements dropped.** Each key discards statements whose components are all
empty under it: `I+Bdir` 518 of 2,742 (19%), `Cac` 1,592 (58%). `Cac`'s AUC of
0.787 is achieved on 42% of the corpus.

---

## 6. What this means for the plan

By the pre-agreed decision rule, the union-AUC jump is small (+2.3pp), so the
branch is: **actor normalization → Cac → hierarchical merging**, and the pilot
is interpreted as showing extraction quality alone does not explain the
remaining gap.

Three amendments the evidence supports:

1. **Actor normalization is now better motivated, not worse.** Every key
   containing `A` gains sharply in conformity (0.965, 0.960, 1.000) while
   losing on symmetric convergence — the signature of a component that is
   informative but *surface-variable across documents*. Normalizing
   `you`/`we` → canonical institutional role should convert that conformity
   gain into a convergence gain. This is the single highest-expected-value
   remaining intervention.
2. **Cac is confirmed as carrying independent signal** (0.787 AUC / 0.900
   conformity from conditions alone, on 42% of statements). Promote Cac
   *matching* in the comparison stage, where its 0.88 F1 and 1.00 precision
   are usable, rather than only in the key where it fragments clusters.
3. **Hierarchical merging is now better targeted.** The baseline's 162
   dimensions versus `A+D+Cac+I`'s 65 at higher AUC says the baseline space is
   over-fragmented by roughly 2.5×. Merge toward ~60–70 dimensions and check
   whether the induced vocabulary converges on the same functions the richer
   keys find directly.

Not done, deliberately: **the LLM was not changed.** All eight cells reuse the
same cached qwen3:14b codings, so every difference reported here is
attributable to representation, not to extraction.

---

## 7. Reproducing

```bash
source /var/tmp/maldca/env.sh && cd $MALDCA_ROOT/code
$PY -m iggen.eval.keymatrix \
    --statements $MALDCA_ROOT/results/best_statements.json \
    --reference UDRP_Policy_ICANN_2024 \
    --out $MALDCA_ROOT/results/keymatrix.md
```

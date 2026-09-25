# Tier 2 — hierarchical merging over induced dimensions

**The strongest result in the project: the first intervention that improves
every diagnostic at once.** Induce *finer* than you want, then merge whole dimensions:
AUC 0.812 → **0.853**, conformity 0.890 → **0.960**, coherence −0.011 →
**+0.165**, dimensions 162 → **35**.

It also settles the question Tier 1 got wrong. Fewer dimensions is not
intrinsically better — but fewer dimensions reached *by the right route* is.

---

## 1. The two routes to parsimony are not equivalent

Both reach ~40–65 dimensions from the same 2,742 statements. Nothing else
differs: same codings, same embedder, same evaluation pairs.

| Route | dims | mean size | intra-sim | separation | % sep<0 | AUC |
|---|---|---|---|---|---|---|
| **Loosen the statement threshold** (Tier 1) | 65 | 27.9 | 0.462 | **−0.214** | **97%** | 0.835 |
| **Induce fine, merge dimensions** (this) | 45 | 18.4 | **0.697** | **+0.110** | 33% | **0.853** |

Same ballpark count, opposite cluster quality. Loosening the threshold sweeps
individual statements into ever-larger blobs; merging joins already-coherent
groups and preserves their tightness. **Parsimony is not one thing — how you
get there determines whether it means anything.**

---

## 2. Base granularity × merge target

`I+Bdir`, three base thresholds, merged down. Separation = mean intra-cluster
similarity minus nearest-other-cluster similarity; positive means clusters are
tighter internally than they are close to their neighbours.

### base d=0.45 → 162 dimensions (the previous default)

| dims | intra | separation | % sep<0 | AUC | conf |
|---|---|---|---|---|---|
| 162 | 0.674 | −0.011 | 60% | 0.812 | 0.890 |
| 130 | 0.670 | +0.003 | 49% | 0.820 | 0.920 |
| 90 | 0.643 | −0.011 | 56% | 0.829 | 0.880 |
| 49 | 0.596 | −0.042 | 63% | 0.788 | 0.860 |

### base d=0.35 → 125 dimensions

| dims | intra | separation | % sep<0 | AUC | conf |
|---|---|---|---|---|---|
| 125 | 0.767 | +0.077 | 28% | 0.775 | 0.930 |
| 60 | 0.721 | +0.114 | 28% | 0.825 | **0.960** |
| **45** | 0.697 | +0.110 | 33% | **0.853** | **0.960** |
| 35 | 0.674 | +0.104 | 40% | 0.842 | **0.960** |
| 25 | 0.596 | +0.019 | 48% | 0.847 | **0.960** |

### base d=0.30 → 108 dimensions

| dims | intra | separation | % sep<0 | AUC | conf |
|---|---|---|---|---|---|
| 108 | 0.811 | +0.112 | 12% | 0.758 | 0.910 |
| 50 | 0.757 | +0.169 | 18% | 0.835 | 0.940 |
| 40 | 0.736 | +0.172 | 25% | 0.836 | 0.950 |
| **35** | 0.718 | **+0.165** | 29% | **0.853** | **0.960** |
| 25 | 0.635 | +0.091 | 36% | 0.834 | 0.950 |

### base d=0.25 → coherence keeps rising, AUC does not

35 dimensions reaches separation **+0.241** (17% negative) but AUC falls to
0.793. Past a point the clusters are tight because they are trivial.

---

## 3. Recommended configuration

**`I+Bdir`, base distance 0.30, merged to 35 dimensions.**

| Metric | Baseline (162 @ d=0.45) | This | Δ |
|---|---|---|---|
| Mechanism AUC | 0.812 | **0.853** | +0.041 |
| Conformity AUC | 0.890 | **0.960** | +0.070 |
| Mean separation | −0.011 | **+0.165** | +0.176 |
| Intra-cluster similarity | 0.674 | **0.718** | +0.044 |
| Clusters with sep<0 | 60% | **29%** | −31pp |
| Dimensions | 162 | **35** | −127 |

Chosen over the equally-scoring `d=0.35 → 45` cell because it matches on AUC
(0.853) and conformity (0.960) while being better on coherence (+0.165 vs
+0.110), tightness (0.718 vs 0.697) and parsimony (35 vs 45).

Against the published baselines this now reads:

```
BM25 0.404 · Legal-BERT 0.433 · MPNet 0.604 · LaBSE 0.640
   → iggen 0.853  (35 induced dimensions, no domain schema)
      → MDCS_raw 0.979 · MALDCA 0.994  (44 hand-written attributes)
```

---

## 4. The honest caveat about 0.853

**This is a best-of-24 cell** (3 base thresholds × 8 merge targets), selected on
the same 325 evaluation pairs used to report it. That is precisely the hidden
optimisation risk that the Experiment 1 protocol was designed to exclude, and
the number should not be quoted as if it were held out.

What survives that objection is the **plateau**, not the peak. At base 0.35,
AUC sits at 0.84–0.85 across every merge target from 25 to 45 dimensions
(0.847, 0.843, 0.842, 0.846, 0.853), and conformity is 0.960 at all of them.
The defensible claim is:

> Merging from a fine base yields **AUC ≈ 0.84–0.85 and conformity ≈ 0.96
> across a broad range of merge targets (25–50 dimensions)**, versus 0.812 /
> 0.890 for the unmerged baseline — with positive cluster separation
> throughout, which no previously tested configuration achieved.

A held-out split (or leave-one-document-out) is needed before the single figure
0.853 goes in a paper.

> **UPDATE — the held-out test was run and 0.853 did NOT survive.** Under
> leave-one-document-out induction ([`TIER3_VALIDATION.md`](TIER3_VALIDATION.md)
> §2), this configuration scores **0.797**, versus **0.799** for the unmerged
> baseline. The convergence gain reported in this document was overfitting to
> the corpus the schema was induced from, and **must not be claimed**.
>
> What did survive, completely, is the **conformity** gain: **0.960 in-sample →
> 0.960 held out**, against 0.850 for the baseline. The two-stage method's real
> value is reference-anchored conformity, not symmetric convergence. Sections 1
> and 2 below (cluster quality, geometry) stand as measured; every convergence
> AUC in this document is in-sample only.

---

## 5. What this does and does not settle

**Settles.** Tier 1 §3's retraction was correct but incomplete. Fewer
dimensions obtained by loosening the threshold is over-merging (separation
−0.214, 97% incoherent). Fewer dimensions obtained by merging a fine base is
genuine consolidation (separation +0.165, 29% incoherent) — the first
configuration in the project exhibiting **positive average geometric
separation**, although **size-weighted separation remains modest (+0.014)**.
Whether that geometry corresponds to legal-functional coherence is a separate
question, settled only by independent adjudication, not by this metric.
The claim Tier 1 could not support is now supported, by a different mechanism
than Tier 1 proposed.

**Does not settle.** Intrinsic separation remains circular — it scores an
embedding-derived clustering with the embedding that produced it. It can now
say the 35-dimension space is *geometrically* coherent where earlier spaces
were not; it still cannot certify those 35 dimensions as *legally* meaningful.
A blind adjudication sheet for this configuration is generated at
`results/coherence_sheet_final.md` (24 clusters, labels and document names
withheld) and remains outstanding.

**An important qualification hidden in the averages.** Mean separation is
+0.165, but **size-weighted separation is only +0.014** — the large clusters
are far less coherent than the small ones, and they hold most of the
statements. Inspection of the four largest bears this out:

| Cluster | n | docs | Contents | Verdict |
|---|---|---|---|---|
| M0001 | 72 | 18 | "submitted in electronic form", "by email", "sent by e-mail", "be submitted electronically" | tight — one function |
| M0010 | 132 | 22 | "cancel, transfer or otherwise make changes to domain name registrations", "cancel or transfer a registered domain name" | tight — one function |
| M0022 | 60 | 19 | "implement the decision", "make a decision", "render his decision", "publish the decision" | thematic — *making*, *implementing* and *publishing* a decision are distinct institutional acts |
| M0004 | 59 | 15 | "submit a complaint", "grant the complaint", "transmit the complaint" | thematic — different actors doing different things to the same object |

So roughly half the large clusters are genuine single functions and half are
topic groupings that conflate distinct acts. That is consistent with 29% of
clusters showing negative separation, and it is the specific weakness the
adjudication pass should quantify. **Quote the mean separation only alongside
the weighted figure**; reporting +0.165 alone would overstate the result.

**Also unchanged:** the gap to MALDCA's 0.994 is still ~14 points, and four
representational interventions have now failed to close it. The explanation
remains that the 44 hand-written attributes encode *which functions matter*,
which no amount of induction quality supplies.

---

## 6. Reproducing

```bash
source /var/tmp/maldca/env.sh && cd $MALDCA_ROOT/code
$PY -m iggen.eval.merge --statements $MALDCA_ROOT/results/best_statements.json \
      --key I+Bdir --base-distance 0.30 --targets 60 50 45 40 35 30 25 20
```

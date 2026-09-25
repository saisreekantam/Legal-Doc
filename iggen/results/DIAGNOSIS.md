# Diagnosis: the 0.086 convergence, and what the corpus actually is

Investigation of the four questions raised after the first full run. Headline:
**the low absolute convergence is not a defect to fix — it is the correct scale
for an absence-aware metric, and the "healthy-looking" alternative is
catastrophically worse.** Proven by controlled ablation below.

---

## 0. Corpus verification (blocking check — done first)

| Check | Result |
|---|---|
| File count in experimental corpus | **27** |
| Byte-identical duplicates (MD5 over all files) | **none** |
| USA duplicate | **removed before the run** — never entered the experiment |

The duplicate (`usa_usdrp.pdf` ≡ `ustld2007_33_appg_usdrp_0.pdf`, same MD5,
188,241 bytes) still sits in `maldca/data/wang_10_countries/`. It did **not**
contaminate iggen. **Whether it contaminated the original 27-country MALDCA
run is still open and worth checking** — if it did, one "country pair" was a
document compared against itself.

**`Dispute_Resolution_Policy_WIPO_1.pdf` is Ireland**, not a stray WIPO
template: 45 mentions of `.ie`, 17 of `IEDR` (IE Domain Registry), which uses
WIPO as its dispute provider. Legitimate corpus member, misleading filename —
rename to `ireland_iedr.pdf`.

### The zero-dimension document: Vietnam

`vietnam_vndrp.txt` is **2,420 bytes** — the smallest in the corpus by 3×. It
is not the policy instrument. It is a summary page that *defers* to the
instruments:

> "Disputes arising in civil or commercial relations concerning the use of
> domain names … shall be settled by the methods prescribed in **Article 76 of
> the Law on Information Technology**"
>
> "All '.VN' domain name disputes are resolved according to the methods further
> defined in **Decree 72/2013/NĐ-CP**"

It yields 10 institutional statements and 0 induced dimensions. **That zero is
diagnostic, not a bug** — the pipeline reported "there is almost nothing
codeable here" instead of fabricating structure. A cosine baseline gave this
same document a comfortable 0.514 (paper 2 §8, judicial–judicial LaBSE mean)
and told you nothing.

**This matters for paper 1.** Its headline anomaly — "Vietnam is a critical
anomaly … MALDCA classifies it as divergent" — rests on the thinnest, most
derivative document in the corpus. The conclusion may well be right (Decree
72/2013 does route to courts), but the *evidence base* is 2.4KB of secondary
summary. Get the actual instrument or downgrade the claim.

### A systematic corpus property: shell instruments

Several policies incorporate their procedure **by reference** to a separate
rules document, which structurally caps how many dimensions they can
instantiate:

| Document | Externalizes to | Dimensions |
|---|---|---|
| UDRP Policy | UDRP Rules | 22 |
| Ireland (IEDR) | WIPO `.ie` Rules of Procedure | 7 |
| Vietnam | Decree 72/2013, Law on IT Art. 76 | 0 |

Verified on the UDRP Policy text: `three-member` 0 hits, `single-member` 0,
`deadline` 0, `qualification` 0. **~17 of the 44 hand-written attributes
describe content that is not in the Policy at all.** Any document-level
comparison — MALDCA's included — is confounded by whether a jurisdiction
publishes one instrument or two.

---

## 1. Where exactly are the missing matches?

[`diagnose.py`](../eval/diagnose.py) on 20 same-mechanism pairs, 992
dimensions present in one document but not the other. For each, it locates the
nearest statement in the *other* document by function-phrase similarity.

| Diagnosis | Count | Share | Meaning |
|---|---|---|---|
| clustering failure (≥ 0.75) | 11 | **1%** | other doc does perform this function; fragmentation hid it |
| borderline (0.55–0.75) | 542 | **55%** | related counterpart exists but did not merge |
| absent or extraction miss (< 0.55) | 439 | **44%** | genuine absence, or a coder miss |

**Hard clustering failure is negligible (1%).** The mass is in the borderline
band. Manual adjudication of a sample finds it genuinely mixed — real matches
(`Notification Obligations` ↔ `send the Registrar`, 0.74; `Panelist
Appointment` ↔ `appoint (indicate the name of the chosen arbitrator)`, 0.63)
alongside non-matches and degraded extractions (`give them`, `be awarded`,
`enforce a decision a decision`).

---

## 2. Two hypotheses tested and FALSIFIED

### H1: contentless extractions are diluting the clusters — **wrong**

The extraction audit over 2,339 institutional statements found real defects:

| Defect | Rate |
|---|---|
| no Object (Bdir/P) | **52.1%** |
| no Deontic, despite being typed regulative/constitutive | **28.4%** |
| function phrase ≤ 2 words | 13.8% |
| non-party-looking actor | 8.1% |
| empty actor | 5.2% |
| empty function phrase | 4.9% |

I predicted that filtering these out would raise convergence. **It does the
opposite** ([`filter_test.py`](../eval/filter_test.py)):

| Filter | Kept | Dims | AUC | same |
|---|---|---|---|---|
| baseline (all) | 2742 | 162 | **0.812** | **0.086** |
| function phrase ≥ 4 words | 1818 | 132 | 0.766 | 0.073 |
| has Object | 1121 | 84 | 0.693 | 0.061 |
| has Deontic | 1674 | 125 | 0.665 | 0.070 |
| has Deontic + Object + ≥4w | 803 | 63 | 0.629 | 0.049 |

Every quality filter *reduces* AUC and convergence, monotonically. The
low-quality statements are carrying signal, not noise. **My inference from the
audit was wrong** and the coding-defect rates, while real and worth fixing, are
not the binding constraint on convergence.

### H2: linkage is too conservative — **partly right, but fragile**

| Linkage | Dist | Dims | /doc | AUC | same | cross | conformity AUC |
|---|---|---|---|---|---|---|---|
| **single** | **0.25** | 59 | 11.3 | **0.818** | **0.113** | 0.039 | **0.950** |
| single | 0.35 | 28 | 4.1 | 0.558 | 0.040 | 0.022 | 0.550 |
| single | 0.45 | 1 | 0.1 | 0.502 | 0.002 | 0.000 | 0.500 |
| average | 0.45 | 162 | 31.3 | 0.812 | 0.086 | 0.031 | 0.890 |
| average | 0.55 | 138 | 32.4 | 0.794 | 0.110 | 0.050 | 0.850 |
| complete | 0.45 | 182 | 28.8 | 0.757 | 0.057 | 0.022 | 0.840 |

Single linkage at 0.25 is the best configuration found — **AUC 0.818,
conformity AUC 0.950** — but it collapses to 1 dimension by distance 0.45
(chaining). Average linkage holds a broad plateau. **Report both**: single@0.25
for peak numbers, average@0.45 for the robustness claim, and disclose the
fragility.

---

## 3. The real explanation — and it inverts the concern

`convergence` divides by the **union** of dimensions present in either
document, excluding shared absence. With ~31 present each and ~10 shared, the
union is ~52, so convergence is capped near 10/52 ≈ 0.19 *even with perfect
agreement*. 0.086 means ≈ 0.45 mean agreement on the shared dimensions.

MDCS divides by a **fixed 44-slot vector** where both-absent scores as
agreement. **These are different denominators, not different performance
levels.** Comparing 0.086 against MDCS's 0.753 is a category error.

Controlled ablation — same codings, same 162 dimensions, same profiles, same
agreement function, **only the denominator changes**:

| Denominator | mean same | mean cross | Δsep | AUC |
|---|---|---|---|---|
| union, absence-aware (ours) | 0.086 | 0.031 | **+0.055** | **0.812** |
| fixed slots, MDCS-style | 0.671 | 0.743 | **−0.072** | **0.332** |

The fixed-slot version produces numbers in MDCS's familiar range (0.671) — and
is **below chance, with negative separation**. Cross-mechanism pairs score
*higher* than same-mechanism pairs.

The mechanism is exactly MALDCA's known failure: with 162 dimensions and only
~15–31 present per document, ~130 slots are absent-in-both for every pair and
each scores 1.0. Sparse documents therefore have *more* both-absent slots and
score *higher*. Sparse × sparse — which is precisely judicial × judicial —
gets inflated.

> **This reproduces MALDCA's +0.521 judicial × judicial error from first
> principles, on independent data, as a pure consequence of crediting shared
> absence.** It is the strongest validation the project has for its own central
> design claim, obtained as a one-line ablation.

**Conclusion: 0.086 is the correct scale. 0.671 is the pathological one.** The
comparable quantities across systems are Δsep and AUC, not the raw level. If a
0–1 presentation scale is wanted, rescale against the corpus maximum — do not
change the denominator.

---

## 4. What to do next (revised by the evidence)

1. **Do not "fix" absolute convergence by changing the scoring formula.** §3
   shows the alternative is below chance. Report Δsep/AUC and, if needed, a
   rescaled presentation value.
2. **Human-coded IG evaluation is still the top credibility item** — §2's audit
   gives automated defect rates but cannot answer "is the coder right?", and
   the filter result proves defect rates alone do not predict downstream
   quality. Needs Bushouse et al.'s per-component precision/recall/F1 on a
   sample of 100–200 statements, dual-coded.
3. **Re-adjudicate attribute recovery off cosine** — unchanged from before, and
   §3 makes the point sharper: cosine thresholds are deciding answers
   throughout, and every one of them should be replaced by blind LLM/human
   adjudication with a written rubric (same / related / different).
4. **Fix the corpus**: rename Ireland, obtain Vietnam's actual instrument or
   drop it with justification, and check whether the USA duplicate contaminated
   the MALDCA run.
5. **Push 0.812 → 0.90 without domain knowledge**: the untried levers are now
   actor normalization across documents (`you`/`we` ↔ `Respondent`/`Registrar`),
   hierarchical merging of synonymous functions, and condition (Cac) matching.
   Linkage and quality filtering are exhausted.

---

## 5. Reproducing

```bash
source /var/tmp/maldca/env.sh && cd $MALDCA_ROOT/code
$PY -m iggen.eval.diagnose    --result $MALDCA_ROOT/results/best_result.json \
      --statements $MALDCA_ROOT/results/best_statements.json --max-pairs 20
$PY -m iggen.eval.filter_test --statements $MALDCA_ROOT/results/best_statements.json \
      --linkage average complete
```

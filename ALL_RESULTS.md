# All results: 44 attributes → IG induction → embedding probes

One ledger for every measured number, in the order the work happened. Deeper
argument lives in the linked documents; this is the numbers.

**Three systems, one question — can legal documents be compared structurally?**

| Phase | System | Headline |
|---|---|---|
| 0 | Text-similarity baselines | 0.382–0.640 AUC; two *below chance* |
| 1 | **MALDCA** — 44 hand-written attributes | **0.994** AUC, but the schema *is* the domain knowledge |
| 2 | **iggen** — IG 2.0 + induced schema | **0.960** conformity held out, no schema at all |
| 3 | **Probes** — what's inside LaBSE | Structure is present and *degraded at pooling*, not absent |
| 4 | **Cross-domain** — EU adequacy | **Does not transfer** (LODO 0.400) — label mismatch or n=12 |

---

# Phase 0 — Baselines

All on the 27-document NDRP corpus, 351 pairs, positive = same mechanism.
Source: `paper2_findings.md`.

| System | AUC | Δsep |
|---|---|---|
| BERTScore (mBERT) | 0.382 | −0.024 |
| BM25 | 0.404 | −0.002 |
| Legal-BERT | 0.433 | −0.037 |
| MPNet-multilingual | 0.604 | +0.031 |
| LaBSE cosine | 0.640 | +0.045 |

**Two are below chance.** Within a policy family, cross-mechanism pairs share
*more* vocabulary than same-mechanism pairs — surface similarity is negatively
correlated with structural similarity.

LaBSE's whole dynamic range across the structural spectrum is **0.075 cosine**
(admin–admin 0.589, cross 0.541, judicial–judicial 0.514). Its F1 of 0.779 on a
69%-positive task is roughly what a constant-yes predictor gets.

**Implementation defect found:** `section_mapper.py:53` assumes LaBSE truncates
at 512 tokens; the installed model sets `max_seq_length: 256`. ~30–45% of every
section fed to the mapper was silently discarded.

---

# Phase 1 — MALDCA, 44 hand-written attributes

| Metric | Value |
|---|---|
| MDCS_raw | 0.979 |
| **MALDCA full** | **0.994** |
| κ vs "expert coding" | 0.875 — *but that coding is the project's own* |

### Per-dimension ablation — the finding that shaped everything after

| Dimension | AUC |
|---|---|
| **FE** — presence/absence of formal elements | **0.990** |
| CC — contextual compatibility | 0.946 |
| PS — procedural structure | 0.712 |
| OS — operational standards | 0.685 |
| **NF** — modal-verb counting | **0.562** |

Presence/absence carries the task; counting modals does not.

### Known failures

| Failure | Magnitude |
|---|---|
| Judicial × judicial over-estimation | **+0.521** vs expert 0.000 |
| Cross-script under-estimation (Cyrillic/Turkish) | **−0.206** |
| Semantic false positives, cross-mechanism pairs | 58.2% |

### Validity problems found

- **~17 of the 44 attributes are not in the UDRP Policy at all** — they live in
  the UDRP *Rules*. Verified: `three-member` 0 hits, `single-member` 0,
  `deadline` 0, `qualification` 0.
- `usa_usdrp.pdf` ≡ `ustld2007_33_appg_usdrp_0.pdf` — **byte-identical** (MD5
  `22019aab…`).
- `vietnam_vndrp.txt` is **2,420 bytes of summary**, not the instrument; it
  defers to Decree 72/2013. Paper 1's headline anomaly rests on it.
- `Dispute_Resolution_Policy_WIPO_1.pdf` is **Ireland**, not a WIPO template.

Detail: [FINDINGS_LEGAL_DOCUMENT_COMPARISON.md](FINDINGS_LEGAL_DOCUMENT_COMPARISON.md)

---

# Phase 2 — iggen: IG 2.0 coding + induced schema

27 documents · 1,820 provisions · 2,742 statements · 402 LLM calls · 68 min.

### Single document, no attribute list

UDRP Policy alone → 20 provisions → 66 statements → 60 institutional →
**34 distinct institutional functions**, 22 actors. Deontic: must 39,
must_not 9, may 6.

### Core results

| Configuration | AUC | Conformity AUC |
|---|---|---|
| 162 dims @ d=0.45 (default) | 0.812 | 0.890 |
| best clustering key (`A+D+Cac+I`) | 0.835 | 0.920 |
| + actor normalization | 0.838 | 0.940 |
| fine base → merge to 35 dims | **0.853** | **0.960** |

### Leave-one-**document**-out — the reality check

| Configuration | in-sample | **LODO** | in-sample conf | **LODO conf** |
|---|---|---|---|---|
| 162 dims, no merge | 0.812 | **0.799** | 0.890 | 0.850 |
| 35 dims, fine+merge | 0.853 | **0.797** | 0.960 | **0.960** |

> **The convergence gain was overfitting** (0.853 → 0.797, below the unmerged
> baseline). **The conformity gain is entirely real** (0.960 → 0.960, +11 pts).

### Six interventions on convergence

| Intervention | Δ AUC |
|---|---|
| clustering-key composition (8 keys × 5 thresholds) | +0.023 in-sample, ~0 held out |
| actor normalization (3 modes + cannot-link) | +0.003 |
| Cac in comparison | −0.013 to +0.003 (conformity **+0.02**) |
| extraction-quality filtering | **−0.02 to −0.18** |
| linkage / threshold sweeps | ±0.03 |
| two-stage merge | +0.041 in-sample, **0 held out** |

### 🔑 The denominator ablation — strongest single result

Same codings, same 162 dimensions, same agreement function. **Only the
denominator changes.**

| Denominator | mean same | mean cross | Δsep | AUC |
|---|---|---|---|---|
| union (absence-aware) | 0.086 | 0.031 | **+0.055** | **0.812** |
| fixed slots (credits shared absence) | 0.671 | 0.743 | **−0.072** | **0.332** |

Below chance, with *negative* separation. Holds across **all 8** clustering
representations (0.272–0.332, every Δsep negative) **and** across learned
sparse codes (Phase 3). This reproduces MALDCA's +0.521 error from first
principles.

### Oracle — what the 44 attributes actually buy

| Weighting | AUC |
|---|---|
| uniform | 0.853 |
| **schema oracle** (44 attribute texts) | **0.845** — *no help* |
| fitted oracle, LODO | 0.885 |
| fitted oracle, in-sample **ceiling** | 0.906 |

**Relevance explains at most ~38% of the gap to 0.994, ~23% held out.** The
rest is in the representation.

### IG extraction quality

Blind provision-level pilot, n=13 provisions / 15 statements:

| Component | v3 (ungated) | v4 (gated) |
|---|---|---|
| Segmentation F1 | 0.90 | **0.95** |
| Statement-type accuracy | 100% | 100% |
| **D** — Deontic | 0.92 | **1.00** |
| **A** — Actor | 0.82 | **1.00** |
| **Cac** — Condition | 0.88 | 0.80 |
| **Bdir** — Object | 0.42 | 0.00 |
| **I** — Aim (exact / partial) | 0.32 / 0.56 | 0.10 / **0.90** |

> **The clustering key was built from the two *least* reliable components
> (`I`, `Bdir`) while the three most reliable (`D`, `Cac`, `A`) went unused or
> downstream.** The coder is not uniformly noisy — it is *selectively* noisy,
> precisely where induction consumes it.

### 🔑 IG conformance — the representation is not valid IG

Checked against the IG 2.0 spec, not against another run:

| Check | NDRP | DP |
|---|---|---|
| **hard violation (any)** | **54.7%** | **56.2%** |
| non-verbatim span (paraphrase) | 22.4% | 16.4% |
| deontic not an operator | 35.6% | 34.2% |
| missing necessary component | 7.9% | 8.2% |
| duplicate spans | 3.8% | 15.1% |

Root cause: iggen's coder had **no validation at all** — MALDCA's original
`_validate()` was never ported. A conformance gate (verbatim + deontic-operator
+ mechanical repair + targeted re-ask) brought violations to **0% on the gold
sample, 33.3% on a GDPR sample**, while *improving* segmentation recall
(0.87 → 0.91).

### Cluster quality

| Measure | Value |
|---|---|
| Blind functional coherence (24 clusters, size-weighted) | **0.707** |
| same / partial / different | 13 / 8 / 3 |
| Member precision | 0.779 |

All three `different` clusters are **extraction artifacts**, not clustering
failures. Missing-match decomposition: **1% clustering / 55% borderline /
44% absent-or-extraction**.

Detail: [RESULTS.md](iggen/results/RESULTS.md) ·
[DIAGNOSIS.md](iggen/results/DIAGNOSIS.md) ·
[ANNOTATION_QUALITY.md](iggen/results/ANNOTATION_QUALITY.md) ·
[TIER3_VALIDATION.md](iggen/results/TIER3_VALIDATION.md)

---

# Phase 3 — Probes: what is actually inside LaBSE

### Minimal-pair geometry (matched edit magnitude)

**SSR (controlled) = 1.58, CI [1.41, 1.78]** — LaBSE *does* distinguish
`shall→may` from `shall→must`. A prediction that SSR < 1 was **falsified**.

| Edit | Legal effect | Δcos |
|---|---|---|
| insert *"For the avoidance of doubt,"* | **none** | **0.0557** |
| `shall` → `shall not` | polarity inverted | 0.0181 |
| `shall` → `may` | obligation → permission | 0.0091 |
| `and` → `or` | conjunctive → disjunctive | 0.0048 |
| complainant ↔ respondent | **duty reassigned** | **0.0018** |

> An inert preamble moves the embedding **6×** further than inverting an
> obligation and **31×** further than swapping the bound party.

### 🔑 Where the information lives

| Representation | NDRP | DP |
|---|---|---|
| modal token only (**lexical ceiling**) | 0.980 | 0.948 |
| TF-IDF | 0.965 | 0.937 |
| **modal-token contextual state** | **0.9998** | **1.0000** |
| **LaBSE pooled** | **0.900** | **0.884** |

**Pooling costs ~8–10 AUC points** against a ceiling the surface trivially
provides. *(The token-state figure is partly tautological — it localises the
loss, it does not prove rich representation.)*

### Held-out lexical operators — the direction is not merely lexical

| Operator family | NDRP | DP |
|---|---|---|
| `shall`/`may` (in-train) | 0.912 | 0.906 |
| `must`/`may` **held out** | 0.918 | 0.903 |
| `is required to`/`is permitted to` **held out** | 0.891 | 0.874 |
| `is obliged to`/`is entitled to` **held out** | 0.820 | 0.811 |

Graceful decay, not collapse — **substantially abstract with a residual
lexical component**. Replicates across both corpora.

### Linear readout and cross-domain transfer

| Evaluated on | Raw SSR | Direction from NDRP | Direction from DP |
|---|---|---|---|
| NDRP | 0.315 | **2.574** | **2.459** *(transferred)* |
| DP | 0.303 | **2.224** *(transferred)* | **2.061** |

**cos(w_NDRP, w_DP) = 0.9347.** The readout reverses the dominance of inert
surface variation over deontic variation by **~50×** (6.12 → 0.115).

### ❌ Downstream — the readout does NOT become a method

| Corpus / ground truth | pooled cosine | structural readout |
|---|---|---|
| NDRP — mechanism | **0.647** | **0.539** |
| DP — **EU adequacy** | **0.500** | **0.459** |

Worse on both. Aggregate property profiles are not what the task depends on —
it turns on *which functions exist*. This is NF (0.562) rediscovered in
continuous form.

### (E) Nuisance-direction removal — partial win

| Method | deontic AUC | SSR | filler Δcos |
|---|---|---|---|
| baseline | 0.9006 | 0.315 | 0.0557 |
| all-but-the-top (k=1…16) | 0.876–0.890 | 0.320–0.330 | ~0.055 |
| **INLP — remove filler direction** | **0.8974** | **0.907** | **0.0173** |
| INLP — remove document identity | 0.8106 ↓ | 0.288 ↓ | 0.1293 ↑ |

SSR ×2.9 at almost no cost to signal. Still **< 1**. Anisotropy removal does
nothing; document style is entangled with structure and cannot be stripped.

### (A) Sparse dictionary — small gain, does not transfer

| Corpus | Best config | AUC (absence-aware) | AUC (fixed-slot) | baseline |
|---|---|---|---|---|
| NDRP | 256 feat, k=16 | **0.676** | 0.653 | 0.647 |
| DP | 512 feat, k=8 | **0.507** | 0.476 | 0.500 |

**Diagnosis:** documents fire **194–850 of 256–1024** features. Union over
~150 provisions **saturates the dictionary**, so presence/absence stops
carrying information. Same aggregation failure as the readout, one level up.

But the absence effect replicates again: at 1024/k=8, union **0.674** vs
fixed-slot **0.430**.

Detail: [PROBE_FINDINGS_LABSE.md](PROBE_FINDINGS_LABSE.md)

---

# Phase 4 — Cross-domain: EU adequacy from data-protection statutes ❌

The transfer test. Same pipeline, same code, new domain, **external** ground
truth (European Commission adequacy decisions). 12 statutes + GDPR as reference
· 1,967 provisions · 2,372 institutional statements · **33 induced dimensions**
· 70 min.

### Result: does not transfer

| Metric | In-sample | **Held out (LODO)** |
|---|---|---|
| Conformity AUC | 0.733 | **0.400** |
| Conformity separation | +0.066 | **−0.043** |
| Convergence AUC | — | **0.522** |

**Held-out conformity is below chance with negative separation.** The 0.960
achieved within the NDRP corpus does not reproduce here.

### Per-document conformity (held out) — the ranking is close to inverted

| Document | adequate? | conformity |
|---|---|---|
| **India — DPDP 2023** | **no** | **0.572** ← highest |
| Turkey — KVKK | no | 0.517 |
| Canada — PIPEDA | yes | 0.474 |
| Switzerland — FADP | yes | 0.433 |
| Saudi Arabia — PDPL | no | 0.431 |
| Japan — APPI | yes | 0.409 |
| China — PIPL | no | 0.351 |
| Philippines — DPA | no | 0.305 |
| Uruguay — Ley 18.331 | yes | 0.294 |
| Brazil — LGPD | no | 0.238 |
| **Argentina — Ley 25.326** | **yes** | **0.187** ← lowest |

### Two explanations, and they are not equally interesting

**1. Underpowered.** 11 labelled documents, below the ~15 floor this project
established for cluster discriminativeness — and only **33 induced dimensions**
survived (vs 162 on NDRP). LODO AUC on 11 points has enormous confidence
intervals. The runner flags this automatically.

**2. Construct mismatch — and this was predicted in advance.**
[GROUND_TRUTH_AUDIT.md](GROUND_TRUTH_AUDIT.md) §2 warned that *"a jurisdiction
can be substantively GDPR-aligned on the page and still lack adequacy… that
mismatch will show up as apparent errors that are not errors."*

The data is exactly that pattern. **India's DPDP and Turkey's KVKK rank 1st and
2nd** — both are textually GDPR-shaped and both lack adequacy for reasons
outside the statute (broad state exemptions; no adequacy finding despite a
near-copy of the 1995 Directive). Adequacy assesses enforcement capacity,
supervisory independence, judicial redress and government-access law. **The
pipeline reads only the text.**

> So this does not cleanly falsify the procedure. It shows the *label* is the
> wrong measurement for what the pipeline does — which is why a graded,
> statutory-content score (Greenleaf's 10 European principles) was identified
> as the better ground truth before the run, and remains the outstanding fix.

### Coder health in a new domain (with the conformance gate live)

| | |
|---|---|
| provisions coded | 1,967 (727 screened out) |
| clean on first try | 172 |
| fixed by targeted re-ask | 38 |
| **residual violations** | **62 provisions / 88 violations** |
| statements mechanically repaired | 34 |
| retries rejected for dropping statements | 3 |

The gate fired 100 conformance retries and the statement-loss guard rejected 3
regressive re-asks — both mechanisms working as designed on unseen text.

---

# Cross-cutting

### What holds everywhere

1. **Absence-aware scoring is required.** Union beats fixed-slot in clustering
   (0.812/0.332), across 8 keys, and in learned sparse codes (0.674/0.430).
2. **Presence/absence of functions is the signal.** FE 0.990 vs NF 0.562, and
   every aggregate-profile method lands near baseline.
3. **Aggregation destroys structure.** Token 0.9998 → pooled 0.900 → document
   profile 0.539. Each aggregation step loses more.

### Everything that failed

| Intervention | Result |
|---|---|
| clustering keys, linkage, thresholds | ≤ +0.04, ~0 held out |
| actor normalization | +0.003 |
| Cac in comparison | conformity only |
| extraction-quality filtering | negative |
| relevance weighting | ceiling 0.906 |
| structural readout downstream | **worse than baseline** |
| sparse dictionary | +0.03 NDRP, chance on DP |

### Corrections and retractions

| Claim | Status |
|---|---|
| "65 dims = more reusable vocabulary" | **retracted** — coherence fell, 97% clusters negatively separated |
| "Two-stage merge gives 0.853" | **in-sample only** — LODO 0.797 |
| "Contentless extractions dilute clusters" | **falsified** — filters hurt |
| "Actor normalization converts conformity→convergence gain" | **falsified** |
| "Relevance explains the MALDCA gap" | **falsified** — ≤38% |
| "SSR will be < 1" | **falsified** — 1.58 |
| "Same defect rates across corpora = reassuring" | **wrong** — consistent ≠ correct; 55% non-conformant |
| "One linear layer is the fix" | **not earned** — fails downstream |

Also: two false positives in my own tools (a corpus identity regex rejecting
Turkey's valid statute; a statute-marker check rejecting Saudi Arabia's PDPL),
one crash from an unguarded conformance gate, and one stat double-count.

### Never quote these

- Attribute recovery **93% / 66% / 36%** — swings on a 0.10 threshold change.
- **κ = 0.875** as expert validation — the coding is the project's own.
- In-sample convergence AUC without the held-out figure beside it.

---

# Status

| Item | State |
|---|---|
| 12-doc data-protection run (EU adequacy) | **complete — see Phase 4** |
| DP corpus | 12 usable of 14; 5 adequate / 6 not + GDPR |
| Test suite | **35/35**, deterministic |
| Human dual-coded annotation | **outstanding** — top priority |
| Human adjudication of cluster coherence | outstanding |
| ≥5 encoder replication of the probe | outstanding |

**The claim that survives everything — now narrowed by Phase 4:**

> Within a single legal domain, institutional-function dimensions induced with
> **no domain schema**, compared under absence-aware scoring, identify
> conformity to a reference instrument at **AUC 0.960 on jurisdictions never
> seen during induction** — against 0.850 for unmerged induction and 0.640 for
> pooled multilingual embeddings. Symmetric convergence remains ≈0.80 held out
> and resisted six interventions. **Transfer of the procedure to a second legal
> domain is not demonstrated** (Phase 4).

Related: [ICLR_SUBMISSION_PLAN.md](ICLR_SUBMISSION_PLAN.md) ·
[IMPROVEMENT_DIRECTIONS.md](IMPROVEMENT_DIRECTIONS.md) ·
[GROUND_TRUTH_AUDIT.md](GROUND_TRUTH_AUDIT.md)

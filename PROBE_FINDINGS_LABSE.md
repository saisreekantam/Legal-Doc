# Where deontic force lives in a frozen sentence encoder

Pooled cosine similarity fails at legal structural comparison. This measures
why. The answer is not that the information is absent: it is **essentially
perfectly present in the token representation and degraded at pooling**, and a
linear readout on the pooled vector recovers much of it via a direction that
generalises to lexical realisations it never saw in training.

Measured on 1,820 NDRP provisions and 2,829 data-protection items, frozen
`sentence-transformers/LaBSE`, no fine-tuning.

**A prediction was falsified along the way and is recorded as such** (§2). The
research path was: *predict the representation is blind → falsify that →
investigate recoverability → find a readout phenomenon.*

---

## 1. Design: a matched perturbation contrast

Comparing a one-token edit against a paraphrase is confounded — embedding
distance tracks how many tokens changed. Deontic operators give a matched
contrast:

```
shall → must     ONE token, force PRESERVED   (obligation stays obligation)
shall → may      ONE token, force INVERTED    (obligation becomes permission)
```

Identical surface perturbation, opposite legal effect. Edits are applied only
where legally sound; a pair that cannot be built correctly is not built.

---

## 2. Finding 1 — not blind, but swamped in cosine geometry

**SSR (controlled) = 1.58, 95% CI [1.41, 1.78].** LaBSE moves further for
`shall→may` than for `shall→must`. **A prior prediction that SSR would fall
below 1 was wrong.**

The problem is magnitude, not direction:

| Edit | Legal effect | Δcosine |
|---|---|---|
| insert *"For the avoidance of doubt,"* | **none whatsoever** | **0.0557** |
| front a trailing condition | none | 0.0377 |
| `shall` → `shall not` | polarity inverted | 0.0181 |
| `shall` → `may` | obligation → permission | 0.0091 |
| `shall` → `must` | none | 0.0057 |
| `and` → `or` in a conjunctive test | conjunctive → disjunctive | 0.0048 |
| complainant ↔ respondent | **duty reassigned to opposing party** | **0.0018** |

> A legally inert preamble moves the embedding **6× further** than turning an
> obligation into a permission, and **31× further** than swapping which party
> bears the duty.

### Why cosine fails — stated precisely

Not "cosine weights all 768 dimensions equally" — after normalisation each
dimension contributes through `xᵢyᵢ`. The accurate statement:

> **Raw cosine applies an isotropic similarity operator.** It has no learned,
> task-specific weighting that could amplify a low-variance structural subspace
> while suppressing the dominant surface-form variance. The deontic subspace is
> present but low-variance; surface form is high-variance; cosine cannot tell
> them apart.

---

## 3. Finding 2 — the lexical ceiling, and what pooling costs 🔑

The labels are defined by which modal appears, so a classifier reading the
modal token is not a competing hypothesis — **it is the ceiling**. Reporting a
probe AUC without it would badly overstate the result.

Balanced dataset, 1,646 items (823 obligation / 823 permission), grouped splits
so variants of one provision never straddle the boundary:

| Representation | AUC | |
|---|---|---|
| modal token only (one-hot) | **0.980** | the lexical ceiling |
| TF-IDF over the provision | 0.965 | |
| **modal token's contextual hidden state** | **0.9998 ± 0.0004** | **the information is fully present pre-pooling** |
| **LaBSE pooled sentence vector** | **0.900 ± 0.006** | **what survives pooling** |

Two things follow.

**The information is not destroyed by pooling — it is degraded.** The token
state carries deontic force at 0.9998; the pooled vector at 0.900. Pooling
costs roughly 8–10 AUC points against the lexical ceiling.

**The token-state figure is partly tautological and must be read carefully.**
The hidden state at the `shall` position obviously encodes that the token is
`shall`, so 0.9998 is close to the ceiling by construction. Its value is as a
*localiser*: it establishes that the loss happens at the pooling step, not
before it.

So the defensible version of "readout, not encoding":

> The failure of cosine similarity is **not** explained by absence of the
> relevant information from the pooled representation — much of it remains
> linearly accessible (AUC 0.900 against a 0.980 ceiling). The observed failure
> is therefore **partly a readout problem rather than solely an encoding
> problem**.

---

## 4. Finding 3 — a linear readout reverses the dominance ~50×

Fit a logistic regression on frozen embeddings, take its weight vector as a
single direction, re-measure distances projected onto it. **Held-out provisions
only.**

| Edit type | raw cosine | projected |
|---|---|---|
| `shall → may` (inverting) | 0.0091 | **0.0788** |
| `filler_insert` (inert) | 0.0557 | **0.0091** |
| `condition_reorder` (inert) | 0.0401 | 0.0130 |
| `shall → must` (preserving) | 0.0055 | 0.0300 |
| `negation` | 0.0182 | 0.0108 |
| `actor_swap` | 0.0015 | 0.0015 |

**SSR 0.58 → 2.31.** Stated precisely — and *not* as "the signal increased 50×",
which is not what happened:

> A one-dimensional linear readout **reverses the relative dominance of inert
> surface variation over deontic variation by approximately 50×**
> (filler/deontic goes from 6.12 to 0.115).

### The `shall → must` result is the key control, not a footnote

The preserving substitution was *also* amplified, 0.0055 → 0.0300. So the
direction is not purely a force detector. But the ratio is informative:

```
0.0788 / 0.0300 ≈ 2.63
```

The direction gives 2.6× more distance to the meaning-changing substitution than
to the meaning-preserving one. It is not merely firing on "a modal token
changed". The honest conclusion:

> The probe recovers a direction that is **sensitive to deontic contrast,
> although not selective for deontic force.**

---

## 5. Finding 4 — the direction is not merely lexical 🔑

The strongest objection: a probe trained on `shall→may` could learn
`emb("shall") − emb("may")` rather than anything abstract. Test by training on
one operator family and evaluating on families whose surface forms never appear
in training.

| Operator family | Status | AUC |
|---|---|---|
| `shall` / `may` | in-train | 0.912 |
| `must` / `may` | **held out** | **0.918** |
| `is required to` / `is permitted to` | **held out** | **0.891** |
| `is obliged to` / `is entitled to` | **held out** | **0.820** |

A purely lexical direction could not score 0.820 on `is obliged to` vs
`is entitled to` — multi-word periphrastic forms sharing no tokens with the
training pair. The graceful decay (0.918 → 0.891 → 0.820) as operators become
lexically more distant is exactly the signature of a direction that is
**substantially abstract with a residual lexical component**.

---

## 6. Finding 5 — transfer across legal domains

Fit on one corpus, evaluate on the other. Domain-name dispute policies and
data-protection statutes differ in vocabulary, drafting register and subject.

| Evaluated on | Raw cosine | Direction from NDRP | Direction from DP |
|---|---|---|---|
| **NDRP** | SSR 0.315 | **2.574** _(in-domain)_ | **2.459** _(transferred)_ |
| **DP** | SSR 0.303 | **2.224** _(transferred)_ | **2.061** _(in-domain)_ |

The transferred direction matches the in-domain one — on data protection it is
better. **Cosine between the two independently fitted directions: 0.9347.**

**What this does and does not show.** It establishes *cross-corpus,
cross-legal-domain* transfer. It does **not** establish a domain-general deontic
representation: both corpora are English-centric normative legal text sharing
the same modal vocabulary. Contracts, safety specifications and non-legal
normative text are untested.

---

## 7. The claim, at the strength the evidence supports

> Pooled cosine similarity obscures structurally relevant information that
> remains linearly accessible in frozen sentence embeddings. The problem is not
> necessarily absence of the representation; it is a mismatch between the
> isotropic geometry used for comparison and the low-variance,
> property-specific subspaces in which the structure is encoded.

Legal text is the controlled testbed, not the subject.

### The property-specific limitation is a result, not a caveat

The deontic direction does nothing for actor swaps (0.0015 → 0.0015) and
suppresses negation. That is scientifically clean: it shows the readout is not
a generic "legal structure" metric but recovers **only the property it was
trained for**. Which motivates:

> A **property-specific linear structural readout** `W = [w₁, …, w_k]` — one
> direction per institutional property (deontic force, polarity, actor role,
> connective type) — replacing a single pooled cosine. Compare documents as
> `S(Wh_A, Wh_B)`. The whole readout is smaller than one transformer layer.

*(Deliberately not called "multi-head" — reviewers would read that as attention
heads.)*

---

## 8. The downstream test — RUN, and the readout FAILS

The decisive experiment was run against real ground truth. Property directions
(deontic + polarity) were fitted on NDRP and used to build a document-level
structural profile — the distribution of each property across a document's
provisions — then compared against raw pooled cosine.

| Corpus / ground truth | baseline `cos(h_A,h_B)` | structural readout `S(Wh_A,Wh_B)` |
|---|---|---|
| NDRP — dispute mechanism (27 docs) | **0.647** | **0.539** |
| DP — EU adequacy (12 docs) *[transfer]* | **0.500** | **0.459** |

**The readout is worse than raw cosine on both.** The probe finding does not
become a method.

Two sanity checks pass: the NDRP baseline (0.647) closely reproduces paper 2's
published LaBSE figure (0.640), so the harness measures the right quantity; and
`cos(w_deontic, w_polarity) = 0.022` — the two property directions are very
nearly orthogonal, which supports the *structural* premise that different
institutional properties occupy different subspaces even though exploiting that
did not help here.

### Why it fails, and why the failure is coherent

A document's **aggregate** deontic and polarity profile is not what
distinguishes an administrative-panel policy from a judicial one. Both contain
obligations and permissions in broadly similar proportions. Institutional
identity is determined by **which functions exist** — is there a panel, a
three-element test, a binding-on-registrar clause — not by the distribution of
modal force across the document.

This is exactly what the rest of the project already measured. In MALDCA's
per-dimension ablation, FE (presence/absence of formal elements) reaches
AUC 0.990 while NF (modal-verb counting) reaches 0.562, its weakest dimension.
**The structural readout is a sophisticated NF**, and NF was always the
dimension that did not work.

> The probe result is real: deontic force is recoverable from a frozen encoder
> by a direction that generalises across lexical realisations and legal
> domains. It simply is not the property that document-level institutional
> comparison depends on. Fixing the readout for a property you can decode does
> not help when the task turns on presence and absence of specific functions.

That connects the two halves of the project: pooled cosine hides deontic force
(readout problem, fixable), **and** institutional comparison is dominated by
absence (representation-and-metric problem, requiring the absence-aware
scoring in `DIAGNOSIS.md` §2.2). The second is the binding constraint.

### What would still be worth trying

Not aggregate profiles. A per-*function* readout — project each provision, then
match provisions across documents in the projected space and score
presence/absence absence-aware — keeps the structural direction but restores
the presence/absence semantics. That is untested and is the only version of
this idea the evidence still supports.

Other open limits: **one encoder** (all LaBSE); the direction is sensitive but
not selective (§4); edits are rule-generated and not linguist-audited; the
token-state result is partly tautological (§3).

---

## 9. Experiment priority

**P0 — before believing the main claim** ✅ *all three now done*
1. ~~Lexical baseline~~ — ceiling is 0.980; pooled 0.900 sits below it
2. ~~Held-out lexical operators~~ — 0.820–0.918 on unseen realisations
3. ~~Grouped splits~~ — variants never straddle the split

**P1 — establish the mechanism**
4. Layer-wise and pooling comparison: token vs CLS vs mean-pooled vs layer *k*.
   Partly done (token 0.9998 vs pooled 0.900); needs the full layer sweep.
5. **≥5 encoders** (E5, GTE, jina-v3, Legal-BERT, an LLM embedder). Is this
   LaBSE, multilingual training, or transformers generally?

**P2 — turn it into a method** ❌ *attempted; the readout lost to baseline*
6. ~~Property-specific readout `W`~~ — built (deontic + polarity, near-orthogonal
   at cos 0.022), but see §8.
7. ~~Downstream document comparison~~ — **run. The readout scores 0.539 vs a
   0.647 baseline on NDRP and 0.459 vs 0.500 on DP.** Aggregate property
   profiles are not what the task depends on. The only surviving variant is a
   per-function readout with absence-aware matching (§8).

**P3 — generalisation**
8. Cross-lingual: does the English-fitted direction transfer to the German,
   Serbian and Turkish provisions already in the corpus?
9. Non-legal normative text: contracts, policies, safety specifications.
10. Context dilution: does the readout also fix decay with context length?

---

## 10. Reproducing

```bash
source /var/tmp/maldca/env.sh && export CUDA_VISIBLE_DEVICES=1
cd $MALDCA_ROOT/code
$PY -m iggen.probe.ssr         --corpus $MALDCA_ROOT/corpus
$PY -m iggen.probe.recoverable --corpus $MALDCA_ROOT/corpus
$PY -m iggen.probe.controls    --corpus $MALDCA_ROOT/corpus
```

[`minimal_pairs.py`](iggen/probe/minimal_pairs.py) ·
[`ssr.py`](iggen/probe/ssr.py) ·
[`recoverable.py`](iggen/probe/recoverable.py) ·
[`controls.py`](iggen/probe/controls.py)

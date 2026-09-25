# Where to go next: training, latent structure, and what the evidence already rules out

A brainstorm constrained by our own measurements. Several attractive ideas are
already falsified by experiments in this project, and listing them first saves
repeating them.

---

## 0. What is already ruled out

| Idea | Measured outcome | Don't repeat |
|---|---|---|
| Aggregate property profiles as a document representation | **0.539 vs 0.647 baseline** | mean/quantile pooling of a property score |
| Relevance weighting as the missing ingredient | oracle **ceiling 0.906** vs MALDCA 0.994 | learned reweighting alone |
| Better extraction *completeness* | every quality filter **hurt** (−0.02 to −0.18) | filtering on missing components |
| Actor surface normalization | **+0.003** | synonym/lexical actor mapping |
| Clustering threshold / linkage / key tuning | six interventions, all **≤ +0.04** | more clustering hyperparameters |
| Crediting shared absence | **AUC 0.332, below chance** | Hamming-style denominators |

**One thing is measured to work and must be kept:** absence-aware comparison
(union denominator), which is the difference between 0.812 and 0.332.

---

## 1. The diagnosis, restated precisely

Three measurements together locate the gap:

```
token level        deontic force present at AUC 0.9998
pooled level       degraded to 0.900 (lexical ceiling 0.980)
document level     what matters is WHICH functions exist  (FE 0.990 vs NF 0.562)
```

So the missing object is neither the token nor the document. It is the
**institutional function** — the intermediate unit. The current pipeline
reaches it through a lossy detour:

```
provision text → LLM generates IG slots → slots concatenated → re-embedded → clustered
                 ↑ 33% non-conformant        ↑ discretisation loses everything
                   I at F1 0.32                the encoder knew
```

We take a continuous representation, force it through free-text generation,
and embed the result. **Every proposal below is a way of getting a
function-level representation without that detour, or of repairing it.**

---

## 2. The untapped asset: legal transplantation is free supervision 🔑

The NDRP corpus is not 27 independent documents. It is 27 **legal transplants**
of one template. Exact-string evidence in our own codings:

```
5×  "transfer your domain name registration to another holder"
5×  "be evidence of the registration and use of a domain name in bad faith"
5×  "may be proven, among other things, but not only, by the following circumstances"
```

Near-duplicates will be far more numerous than exact matches. This means
**aligned provisions across jurisdictions exist and can be mined without any
annotation**:

- **Positive pairs**: provisions occupying the same slot in different national
  transplants of the same template.
- **Hard negatives**: different provisions *within* the same document — same
  register, same vocabulary, different function. Exactly the negatives that
  force a model to learn function rather than topic.
- **Cross-lingual positives for free**: the same function appears in English,
  German, Serbian and Turkish across the corpus. The actor-normalization
  experiment already showed LaBSE merges `complainant` / `der Gesuchsteller` /
  `şikâyetçi` once a cannot-link constraint is applied.

No existing work on legal transplants exploits them as a contrastive signal.
This is the single most distinctive resource the project has.

---

## 3. Proposals, ranked

### A. Sparse dictionary / autoencoder over provision embeddings ⭐ strongest fit

**Idea.** Train a sparse autoencoder on provision embeddings from the corpus.
Learned features become the induced dimensions; a document is the **set of
features that fire** in it.

**Why it addresses the measured failure.** Sparse codes are natively
presence/absence — exactly the semantics the task needs (FE 0.990) and exactly
what aggregate profiles lack (0.539). It replaces agglomerative clustering,
whose clusters we measured as only 0.71 coherent and geometrically weak
(separation −0.011 at the default). And it is unsupervised, so the
no-domain-schema claim survives intact.

**Training.** Small: a single-hidden-layer SAE over 768-d vectors, a few
thousand provisions, minutes on one GPU. L1 or top-k sparsity.

**Risk.** SAE features may fragment into surface regularities rather than
institutional functions — the same failure mode clustering had. **Mitigate by
evaluating features with the machinery already built**: the blind coherence
sheet and the conformance auditor.

**Why it is ICLR-shaped.** Sparse dictionary learning for interpretability is
an active area; applying it to normative structure with an external
ground-truth task is novel.

---

### B. Transplant-supervised contrastive projection ⭐ best supervision-per-effort

**Idea.** Learn a projection `f: h → z` on frozen embeddings so that aligned
provisions across jurisdictions are close and non-aligned provisions within a
document are far. InfoNCE, positives from transplant alignment, hard negatives
from the same document.

**Why.** Directly optimises the property the pipeline needs — *do these two
provisions perform the same institutional function?* — instead of hoping cosine
already encodes it. Our clustering step is currently an unsupervised proxy for
exactly this.

**Getting the pairs without labels.** Bootstrap: high-similarity cross-document
provision pairs that are *mutual* nearest neighbours and sit in different
documents are probable transplants; iterate. Or seed from the UDRP itself,
aligning each national policy to the template.

**Training.** Linear or 2-layer MLP head on frozen embeddings. Small.

**Risk.** Bootstrapped positives inherit LaBSE's biases — a circularity worth
stating. Cross-lingual pairs partly break it, since surface similarity cannot
explain an English–Turkish match.

---

### C. IG coding as span tagging, not generation ⭐ biggest single quality win

**Idea.** Replace free-text IG generation with **token classification** — tag
A/D/I/Bdir/Cac spans directly in the provision with a small tagger.

**Why.** It eliminates the largest violation class *by construction*. Our audit
found **22% non-verbatim spans** — the model inventing phrases like
`"are not obliged"` for text reading *"There are no fees payable"*. A tagger
cannot paraphrase: it can only select spans that exist. It would also fix the
malformed-deontic class (35%) since D becomes a tagged token, not a generated
clause.

**Training.** Needs annotation — but far less than expected, because the
conformance gate already produces *verified* codings. Every provision the gate
passed clean is silver-standard training data (~60% of provisions after
gating). Bootstrap the tagger from those, then have humans correct the residual.

**Risk.** Span tagging cannot express horizontal nesting or implicit
components, which generation can. Likely a hybrid: tag what is present,
generate only the relations.

---

### D. Set matching with absence-aware cost in a learned space

**Idea.** Combine the two things measured to work. Represent a document as a
*set* of projected provision vectors; compare documents by optimal transport
or Hungarian matching, with **unmatched mass charged** rather than ignored.

**Why.** The absence-aware denominator is our most robust finding (0.812 vs
0.332, invariant across 8 representations). Aggregate pooling destroyed it
(0.539). Matching preserves per-function presence/absence while operating in a
continuous space, so it does not depend on discretising through the LLM.

**Training.** None required — it is a metric over frozen or projected vectors.
Composes with A or B.

**Risk.** O(n²) matching per pair; 351 pairs × ~150 provisions is fine, larger
corpora need Sinkhorn.

---

### E. Nuisance-direction removal (INLP / all-but-the-top)

**Idea.** Identify directions predictive of legally irrelevant surface
properties — length, filler presence, document identity — and project them out
iteratively, keeping what remains.

**Why.** Our measurement is that inert surface variation dominates: a filler
phrase moves the embedding 6× further than inverting an obligation. This
attacks that directly, from the *suppression* side rather than the
amplification side.

**Training.** Fitting, not training. Minutes.

**Risk.** Blunt; may remove structural signal correlated with surface form.
Cheap enough to try immediately, and it is a natural ablation against A and B.

---

### F. End-to-end fine-tuning of the encoder

**Idea.** Fine-tune LaBSE on the structural comparison objective.

**Why it is ranked last.** It would probably work, and it would cost the two
properties that make the current story interesting: *frozen* and *no training
data*. It also cannot be evaluated honestly at n=27 documents without severe
overfitting. Worth doing only after A–D, as an upper bound.

---

## 4. What "latent representation" should mean here

The instinct is right but the level matters. Three candidate latent spaces:

| Level | What it would encode | Verdict |
|---|---|---|
| Token | already near-perfect (0.9998) | nothing to learn |
| **Provision / function** | which institutional function this clause performs | **the right level — A, B, C, D all live here** |
| Document | aggregate profile | **measured to fail** (0.539) |

The project's error was jumping from token-level evidence straight to a
document-level readout. **The function level is where the missing
representation belongs**, and it is also exactly the level IG 2.0 describes —
which is why the IG framing was right even though its LLM implementation is
lossy.

---

## 5. Suggested sequence

1. **E (nuisance removal)** — hours, no training, immediate ablation baseline.
2. **A (sparse dictionary)** — days. Replaces clustering with learned sparse
   features; evaluate with the existing coherence sheet and conformance
   auditor.
3. **D (absence-aware matching)** — days. Composes with A; restores the one
   metric property we know is essential.
4. **B (transplant-contrastive)** — 1–2 weeks including pair mining. The most
   distinctive contribution if it works.
5. **C (span tagging)** — 2–3 weeks with annotation, but the largest
   extraction-quality win and it makes every downstream number more credible.

**Evaluate all of them the same way**: held-out by document (LODO), against the
two external labels (mechanism, EU adequacy), with the absence-aware
denominator, and reported against the same baselines — pooled cosine 0.647,
iggen 0.812/0.960, MALDCA 0.994.

---

## 6. The honest bar

None of this is guaranteed to beat 0.647 on convergence — six interventions
already failed to. But A + D together attack the *specific* failure the
measurements identify (presence/absence of functions, in a continuous space,
compared absence-aware) rather than the failures we already excluded. That is a
better-posed bet than anything tried so far.

And if A + D still fail, that is itself the finding: **document-level
institutional comparison may require discrete symbolic structure that no
continuous representation recovers** — which would make the multi-agent
pipeline a necessity rather than a workaround, and is a defensible paper in its
own right.

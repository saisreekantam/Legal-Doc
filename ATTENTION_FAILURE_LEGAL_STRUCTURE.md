# Where Attention Fails on Legal Structure

**Working note — diagnosis, evidence, and a research program**
*Companion to `paper1_findings.md` (empirical) and `paper2_findings.md` (system).*

---

## 0. The thesis in one paragraph

The usual story — "embeddings capture semantics, legal structure is not semantics" — is true
but useless, because it does not say *where* the machinery breaks or *what to build instead*.
This note argues something sharper and falsifiable:

> **Legal structural convergence is an absence-dominated, role-bound, connective-sensitive
> relational property. Self-attention is a presence-weighted, permutation-symmetric,
> content-dominated retrieval operator. Pooled dual-encoder similarity therefore measures
> almost exactly the wrong thing — and legal-domain pretraining makes it worse, not better.**

And the corollary that saves the whole project from being "just automation":

> **Attention does not fail. *Unconditional pooling* fails. Attention conditioned on a query
> succeeds.** MALDCA's 44 attributes are not a model contribution — they are 44 *queries*.
> The agentic system works because it supplies the queries that pooling cannot. Which is
> exactly why it does not generalize: the query list *is* the domain knowledge.
> The research problem is therefore **not** "beat LaBSE" — it is **"where does a
> domain-general query list come from?"** Institutional Grammar 2.0 is the candidate answer
> (§6), and you have already built the first half of it (`maldca/agents/ig_agent.py`).

---

## 1. What LaBSE actually is (and what it was optimized to do)

Verified against the model cached on this machine
(`~/.cache/huggingface/hub/models--sentence-transformers--LaBSE`):

| Property | Value | Consequence for legal structure |
|---|---|---|
| Architecture | 12-layer BERT dual encoder | Two documents are encoded **independently**; there is *no cross-document attention* |
| Pooling | **CLS token** (`pooling_mode_cls_token: true`) → Dense → L2-Normalize | One 768-d vector must stand in for an entire document |
| `max_seq_length` | **256 tokens** | A ~12,000-token policy is seen at ~2% of its length |
| Training objective | Translation ranking w/ additive-margin softmax over bitext, 109 languages | Trained to be **invariant to surface form**, sensitive to **propositional topic** |
| Output dim | 768 | Fixed budget, query-independent |

The training objective is the root cause, not an implementation detail. LaBSE's loss says:
*"the English sentence and its Hindi translation must land at the same point."* That is a
demand for **invariance to how something is said**, preserving **what it is about**.

Legal structural comparison demands the precise inverse: **invariance to what the document is
about** (every NDRP is about domain names, trademarks, registrars, bad faith) and **extreme
sensitivity to how it is said** (`shall` vs `may`, `panel` vs `court`, `and` vs `or`,
complainant vs respondent). LaBSE's invariance axis is not merely unhelpful — it is
*anti-aligned* with the target axis.

This is why the result is not a tuning problem. There is no threshold, no fine-tune, no
better multilingual checkpoint that fixes an objective pointed the wrong way.

### 1.1 A concrete bug this analysis surfaced

[`section_mapper.py:53`](maldca/agents/section_mapper.py#L53) states:

```python
# LaBSE tokenises to 512 tokens (~350–400 words). 1500 chars ≈ 250 words —
# enough to cover the semantic content of any single policy section.
LABSE_TEXT_CHARS = 1500
```

The installed `sentence_bert_config.json` sets `max_seq_length: 256`, not 512. 1,500
characters of legal English is roughly 350–450 WordPiece tokens (legal vocabulary
over-fragments: "notwithstanding", "adjudication", non-Latin scripts far worse). **Roughly
30–45% of every section you feed the section mapper is being silently truncated**, and the
discarded tail is disproportionately the operative/remedial language that appears at the end
of a clause. Worth fixing before you cite section-alignment numbers — and worth reporting,
since it makes your already-weak LaBSE baseline *weaker than it needed to be* (an honest
paper must not win by crippling the baseline).

**Action:** set `LABSE_TEXT_CHARS ≈ 900`, or better, chunk each section into ≤256-token
windows and max-pool the pairwise similarity. Re-run the baseline. Expect LaBSE AUC to move
from 0.640 to somewhere in 0.65–0.70 — still far below MDCS, and now defensible.

---

## 2. Six mechanisms of failure, each with evidence from your own corpus

### F1. Attention cannot represent absence — and absence is the whole signal

Softmax over attention logits **always sums to one**. Attention is a retrieval operator: it
redistributes weight across tokens *that exist*. There is no attention pattern that means
*"the panel clause is not in this document."* No token for a missing clause exists to attend
to, so nothing carries the signal.

Now look at what actually drives your task:

| Expert feature (paper2 §7) | What it measures |
|---|---|
| F1 Admin panel | **presence/absence** of a panel mechanism |
| F2 Three-element test | **presence/absence** of a conjunctive test |
| F3 Binding on registrar | **presence/absence** of a binding clause |
| F4 Mandatory submission | **presence/absence** |
| F5 Trademark requirement | **presence/absence** |

Every gold feature is a presence bit, and the discriminative cases are the *zeros*: Dominica,
Kazakhstan, Kuwait, Vietnam code `[0,0,0,0,0]`. Your structural convergence formula
`SC = Σ wᵢ · min(Fᵢ_A, Fᵢ_B)` is a **conjunction over absences** — it deliberately gives no
credit for shared absence.

FE alone reaches **AUC = 0.990** (`analysis/paper2_dimension_ablation.json`). The task is
essentially "which formal elements are missing." A pooled encoder is structurally incapable
of encoding that. This is the deepest of the six failures and the one I would build a paper
around.

> **Presence-weighted operator, absence-dominated task.** That sentence is the paper title.

### F2. Pooling dilutes the operative clause into noise

A 27-country NDRP averages ~8,000–20,000 tokens. The clause that decides mechanism type —
*"disputes shall be referred to an administrative panel"* vs *"disputes shall be referred to
the competent court"* — is 20–50 tokens. Even with no truncation, that clause is **0.2–0.5%
of the sequence**. CLS pooling compresses everything into 768 dimensions with a
query-independent budget. The 99.5% of the document that is registration boilerplate
(first-come-first-served, WHOIS accuracy, contact details, fees, transfer procedures) sets
the vector's direction; the 0.5% that carries all the institutional signal perturbs it by
approximately nothing.

**Your data shows exactly this fingerprint:**

| Group (paper2 §8) | LaBSE mean cosine |
|---|---|
| Admin–Admin (n=231) | 0.589 |
| Cross-mechanism (n=110) | 0.541 |
| Judicial–Judicial (n=10) | 0.514 |

Total dynamic range across the *entire* structural spectrum — from "institutionally identical"
to "no shared mechanism whatsoever" — is **0.075 cosine**. Δsep = **+0.045**. That is not a
weak signal; it is a signal smaller than the noise induced by document length, script, and
translation. Compare MALDCA's Δsep = **+0.403**, nearly 9× wider.

Note also the diagnostic pattern **high F1 (0.779) with near-chance AUC (0.640)**: LaBSE is
not ranking, it is riding the class prior (241/351 = 69% positive). An F1 near 0.78 on a
69%-positive task is what a constant "yes" predictor gets. Report this explicitly — it is a
much stronger indictment than the AUC alone.

### F3. Anisotropy: the cone leaves no room to discriminate

Contrastively trained sentence encoders are well documented to occupy a narrow cone of the
hypersphere; cosine between arbitrary same-genre documents is compressed into a tight band.
Your 0.514–0.589 range is that cone. Within-genre discrimination is asking the model to
resolve differences an order of magnitude smaller than the between-genre distances it was
trained to produce. The representation has the resolution to separate "domain name policy"
from "recipe blog", not "administrative panel" from "civil court."

### F4. Domain pretraining sharpens the wrong manifold

This is your most counter-intuitive and most publishable single number:

```
Legal-BERT  AUC = 0.433   ← worse than general multilingual
LaBSE       AUC = 0.640
BM25        AUC = 0.404   ← below chance
BERTScore   AUC = 0.382   ← well below chance
```

Legal-BERT was pretrained on EU/US legal corpora. It learned to represent **legal topic**
(trademark, arbitration, registration, jurisdiction) with high fidelity. Two documents that
discuss identical legal topics through opposite institutional mechanisms therefore receive
*higher* similarity from Legal-BERT than from a general model. Domain pretraining
**amplifies the exact confound the task requires you to suppress.**

BM25 and BERTScore falling *below chance* is the same phenomenon in its purest form: your
paper1 observation that cross-mechanism pairs share *more* vocabulary than same-mechanism
pairs. Judicial-mechanism policies use near-identical language for registrant obligations,
WHOIS, and first-come-first-served — and differ only in the dispute-resolution section. On a
token-overlap metric, **structural divergence is positively correlated with lexical
similarity.** Any pooled or lexical method is thus not merely uninformative but actively
inverted.

> **State this as a general claim, because it is one:** in institutional comparison, surface
> similarity and structural similarity are *negatively* correlated within a policy family.
> This should generalize well beyond domain names — it is the reason legal transplant
> scholarship distinguishes "text borrowing" from "institutional adoption."

### F5. Connectives, negation, and deontic scope carry the meaning; pooling carries the content

Four minimal edits that invert institutional design while moving a pooled embedding by ε:

| Edit | Legal effect | Token delta |
|---|---|---|
| `shall` → `may` | obligation → discretion | 1 token |
| `and` → `or` in the three-element test | conjunctive → disjunctive test (a *completely* different institution) | 1 token |
| `complainant` ↔ `respondent` in a fee/burden clause | reverses who bears cost and burden of proof | 1 token |
| insert `not` | permission → prohibition | 1 token |

Transformers' weakness on negation is well established in the probing literature (Ettinger,
*What BERT is not*, TACL 2020; Kassner & Schütze, *Negated and Misprimed Probes*, ACL 2020).
Legal text is the densest natural corpus for negation, modality, exception (`unless`,
`provided that`, `notwithstanding`), and scope. This is where the mismatch is worst.

**Your NF dimension is the proof that the naive fix does not work.** NF counts modal verbs
(SHALL / MAY / MUST NOT ratios) and scores **AUC = 0.562** — near chance, the weakest of your
five dimensions. Counting deontics fails because **deontic frequency is not deontic
structure**. What matters is not *how many* `shall`s a document has, but *which actor* (A) is
bound to *which action* (I) toward *which object* (Bdir) under *which condition* (Cac). That
is a typed relation, not a count. This is the single clearest empirical argument in your whole
corpus for moving to Institutional Grammar — you have already demonstrated that the
lexical-proxy version of the normative dimension does not work.

### F6. No cross-document attention, and no comparison operator

Convergence is *relational*. A dual encoder computes `cos(f(A), f(B))` where `f` never sees
the other document. Every decision about what to keep in the 768-d budget is made without
knowing what it will be compared against.

A cross-encoder would let attention run over both documents jointly — but (a) it is
O(n²) over 20k+ tokens per document, and (b) it needs supervised structural-convergence
labels, which do not exist at scale. That absence of training data is not incidental: it is
*why* the field has settled on pooled cosine, and *why* an agentic decomposition is currently
the only tractable route.

---

## 3. So what is the agentic system actually doing? (the honest account)

You wrote: *"our agent is just automation to find 44 attributes."* Half right — and the
precise sense in which it is right is the most interesting thing in the project.

**What MALDCA genuinely fixes, mechanism by mechanism:**

| Failure | How the agent evades it |
|---|---|
| F1 Absence | The output is a **typed slot vector**, and `false` / `null` is a first-class value. `binding_on_registrar: false` is representable; "no panel clause" is *literally a number in the vector*. Cosine has no `false`. |
| F2 Dilution | Each of the 44 attributes is a **query**. Query-conditioned attention over a 12k-token document with the question *"is there an administrative panel?"* puts attention mass where it belongs. The signal-to-noise ratio is restored by conditioning, not by better representation. |
| F5 Connectives | `three_element_conjunctive_test` is a dedicated boolean. The AND/OR distinction — one token, invisible to pooling — becomes a full dimension. |
| F6 Relational | Comparison happens **outside** the network, over discrete vectors, with symbolic operators (`min`, per-dimension weights, the ×0.85 mechanism guard) that no attention layer can express. |
| Auditability | Every score decomposes to named attributes with source spans. A cosine of 0.541 explains nothing. |

**The unifying claim — and this is the sentence to build the paper around:**

> Attention is excellent at *conditional extraction* and hopeless at *unconditional
> compression*. A fixed-size pooled vector must serve all possible queries simultaneously and
> therefore serves none at full resolution. An agent spends the model's full capacity on one
> query at a time. **MALDCA's contribution is not a better representation — it is the
> replacement of pooling with querying.**

**Which is also exactly why it does not generalize.** The 44 attributes are a hand-built
codebook for one policy family. Two of your own honest limitations are direct proof that the
*schema*, not the *system*, is doing the work:

1. **Judicial×Judicial over-estimation (+0.521 vs expert).** Two non-UDRP policies score 0.521
   because 44 UDRP-shaped questions have almost nothing to ask about them — all the
   discriminative slots go `false` on both sides, and the residual boilerplate dimensions
   (OS/CC/NF) float the score. **The schema has no vocabulary for institutions it was not
   built from.** That is the generalization ceiling, stated numerically.
2. **Cross-script under-estimation (−0.206, Estonia×Serbia, Estonia×Turkey).** These are the
   pairs where the text-similarity dimensions leak back in — i.e., where the embedding
   failure re-enters through the parts of MDCS that are still cosine-shaped. Combined with the
   256-token truncation bug (§1.1), some of this gap is probably instrumentation, not method.
   Worth re-running.

So the accurate framing of the current system: **a validated demonstration that
query-conditioned decomposition beats pooled similarity by 35 AUC points, using a
hand-specified query set.** That is publishable as-is (paper 2). It is not a general method.
The general method is §6.

---

## 4. Research program A — *Localizing* the failure (the diagnostic paper)

This is the "I want to find where attention fails" paper. It is the highest-value next step
because it is **cheap** (you have the corpus, the expert coding, and the baselines already),
**falsifiable**, and it produces figures nobody in legal NLP has published.

The critical design principle: **do not just show LaBSE scores badly.** You already did that.
Show *which computational step destroys the information* — and, crucially, test whether the
information was ever there.

### Probe 1 — Minimal-pair sensitivity battery (**the headline figure**)

Take *N* ≈ 200 real operative clauses from the corpus. Apply two edit families:

- **Meaning-inverting edits** (institution changes; expert label flips):
  deontic flip (`shall`→`may`), negation insertion, actor swap (complainant↔respondent),
  connective flip (`and`→`or`), mechanism swap (`panel`→`court`), remedy deletion,
  scope flip (activation condition → execution constraint).
- **Meaning-preserving edits** (institution identical; expert label unchanged):
  synonym substitution, clause reordering, active↔passive, verbose↔terse paraphrase,
  translate-and-back.

Define the **Structural Sensitivity Ratio**:

```
SSR = mean Δcos(meaning-inverting edits) / mean Δcos(meaning-preserving edits)
```

A representation fit for legal structure needs SSR ≫ 1. **Predicted result: SSR < 1 for
LaBSE, Legal-BERT, mBERT, and MPNet** — a paraphrase that changes nothing legally moves the
embedding *more* than a one-token edit that inverts the institution. Report SSR per edit type;
predict the worst cells are connective flip and actor swap (each ~1 token in ~400).

If SSR < 1 holds, you have a single-number, single-figure, model-agnostic proof that pooled
embeddings are unusable for legal structure. That result is worth more than the entire
baselines table, and it transfers to every legal-NLP task, not just yours.

### Probe 2 — Absence probe

For each admin-mechanism policy, produce an ablated copy with the panel/three-element clause
excised. Measure `cos(original, ablated)` under each embedding model, and `MDCS(original,
ablated)` under MALDCA. Prediction: cosine ≈ 0.97+ (the model barely notices an institution
was deleted); MDCS drops by 0.3–0.5. This *is* F1, made into a number. It also gives you a
clean answer to a reviewer asking "is MALDCA just picking up length/topic?"

### Probe 3 — Dilution curve (**the mechanistic result**)

Embed the mechanism clause **alone** (~40 tokens) and compute AUC on your same/cross-mechanism
task. Then pad with progressively more same-corpus boilerplate: 100, 250, 500, 1k, 2k, 4k, 8k
tokens (use a long-context encoder, e.g. `jina-embeddings-v3` or a Qwen embedding model, so
truncation is not the confound). Plot AUC vs. context length.

**Predicted: AUC starts high (0.85–0.95) at 40 tokens and decays monotonically to chance by
~1–2k tokens.** This is the single most important experiment in the program, because it
separates two hypotheses that the field routinely conflates:

- *H_knowledge*: the model does not know what an administrative panel is → hopeless.
- *H_interface*: the model knows perfectly well, and **pooling destroys it** → fixable.

If the curve starts high, **H_interface wins**, and the whole framing upgrades from
"transformers can't do law" (weak, contestable, slightly false) to **"the information is
present in the representation and is destroyed at the pooling step"** (strong, mechanistic,
and it *implies an architecture*, §7). I would bet on H_interface.

### Probe 4 — Layer-wise linear probing

Train a logistic probe on each layer's token/CLS representations to predict the five expert
features F1–F5. If mid-layer probes hit 0.85+ while final pooled cosine sits at 0.64,
you have direct evidence that the information survives the encoder and dies at the interface.
Report probe accuracy per layer per feature. Expect F1 (admin panel) to be highly probeable
and F2 (conjunctive test) to be the hardest — because conjunctivity is a connective, and
connectives are exactly what pooling drops.

### Probe 5 — Attention-mass attribution

On a decoder LLM (Qwen3-14B, which you already run), measure the fraction of attention mass at
the final layers that lands on operative tokens (deontics, mechanism nouns, connectives) vs.
boilerplate, under two conditions: **(a) no query** (plain forward pass) and **(b) query
present** ("Does this policy use an administrative panel?"). Prediction: under (a) attention
mass ≈ proportional to token frequency; under (b) it concentrates sharply on the operative
span.

This is the empirical validation of §3's central claim — *attention succeeds under a query and
fails under pooling* — measured inside the model rather than inferred from scores. It ties the
diagnostic paper directly to the justification for the agentic architecture, which is what
makes it one coherent paper instead of two disconnected halves.

---

## 5. What would be unfair to claim (read before drafting)

Intellectual honesty here will strengthen the paper, and reviewers at NLLP will catch all
three:

1. **"Transformers fail at legal text" is false, and your own system disproves it.** MALDCA
   runs on Qwen3-14B — a transformer, using attention, achieving AUC 0.994. You cannot
   indict attention while your method depends on it. The defensible claim is narrower and
   more interesting: *pooled dual-encoder similarity is the wrong operator for
   absence-dominated relational structure.* Frame everything at the level of the **operator**,
   not the **architecture**.
2. **LaBSE was never trained for this.** Presenting it as a failure of LaBSE is a strawman;
   it is a failure of *the practice of using bitext-trained sentence similarity as a proxy for
   institutional convergence* — a practice that exists in the literature (Wang et al. 2025)
   and is worth correcting. Attack the practice, credit the model.
3. **Fix the truncation bug before publishing the baseline** (§1.1). A 256-token cap silently
   applied to 1,500-character inputs means your headline baseline is weaker than an honest
   implementation. Re-run it. If LaBSE improves to 0.70 and MALDCA still sits at 0.994, the
   paper is *stronger*, because the comparison is now unimpeachable.

---

## 6. Research program B — *Generalizing* beyond the 44 attributes

This is the answer to "we can't generalize it to other legal docs." You already built the
first half without framing it as the solution.

### The reframe

| | Domain-specific | Domain-general |
|---|---|---|
| **Instantiation** | the 44 attributes | — |
| **Schema** | — | **IG 2.0 components: A, D, I, Bdir, Bind, Cac, Cex, O** (regulative) / **E, F, P, M** (constitutive) |

The 44 attributes are *answers*. IG 2.0 is a **universal question generator**: every
prescriptive sentence in every legal system decomposes into *who* (A) is *how-bound* (D) to do
*what* (I) to *whom* (Bdir/Bind) *under what condition* (Cac) *with what qualification* (Cex)
*or else what* (O). No domain knowledge required to ask those questions — only to interpret
the answers.

Your `maldca/results/ig_coding_DPDP-8.json` already demonstrates this working on India's DPDP
Act 2023 — a statute with no relationship to domain names, coded with zero schema changes:

```
A(Data Fiduciary) D(shall) I(be responsible for complying)
Bdir(the provisions of this Act …) Cac(irrespective of any agreement to the contrary …)
```

That is the generalization mechanism, already running.

### The core research question

> **Can institutional convergence be computed over IG-coded statement graphs, with no
> domain-specific attribute list, and reproduce the accuracy of the hand-built 44-attribute
> schema?**

If yes, you have converted a bespoke codebook-automation tool into a general method for
comparative institutional analysis — a genuinely new capability, not a better score.

### The instrument: IG-MDCS

Represent each document as a **set of typed institutional statements**, not a vector. Define
convergence between documents A and B as an optimal assignment over statements:

```
IG-MDCS(A,B) = (1/|M|) Σ_(a,b)∈M  w_D·δ(D_a, D_b)        deontic force agreement
                                 + w_A·role_sim(A_a, A_b)  actor-role agreement
                                 + w_I·aim_sim(I_a, I_b)   action similarity (embedding OK here)
                                 + w_C·ctx_compat(C_a, C_b) activation-condition compatibility
                                 + w_O·δ(O_a≠∅, O_b≠∅)     enforcement-consequence presence
```

where `M` is a maximum-weight bipartite matching (Hungarian / Sinkhorn) between the two
statement sets, and **unmatched statements are penalized** — which is how *absence* becomes
representable (F1), the thing cosine could never do. Note that embedding similarity is used
*only* for `aim_sim`, inside a single component, where semantic similarity is genuinely the
right operator. The failure of embeddings is not that they are useless; it is that they were
being asked to carry the whole comparison.

### Validation ladder (each rung is a defensible claim)

| Rung | Experiment | Success criterion | Claim earned |
|---|---|---|---|
| 1 | IG-code all 27 NDRPs; recompute convergence with IG-MDCS only | AUC ≥ 0.95 vs. mechanism labels; ρ ≥ 0.75 vs. expert | *The hand-built schema is not necessary* |
| 2 | Check whether the 44 attributes are **recoverable** from IG codings (train a simple classifier: IG statements → each attribute) | ≥ 0.85 F1 on the discriminative attributes | *IG subsumes the codebook* |
| 3 | Does IG-MDCS fix judicial×judicial over-estimation? | gap shrinks from +0.521 toward ≤ +0.15 | *Generalization fixes a known failure* — the strongest possible result |
| 4 | Zero-shot transfer: DPDP 2023 vs. GDPR, **no schema changes** | convergence tracks legal-scholarly consensus on DPDP–GDPR divergence (consent, state exemptions, data-subject rights, cross-border transfer) | *The method is domain-general* |
| 5 | Third domain, deliberately distant (e.g. AI-act family, or BIT/investment treaties) | any coherent, expert-checkable output | *Not fitted to two domains* |

**Rung 3 is the one to aim for.** "Our generalization also repaired a limitation of our
specialized system" is a far better story than "our generalization matches our specialized
system," and it directly addresses the honest limitation you already published.

### Cost note

Rung 1 is the real work: IG coding 27 policies × ~15 sections is on the order of a few
thousand LLM calls. At your measured ~19 s/pair-equivalent on one GPU, this is days, not
months, and it is fully cacheable. Rung 2 is nearly free once rung 1 exists. Do rung 1 and 2
before committing to a venue.

### The validation problem you must confront

No ADICO/IG ground truth exists for NDRP/UDRP — the original brief deferred the IG agent for
exactly this reason. Options, in order of cost:

1. **Inter-coder agreement on a sample.** Two human coders (you + one) IG-code 100 statements
   independently; report component-level κ against the agent. IG 2.0's own literature reports
   human–human agreement figures you can benchmark against — if the agent lands within human
   disagreement, that is sufficient for a workshop paper.
2. **Downstream validity instead of coding validity.** If IG-MDCS reproduces expert structural
   convergence at ρ ≈ 0.8, the codings are good enough *for the task*, regardless of
   per-component accuracy. Weaker but much cheaper, and often the right call.
3. **Existing IG-annotated corpora** for cross-domain calibration — the institutional-grammar
   community has released coded datasets (US food-safety regulations, aquaculture and
   irrigation institutions among others). Codes from a genuinely unrelated regulatory domain
   are the cleanest external check that your agent implements *IG 2.0* and not
   *IG-as-refracted-through-your-prompt*. Verify what is currently downloadable at
   institutionalgrammar.org before promising this in a proposal.

---

## 7. Research program C — the architecture contribution (contingent on Probe 3/4)

**Run only if H_interface wins** (§4, Probe 3): the information is in the representation and
pooling destroys it. Then the fix is structural, not a bigger model:

> **Structure-aware pooling.** Instead of one CLS vector per document: segment into
> institutional statements (IG), embed each statement separately (short — well inside the
> 256-token limit, so no truncation), and compare **sets** via deontic-gated optimal
> transport. Concretely: mask the transport plan so that statements with incompatible deontics
> (`must` vs `may not`) cannot be matched at any cost, and so that unmatched mass is charged
> rather than ignored.

Properties that make this a real contribution rather than a wrapper:
- **Training-free.** Uses off-the-shelf encoders; no structural-convergence labels needed —
  which matters, because those labels are precisely what does not exist (§2, F6).
- **Absence-representable.** Unmatched-mass penalty *is* the absence signal.
- **Composable with logic.** Deontic gating is a hard constraint the network cannot express
  but the transport plan can.
- **Directly benchmarkable** against your existing table — same corpus, same metrics, and it
  slots in as a new row between LaBSE (0.640) and MDCS_raw (0.979). If it lands at ~0.90 with
  *no domain schema at all*, that is a headline result.

This is the piece that would make the work interesting to the embeddings/IR community, not
only to legal NLP.

---

## 8. Suggested paper decomposition

| Paper | Core claim | Status | Venue |
|---|---|---|---|
| **P1** (drafted) | Mechanism type is the structural divide in global NDRP; text similarity over-estimates harmonization | data complete | policy/legal informatics (e.g. CLSR) |
| **P2** (drafted) | Query-conditioned agentic decomposition beats pooled similarity by 35 AUC pts | needs §1.1 baseline re-run | NLLP 2026 |
| **P3** (new) | **Where attention fails on legal structure**: absence-blindness, dilution, connective-insensitivity — localized by probing, not asserted | §4, cheap, high value | NLLP / *ACL Findings |
| **P4** (new) | **IG 2.0 as domain-general institutional comparison**; reproduces P2 without a hand-built schema, transfers zero-shot to data-protection law | §6, main effort | ACL/EMNLP main, or JURIX |
| **P5** (optional) | Deontic-gated structured pooling: training-free structure-aware document similarity | §7, contingent on Probe 3 | IR/embeddings venue |

**Recommended order: P3 first.** It is weeks not months, uses assets you already have,
produces the mechanistic result that justifies P4's existence, and P3's Probe 5 (attention
mass with/without query) is the empirical bridge that makes P4's design look inevitable rather
than ad hoc.

---

## 9. Concrete next actions

1. **Fix `LABSE_TEXT_CHARS`** ([section_mapper.py:53](maldca/agents/section_mapper.py#L53)) to
   ≤900, or chunk-and-max-pool. Re-run the LaBSE baseline and the section-alignment numbers.
   Report the corrected figure in P2.
2. **Build the minimal-pair set** (§4 Probe 1). 200 clauses × 7 inverting + 5 preserving edits.
   Deontic/negation/connective/actor edits are scriptable; mechanism-swap and remedy-deletion
   need light manual curation. This is the highest value-per-hour item in the whole program.
3. **Run the dilution curve** (§4 Probe 3) with a long-context encoder. This one experiment
   decides the framing of P3 and the necessity of P5.
4. **IG-code all 27 NDRPs** with the existing `ig_run.py`. Cache aggressively; this unlocks
   rungs 1–3 of §6 and is the long pole.
5. **Write the SSR figure first.** If SSR < 1 holds, that plot is the spine of P3 and you will
   know within a day whether the story is real.

---

## 10. The one-line version

> Legal structural convergence is decided by what a document *lacks*, by *who* is bound
> rather than *what* is discussed, and by single connectives that invert meaning. Pooled
> attention measures presence, topic, and mass. MALDCA works not because it has a better
> representation but because 44 hand-written questions supply the conditioning that pooling
> cannot — and it fails to generalize for exactly the same reason. **Institutional Grammar 2.0
> is a question generator that needs no domain knowledge; the research program is to show that
> conditioning on it recovers the accuracy of the hand-built schema, and repairs the failures
> the hand-built schema caused.**

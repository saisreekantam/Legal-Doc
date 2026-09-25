# IG annotation quality — pilot, and what it changes

Answering the reviewer objection directly: *"your 0.812 might simply be an
artifact of noisy LLM extraction."*

**Headline: it is not — but the pipeline is built on the coder's two weakest
components and ignores its three strongest.** That is a specific, fixable
design error, and it reorders the remaining experiments.

---

## 1. Method

Apparatus in [`eval/annotate.py`](../eval/annotate.py). Three deliberate
design choices:

**Annotation is provision-level, not statement-level.** A statement id like
`estonia_eerdr::24.s7` means "the 7th statement the coder extracted from
provision 24". A blind annotator cannot know which statement that is, so
statement-level annotation is ill-posed wherever a provision holds more than
one statement — and the corpus mean is 2.25. Worse, it would silently *assume*
the coder found the right number of statements, which is itself under test. So
the annotator codes every statement in a provision and scoring aligns the two
sets greedily by component affinity. Unmatched gold statements contribute false
negatives, unmatched predictions contribute false positives, so segmentation
error lands in the component scores instead of hiding.

**The sheet is blind.** Provision text only; the model's coding is withheld.

**Sampling is stratified** over document, statement type, deontic presence,
object presence, function frequency, and single-vs-multi-statement provisions —
so the two defect axes from the completeness audit are present in proportion
and the sample cannot be accused of cherry-picking clean examples.

**Deontic is scored on normalized force**, not surface string: `shall` ≡
`must`, `shall not` distinct. Surface scoring would over-penalise the first and
under-penalise the second — the distinction the whole pipeline turns on.

---

## 2. Results (pilot, n = 13 provisions / 15 gold statements)

**Statement segmentation:** P 0.93 · R 0.87 · **F1 0.90**
**Statement-type accuracy** (regulative/constitutive/hybrid, on aligned pairs): **100%**

| Component | P exact | R exact | **F1 exact** | F1 partial | agreed absent |
|---|---|---|---|---|---|
| **D** — Deontic | 0.92 | 0.92 | **0.92** | 0.92 | 0 |
| **Cac** — Activation Condition | 1.00 | 0.78 | **0.88** | 0.88 | 5 |
| **A** — Attributes (actor) | 0.75 | 0.90 | **0.82** | 0.82 | 0 |
| **Bdir** — Direct Object | 0.57 | 0.33 | **0.42** | 0.53 | 1 |
| **I** — Aim (action) | 0.33 | 0.31 | **0.32** | 0.56 | 0 |
| **Cex** — Execution Constraint | 1.00 | 0.18 | **0.31** | 0.31 | 2 |
| Bind — Indirect Object | 0.00 | 0.00 | 0.00 | 0.40 | 9 |
| O — Or else | — | — | — | — | 11 |

---

## 3. The finding that changes the plan

Rank the components by measured reliability, then mark how the pipeline uses
each:

| Component | F1 | How iggen uses it |
|---|---|---|
| D — Deontic | **0.92** | comparison only |
| Cac — Condition | **0.88** | **not used at all** |
| A — Actor | **0.82** | comparison only (removed from the key) |
| Bdir — Object | 0.42 | **clustering key** |
| I — Aim | 0.32 | **clustering key** |

> **The clustering key is `I + Bdir[:60]` — the coder's two *least* reliable
> components. The three most reliable (D 0.92, Cac 0.88, A 0.82) are either
> used only downstream or not used at all.**

This is a much better explanation of the fragmentation and low overlap than any
threshold or linkage setting. Induction is deciding *which statements perform
the same institutional function* using spans that are right about a third of
the time exactly, half the time partially — while the components the coder gets
right sit unused or downstream.

It also explains why the earlier quality filters *hurt* (see
[`DIAGNOSIS.md`](DIAGNOSIS.md) §2): filtering on Object/Deontic *presence*
removed statements without improving the *correctness* of the key, so it
destroyed coverage for nothing. Completeness was never the problem.

---

## 4. What this licenses saying — and what it does not

**Defensible now.** The coder segments statements at F1 0.90 and types them at
100%; deontic force — the operator that drives every score in the comparison
stage — is extracted at F1 0.92 with normalized matching. Actors 0.82,
activation conditions 0.88 with perfect precision. The claim this licenses,
stated at the strength the evidence actually supports:

> The 0.812 result is unlikely to be explained simply by *uniformly* noisy
> extraction, because several components that directly encode institutional
> structure have high measured agreement. However, the current induction key
> relies disproportionately on lower-reliability components, so extraction
> quality remains a plausible bottleneck.

The stronger version — "the 0.812 is not noise" — is **not** earned, and
should not be written. `I` at F1 0.32 is not a minor component: it is
literally one half of the clustering key. Until the human annotation lands,
selective noise in exactly the dimensions induction depends on remains a live
explanation.

**The sharper framing.** The coder is not uniformly noisy; it is *selectively*
noisy, and selectively noisy in precisely the components induction consumes.
That is both a stronger result and an actionable one, because it names a
specific stage to fix rather than indicting the extractor as a whole.

**Not defensible.** This is a **pilot at n = 13 provisions / 15 statements**,
not the 200–300 needed. Confidence intervals are wide and no per-component
number here should be quoted without them. Three further limits:

1. **The annotator is Claude, not a human.** Independent of the coder
   (qwen3:14b) and working from source text alone, but a model judging a model.
   The apparatus scores a human gold file identically — that pass still needs
   doing, and dual-coding with inter-annotator agreement is what makes it
   citable.
2. **Segmentation scoring is partially anchored**: the sampler's summary showed
   `n_predicted` per provision before annotation. Component scores are
   unaffected; the 0.90 segmentation F1 should be treated as an upper bound.
3. **Bind and O are unmeasured** — 9 and 11 agreed-absent out of 15, so their
   F1 values rest on almost no positive support and mean nothing yet.

---

## 5. Revised experiment order

The evidence has reordered the three planned experiments.

**1. Rebuild the clustering key from reliable components (new, now first).**
Test keys: `I+Bdir` (current), `A+I+Bdir` (actor restored), `I+Bdir+Cac`,
`A+I+Cac`, `Cac`-weighted. If the reliable components carry more signal than
the unreliable ones, this is a large gain for no domain knowledge and no new
inference — codings are cached.

**2. Actor normalization** (was first). Now doubly motivated: A is reliably
extracted (0.82) but surface-variable across documents (`you`/`we` in the UDRP
vs `the Respondent`/`the Registrar` elsewhere), which is exactly why removing
it from the key helped earlier. Normalize surface actor → canonical
institutional role, then restore it to the key. Reliable *and* comparable.

**3. Cac matching** (was third). Promoted by the numbers: Cac is the second
most reliable component at F1 0.88 with **precision 1.00**, and is currently
unused. The user's example is exactly right — *"the panel shall order transfer
**if** …"* is not *"the panel may order transfer"* — and conditions are the
cheapest untouched source of discrimination.

**4. Hierarchical merging of induced dimensions** (was second). Unchanged in
value but now lower priority: merging dimensions built from unreliable keys
compounds the error rather than fixing it. Do it after 1–3.

**5. Scale the annotation to 200–300 with human coders**, dual-coded. This
pilot shows the apparatus works and where the weakness is; it does not
substitute for the real thing.

---

## 6. Reproducing

```bash
python -m iggen.eval.annotate sample \
    --statements iggen/results/best_statements.json -n 40 --per-doc-cap 3 \
    --out iggen/results/annotation_sheet.md          # blind sheet + .jsonl

# annotate, then:
python -m iggen.eval.annotate score \
    --statements iggen/results/best_statements.json \
    --gold iggen/results/gold_pilot.jsonl
```

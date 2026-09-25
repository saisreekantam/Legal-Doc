# iggen — induced institutional comparison

**Tier 1 + 2 + 3 generalization of MALDCA.** Compares regulatory documents over
comparison dimensions **induced from the corpus**, instead of a hand-authored
attribute list.

---

## Why this exists

`maldca/` compares documents over 44 attributes a human wrote by reading the
UDRP. [`attribute_extractor.py:277`](../maldca/agents/attribute_extractor.py#L277)
literally asserts `len(ATTRIBUTES) == 44`. That list *is* the domain knowledge,
and it is why the system cannot move to another corpus:

- **Judicial × judicial over-estimation (+0.521 vs expert).** Two non-UDRP
  policies score 0.521 against an expert value of 0.000, because 44 UDRP-shaped
  questions have nothing to ask about them — every discriminative slot goes
  `false` on both sides and the residual boilerplate dimensions float the score.
- **New domain ⇒ new codebook.** Applying MALDCA to data-protection or
  procurement law means authoring and validating a new attribute list: weeks of
  expert time before the first number.

`iggen` replaces the fixed schema with a **procedure that builds one**. The
procedure is universal; the schema it produces is local to the corpus — which
is correct, because a data-protection corpus should be compared on consent and
transfer dimensions, not on panel composition.

## The three tiers

| Tier | What | Domain knowledge required |
|---|---|---|
| **1** | IG 2.0 decomposition — every provision → `A/D/I/Bdir/Bind/Cac/Cex/O` (regulative) or `E/F/P/M/…` (constitutive) | **none** |
| **2** | Schema induction — cluster statements by institutional function; keep the discriminative clusters | **none** |
| **3** | Weighting + reference choice | ~1 hour of expert time, *optional* |

Tier 3 is deliberately not automated. Comparative law is explicit that salience
is relative to the purpose of the comparison; a system that picks weights by
itself is not more general, it is just hiding an unexamined choice. Declared
weights are stronger scholarship than hidden heuristics — and an hour is a
rounding error against the weeks Tier 2 removes.

## Pipeline

```
ingest ── segment ── IG code ── induce ── profile ── compare
 (A1)      (A2)       (A3/T1)   (A4/T2)    (A5)     (A6/T3)
                                                        │
                                                     report (A7)
```

| Stage | Module | Notes |
|---|---|---|
| Ingest | [`agents/ingest.py`](agents/ingest.py) | txt + pdf, strips page furniture, de-hyphenates |
| Segment | [`agents/segment.py`](agents/segment.py) | enumeration markers (`4.`, `(a)`, `(iii)`, `Article 5`, `§ 4`), merge/split to provision size |
| **IG code (T1)** | [`agents/ig_coder.py`](agents/ig_coder.py) | batched, cached, per-provision retry; multilingual institutional screen that **fails open** |
| **Induce (T2)** | [`agents/induce.py`](agents/induce.py) | agglomerative clustering on function phrases; discriminativeness filter |
| Profile | [`agents/profile.py`](agents/profile.py) | doc × dimension, **absence is an explicit value** |
| **Compare (T3)** | [`agents/compare.py`](agents/compare.py) | symbolic scoring over presence / deontic / actor |
| Report | [`agents/report.py`](agents/report.py) | every score decomposes to named dimensions with evidence |

## The three design decisions that matter

**1. The clustering key excludes the deontic.**
`build_function_phrase` renders `A + I + Bdir` and deliberately drops `D`. Two
documents that both address "transfer of the disputed name" — one obliging it,
one merely permitting it — must land in the *same* dimension so the comparison
stage can score their deontic **dis**agreement. Folding the deontic into the
key would split them into separate dimensions and the divergence would silently
vanish.

**2. Shared absence earns no credit.**
Only dimensions present in at least one document enter the average. Two
documents are not alike because they both fail to regulate something the rest
of the corpus does. This mirrors the `min()` in MALDCA's expert rubric.

**3. Two different quantities, reported separately.**

| | Symmetric | Question |
|---|---|---|
| `convergence(A,B)` | yes | How alike are these two institutions? |
| `conformity(A,R)` | no | How much of R's institutional profile does A implement? |

Conflating these is what produced MALDCA's +0.521 error. Two judicial policies
that both route disputes to court **are** mutually convergent — correctly
scoring high — while conforming to the UDRP at ~0. MALDCA's expert rubric
measures *conformity*; MDCS measures something closer to *convergence*. The
"error" is therefore partly a category mismatch, not purely a system defect,
and reporting both dissolves it.

## Usage

```bash
# size the job first — no LLM calls
python -m iggen.run --corpus maldca/data/wang_10_countries --glob '*.txt' --dry-run

# full run
python -m iggen.run \
    --corpus maldca/data/wang_10_countries --glob '*.txt' \
    --reference UDRP_Policy_ICANN_2024 \
    --name-dimensions --explain 5 --prefix ndrp_txt

# the validation experiments
python -m iggen.eval.recovery  --result iggen/results/ndrp_txt_result.json
python -m iggen.eval.mechanism --result iggen/results/ndrp_txt_result.json
```

Coding is cached content-addressed on `(prompt_version, model, clause_text)`,
so clustering and scoring parameters can be swept freely without paying for
inference again. Bump `CODER_PROMPT_VERSION` in [`config.py`](config.py) to
invalidate.

## Evaluation

**[`eval/recovery.py`](eval/recovery.py) — the falsifiable test of the
generalization claim.** Do the induced dimensions recover the 44 hand-written
attributes? Every outcome is a result: high recovery means the codebook was
inducible and the authoring avoidable; partial recovery *measures* the boundary
of what can be automated; and dimensions matching no attribute are candidates
the hand-built codebook **missed** — the corpus choosing the comparison space
instead of the author's UDRP priors.

**[`eval/mechanism.py`](eval/mechanism.py) — external validity.** Does a
pipeline that was never told what a panel is reproduce paper 1's mechanism
divide? Outputs are formatted for paper 2's baselines table (AUC, Δsep, group
means).

## Tests

```bash
python iggen/tests/test_pipeline.py       # 24 tests, no LLM, no model download
```

Runs the entire chain on `StubClient` + `HashingEmbedder`, so induction and
scoring logic is verified independently of inference quality. The load-bearing
cases:

- `test_deontic_negation_never_collapses_to_positive` — `shall not` must never
  normalize to `must`
- `test_function_phrase_excludes_deontic` — design decision 1
- `test_shared_absence_earns_no_credit` / `test_absence_in_one_document_is_full_divergence` — design decision 2
- `test_two_nonconformant_docs_converge_with_each_other` — design decision 3
- `test_coder_retries_provisions_dropped_from_a_batch` — silent provision loss
  would register downstream as institutional **absence**, the one signal this
  pipeline must never fabricate

## On using LaBSE here

[`ATTENTION_FAILURE_LEGAL_STRUCTURE.md`](../ATTENTION_FAILURE_LEGAL_STRUCTURE.md)
argues pooled document-level cosine cannot measure institutional convergence.
This pipeline uses LaBSE anyway, without contradiction: the failure described
there is a failure of *what the operator is applied to*.

- **Document-level pooling** — a 40-token operative clause is 0.3% of a
  12k-token sequence, and LaBSE truncates at 256 tokens anyway. Signal destroyed.
- **Function-phrase similarity** — a 5–25 token span compared to another short
  span for semantic equivalence. That is exactly LaBSE's training objective,
  and it is what makes clustering cross-lingual for free: a German and an
  English rendering of the same institutional function cluster together with no
  translation step.

Embeddings never score convergence here. They only decide *which statements
address the same institutional function*. Convergence itself is computed
symbolically over deontic force, actor, and presence/absence — which is where
the structure actually lives, and what no attention layer can do.

## Known limits

- **Needs a corpus, not a pair.** Cluster discriminativeness is only meaningful
  with enough comparable documents — roughly 15+. This generalizes to
  *corpus-level comparative institutional analysis*, not to "compare these two
  arbitrary documents."
- **Coding quality bounds everything.** A missed statement becomes a false
  absence, which the scorer treats as full divergence. The batch-retry path and
  the fail-open screen exist for this reason; residual error is not yet measured
  against human IG coding (see the `eval/` roadmap in
  [`LITERATURE_BASELINES_LANDSCAPE.md`](../LITERATURE_BASELINES_LANDSCAPE.md) §C3
  — Bushouse et al.'s per-component protocol is the right yardstick).
- **Functional equivalence is unmodelled.** A specialized IP tribunal and a
  UDRP panel may be functionally equivalent while structurally distinct; the
  pipeline would call that divergence. This is the hard core of comparative law
  and is not solved here.
- **Cluster granularity is a free parameter.** `--cluster-distance` changes how
  many dimensions are induced. Sweep it and report sensitivity; a result that
  only holds at one threshold is not a result.

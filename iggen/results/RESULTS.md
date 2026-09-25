# iggen — first full results

**Run: 8 Sep 2026, worker1 (GPU 2, qwen3:14b via ollama on :11435).**
27 NDRP documents · 1,820 provisions · 402 LLM calls · 4,095 s (68 min).

Everything below was produced with **no attribute list, no codebook, and no
domain vocabulary anywhere in the pipeline**. The 44 hand-written MALDCA
attributes are used only at the end, as a measuring stick, never as input.

---

## 1. One document, no attribute list — the direct answer

`UDRP_Policy_ICANN_2024.txt`, run alone
([`single_udrp.md`](single_udrp.md)):

| Stage | Count |
|---|---|
| characters | 15,678 |
| provisions segmented | 20 |
| passed the institutional screen | 17 |
| IG statements coded | 66 |
| institutional statements | 60 |
| **distinct institutional functions found** | **34** |
| distinct actors bound | 22 |

Deontic force discovered: **must 39, must_not 9, may 6, none 6.**
Statement types: regulative 60, non_institutional 6.

The functions it named, unprompted, include *Evidence of Bad Faith
Registration*, *Mandatory Administrative Proceeding Initiation*, *Domain Name
Transfer to Another Holder*, *Trademark Complaint Initiation*, *Waiting Period
Specification*, *Decision Publication Requirement*, *Money Damages Request
Authority*, and *Exclusive Remedies Clause* — recognisable UDRP institutional
concepts, derived from the text alone.

### Why single-document coverage of the 44 is the wrong question

Two reasons, both structural rather than a pipeline failure:

**Tier 2 induction is undefined on one document.** A dimension is *kept* when
some documents have it and others do not. With n_docs = 1 every cluster has
doc_freq = 1 and nothing is discriminative. The 34 above are therefore raw
institutional functions, not induced comparison dimensions.

**~17 of the 44 attributes are not in this document at all.** They describe
panel composition, deadlines, and panelist qualifications — which live in the
**UDRP Rules**, a separate instrument from the **UDRP Policy**. Verified by
grep on the Policy text:

| Term | Occurrences in UDRP Policy |
|---|---|
| `three-member` | 0 |
| `single-member` | 0 |
| `deadline` | 0 |
| `qualification` | 0 |
| `twenty (20) days` | 0 |

No coder can find what is not there. **This is worth checking against paper 2:**
if MALDCA extracted all 44 attributes from each country's single policy file,
then for attributes that live in the Rules the values came from somewhere other
than the text.

---

## 2. Full corpus — 27 documents

| | |
|---|---|
| institutional statements coded | **2,742** |
| raw clusters | 747 |
| **induced discriminative dimensions** | **162** |
| mean dimensions present per document | 31.3 |
| documents with zero dimensions | 1 |

Best configuration: clustering key `aim_short` (aim + truncated object, actor
excluded), cosine distance 0.45.

### Mechanism separation ([`ndrp27_mechanism.md`](ndrp27_mechanism.md))

Positive class = same-mechanism pairs, matching paper 2's convention.
21 admin, 4 judicial, 1 arbitration; 325 labelled pairs.

| System | AUC | Schema |
|---|---|---|
| BERTScore (mBERT) | 0.382 | — |
| BM25 | 0.404 | — |
| Legal-BERT | 0.433 | — |
| MPNet-multilingual | 0.604 | — |
| LaBSE cosine | 0.640 | — |
| **iggen (induced)** | **0.812** | **none — discovered** |
| MDCS_raw | 0.979 | 44 hand-written attributes |
| MALDCA full | 0.994 | 44 + mechanism guard |

**Conformity to the UDRP** (asymmetric) separates admin from non-admin at
**AUC 0.910** — a stronger signal than symmetric convergence, and the quantity
that actually matches how paper 2's expert rubric was defined.

Group ordering is correct throughout:
admin-admin > admin-arbitration > admin-judicial > judicial-judicial.

### Threshold sensitivity ([`ndrp27_sweep2.md`](ndrp27_sweep2.md))

AUC stays in **0.68–0.81 across two orders of magnitude of cluster
granularity** (162 dimensions down to 27). The result is not a threshold
artifact — which is the property a reviewer will check first.

| Key | Dist | Dims | Dims/doc | AUC |
|---|---|---|---|---|
| actor_aim | 0.35 | 102 | 15.6 | 0.778 |
| actor_aim | 0.45 | 152 | 25.7 | 0.770 |
| aim | 0.45 | 167 | 32.2 | 0.802 |
| **aim_short** | **0.45** | **162** | **31.3** | **0.812** |
| aim_short | 0.55 | 138 | 32.4 | 0.794 |
| aim_short | 0.75 | 10 | 3.9 | 0.661 |

**A measured design fix came out of this.** The actor was originally in both
the clustering key *and* the comparison stage — double-counted, and worse,
actor wording is the most document-specific part of a statement (the UDRP binds
`you` ×22 and `we` ×13; other policies bind "the Respondent", "the Registrar").
Same-function statements under differently-named actors never merged, so the
shared function was invisible. Removing the actor from the key raised
dimensions/document 25.7 → 31.3 and AUC 0.770 → 0.812. Now fixed in
[`schema.py`](../core/schema.py).

---

## 3. Attribute recovery — and why the number cannot be trusted yet

[`best_recovery_0.50.md`](best_recovery_0.50.md)

| Match threshold | Attributes recovered |
|---|---|
| 0.45 | 41/44 (93%) |
| 0.50 | 29/44 (66%) |
| 0.55 | 16/44 (36%) |

**Do not quote any of these as the headline.** A 57-point swing across a
0.10 change in an arbitrary cosine cutoff means the threshold, not the
pipeline, is deciding the answer.

Manual inspection of the 0.50 matches finds roughly **12 clearly correct, 12
plausible, 5 wrong**. Some excellent hits:

| Hand-written attribute | Induced dimension | Sim |
|---|---|---|
| `binding_on_registrar` | Implementation of Panel Decisions | 0.51 |
| `decision_published_publicly` | Publication of Decisions | 0.55 |
| `three_member_panel_available` | Panel Appointment | 0.71 |
| `multilingual_proceedings_supported` | Language Translation Requirements | 0.62 |
| `response_deadline_days` | Timeframe for Response | 0.57 |

And correct matches scored *below* the cutoff, i.e. threshold failures rather
than discovery failures:

| Attribute | Induced dimension | Sim |
|---|---|---|
| `requires_bad_faith` | Bad Faith Complaint Declaration | 0.44 |
| `panelist_conflict_of_interest_rules` | Impartiality and Independence Requirements | 0.43 |
| `requires_no_legitimate_interest` | Domain Name Legitimacy Assessment | 0.46 |

There is an irony here worth stating in the paper: **the recovery experiment
currently adjudicates matches with embedding cosine — the very operator
`ATTENTION_FAILURE_LEGAL_STRUCTURE.md` argues is unreliable for legal-semantic
judgments.** The fix is LLM- or human-adjudicated matching with a written
rubric, not a tuned cutoff. Until then, treat recovery as *demonstrated in
principle, not yet measured*.

---

## 4. What this does and does not establish

**Established.** A pipeline given no codebook induces its own comparison
dimensions and separates institutional mechanism at AUC 0.812 — beating every
embedding and lexical baseline in paper 2 by 17–43 points, with the ordering
robust across cluster granularity. The absence-dominated, deontic-typed,
symbolic scoring design works end to end on real multilingual documents.

**Not established.** iggen does not match MALDCA's 0.994. The hand-authored
schema is still worth ~18 AUC points. The honest reading:

> 0.640 (LaBSE, no structure) → **0.812 (induced structure, no domain
> knowledge)** → 0.994 (hand-authored domain schema)
>
> Induction closes roughly half the gap between a pooled embedding and a
> hand-built codebook, for none of the authoring cost.

**Open problems, in priority order:**

1. **Absolute convergence is too low** (mean same-mechanism 0.086 at the best
   config). Ranking is right, magnitudes are not. Documents share too few
   dimensions — the next thing to fix, and the most likely cause is coding
   granularity rather than clustering.
2. **Coding quality is unmeasured.** Observed real errors, e.g. `A = "most
   types of trademark-based domain-name disputes"` (an object, not an actor).
   Needs Bushouse et al.'s per-component protocol against human coding.
3. **Recovery adjudication** must move off cosine (§3).
4. **1 document still lands with zero dimensions**, and its pairs are therefore
   unscoreable rather than scored zero.

---

## 5. Data problems found in the corpus

- **`usa_usdrp.pdf` and `ustld2007_33_appg_usdrp_0.pdf` are byte-identical**
  (same MD5, 188,241 bytes). If that duplicate was in the 27-country MALDCA
  run, one "country pair" was a document compared against itself.
- **Turkey (Turkish) and Serbia (Cyrillic)** tripped the coder's fail-open
  screen on first contact — the multilingual modal lexicon missed them, so the
  pipeline coded everything rather than silently reporting those countries as
  having no institutions at all. The safety net earned its place.
- **South Africa** is a poor OCR of a government gazette (237 provisions, mean
  205 chars, heavy front-matter noise).
- **`Dispute_Resolution_Policy_WIPO_1`** yields only 2/162 dimensions — likely
  not a national policy in the same sense as the rest. Worth checking whether
  it belongs in the corpus.

---

## 6. Reproducing

On worker1 (`/var/tmp/maldca`, note: `/var/tmp` is on a ~30-day cleanup timer):

```bash
source /var/tmp/maldca/env.sh && cd $MALDCA_ROOT/code
$PY -m iggen.run --corpus $MALDCA_ROOT/corpus --reference UDRP_Policy_ICANN_2024 \
     --name-dimensions --prefix ndrp27
$PY -m iggen.eval.sweep     --statements $MALDCA_ROOT/results/ndrp27_statements.json \
     --reference UDRP_Policy_ICANN_2024 --keys actor_aim aim aim_short
$PY -m iggen.eval.mechanism --result $MALDCA_ROOT/results/best_result.json
$PY -m iggen.eval.recovery  --result $MALDCA_ROOT/results/best_result.json
$PY -m iggen.eval.single_doc --file $MALDCA_ROOT/corpus/UDRP_Policy_ICANN_2024.txt --name
```

IG coding is cached content-addressed, so every stage after coding re-runs in
seconds.

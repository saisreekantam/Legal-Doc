# Out-of-Domain Generalization Test: GDPR vs DPDP Act

**Run date:** 2026-10-01
**Result:** MDCS = **0.9202** ("strong convergence") on a pair with no domain-name dispute content.

This document records a negative result. MALDCA was run unmodified on two data-protection
statutes to test whether the seven-agent architecture generalizes beyond the UDRP/NDRP corpus.
It does not — and the way it fails is the finding: the pipeline does not degrade or error on an
out-of-domain pair, it returns its most confident possible output with no warning.

Artifacts: [`maldca/results/gdpr_dpdp/`](maldca/results/gdpr_dpdp/) (result JSON, run log),
corpora in [`maldca/data/dp/`](maldca/data/dp/).

---

## 1. Setup

| | |
|---|---|
| doc1 | GDPR — Regulation (EU) 2016/679, 99 articles, 214,733 chars, 34,156 words |
| doc2 | DPDP Act 2023 (India), 63,612 chars, 10,670 words |
| Countries passed | `EU`, `India` — neither present in `KNOWN_MECHANISMS` |
| Model | `qwen3:4b` |
| Device | CPU, 12 cores (GPU unavailable) |
| Wall time | 77m56s, exit 0 |

GDPR text was assembled article-by-article from gdpr-info.eu (EUR-Lex blocks automated
retrieval); the underlying text is Regulation (EU) 2016/679. DPDP is the MeitY PDF, extracted
with pdfplumber.

**Reproducibility caveat:** the run required `OLLAMA_TIMEOUT` raised from its hardcoded 240s to
1200s, because a 5,300-token prompt at ~29 tok/s CPU prompt-eval exceeds the default. That change
is *not* committed here, so this result cannot be reproduced from committed code without raising
the timeout locally. A prior attempt with `qwen3:14b` was abandoned after 15 minutes of
consecutive timeouts.

---

## 2. Result

```
MDCS(EU, India) = 0.9202   (tier: strong convergence)
  FE = 1.000   PS = 0.800   OS = 0.975   CC = 0.853   NF = 0.899
  mechanism_guard_fired = False     mechanism_penalty = 1.0
  wang_cosine = 0.656              FPR = 0.000
  severity = none                  extraction_flags = 0
```

For comparison, from `MALDCA_Project_Report.md`: across all 55 UDRP pairs the highest score was
Ireland ↔ USA at **0.787**, and §8 states that *"no country pair achieves strong convergence
(≥ 0.80)."* Two statutes containing no domain-name dispute provisions scored higher than every
genuine pair in the corpus.

### Per-attribute detail

`_bool_sim` returns 1.0 only when both documents are True, 0.5 when both are False, 0.0 when they
disagree. Every 1.0 below therefore asserts the feature is **present in both GDPR and DPDP**.

| FE (8/8 at 1.0) | PS | OS |
|---|---|---|
| `dispute_provider_type` 1.0 | `single_member_panel_available` 1.0 | `remedy_transfer` 1.0 |
| `three_element_conjunctive_test` 1.0 | `three_member_panel_available` 1.0 | `remedy_cancellation` 1.0 |
| `binding_on_registrar` 1.0 | `complainant_can_select_size` 1.0 | `court_appeal_available` 1.0 |
| `mandatory_submission_for_registrant` 1.0 | `respondent_can_select_size` 1.0 | `mutual_jurisdiction_clause` 1.0 |
| `complainant_must_have_trademark` 1.0 | `filing_method_online` 1.0 | `remedy_financial_penalty` 1.0 |
| `panel_decides` 1.0 | `registrar_lockdown_during_proceeding` 1.0 | `remedy_costs_awarded` 1.0 |
| `arbitration_rules_apply` 1.0 | `response_deadline_days` 0.5 | `default_decision_if_no_response` 1.0 |
| `scope_ccTLD_only` 1.0 | `panel_decision_days` 0.5 | `implementation_waiting_period_days` 0.5 |

**21 of 24 attributes scored 1.0; none scored 0.0.** The two documents never disagreed on a single
boolean. The only three abstentions are the integer fields — the model declined on numbers and
affirmed essentially every yes/no question.

Asserted claims include: GDPR is scoped to ccTLDs only; both laws provide domain transfer and
cancellation as remedies; both let the complainant choose between single- and three-member panels;
both bind the domain registrar; both require the complainant to hold a trademark; both apply the
UDRP three-element conjunctive test.

The reasoning agent's narrative opens:

> "The MDCS score of 0.9202 demonstrates strong structural convergence between EU and Indian
> **domain name dispute resolution policies**, indicating near-identical alignment across key
> dimensions."

---

## 3. Upstream stage behavior

| Stage | Outcome |
|---|---|
| Parser pass 1+2 (regex) | GDPR 5/11 labels, DPDP 4/11. All six FE-critical labels absent from both: `eligibility_requirements`, `bad_faith_criteria`, `legitimate_interest_criteria`, `panel_structure`, `fee_structure`, `dispute_mechanism_type` |
| Parser pass 3 (LLM) | GDPR: recovered **nothing** (correct). DPDP: "recovered" **`panel_structure` and `fee_structure`** |
| Section mapper | 4 direct, 0 cross_label, 1 unmatched_a, 2 unmatched_b. `coverage_ratio` 0.3636, `direct_mean_score` 0.656 |

Two upstream observations matter.

**Spurious label spans.** GDPR's `evidence_requirements` captured 70,837 chars — 33% of the entire
regulation. GDPR has no evidence-requirements provision; a broad regex swallowed a third of the
text and labelled it. `communication_requirements` (20,311) and `procedural_steps` (18,944) have
the same character.

**Pass 3 on DPDP is the Dominica problem one layer upstream.** DPDP does establish a Data
Protection Board with appointed members, and does carry a penalty schedule — so the model found
text that superficially fits a UDRP label and mapped it. A statutory adjudicatory Board is not a
UDRP arbitration panel and statutory penalties are not dispute-filing fees. The mapping is
plausible enough to pass a glance and wrong in exactly the way this project exists to detect.

---

## 4. Why none of the three safety nets fired

**(a) `_bool_sim` rewards agreement, not correctness.** Both-True scores 1.0 while
both-False scores 0.5, so two documents hallucinated the same way produce perfect agreement — and
a model that confabulates outscores one that abstains. Note this is the *opposite* of the
convention used by the expert-judge formula in `analysis/manual_judge.py`, where
`min(F_A, F_B)` gives shared absence zero and `paper2_findings.md` §7 states shared absence
should not receive credit. The two conventions should be reconciled.

**(b) FPR is one-directional.** `FPR = max(0, wang_cosine − MDCS)` detects only surface similarity
*exceeding* the structural score. Here the structural score exceeded surface similarity by 0.264,
so FPR clamped to zero and read as healthy. The detector is structurally incapable of catching an
inflated MDCS.

**(c) The anti-hallucination guard is gated on document length.** The
*"Absence of text = false. Do not hallucinate."* block in `_llm_extract_cluster` fires only below
`SHORT_DOC_THRESHOLD = 600` words. It was added for Dominica's ~400-word policy. GDPR (34,156
words) and DPDP (10,670) both sail past it, so the one protection that addresses this failure mode
never applied.

A related floor, measured separately: `compute_mdcs({}, {}, None, None, [])` returns **0.4781**
(fe 0.4375, ps/os/cc/nf 0.5), because None-vs-None scores 0.5 on every attribute. Total extraction
failure is therefore nearly indistinguishable from genuine structural divergence
(Dominica ↔ USA = 0.393).

---

## 5. What this does and does not show

**Does show.** The domain is baked into eight locations across six files (attribute schema,
cluster routing, section labels and regex, four dimension weight maps, the
`dispute_provider_type` special case in `_sim`, the mechanism ontology, country ground-truth
tables, and the divergence phrasings in `reasoning.py`). On an out-of-domain pair the result is
not an error or a low score but a maximally confident false positive with zero flags. Points
(a), (b) and (c) above are properties of `comparison.py` and `attribute_extractor.py`, independent
of model choice.

**Does not show.** This run used `qwen3:4b` on CPU, not the published `qwen3:14b`. A larger model
would likely hallucinate less at the attribute level, and FE might fall below 1.000. It does not
follow that the score becomes correct — the scoring properties that convert agreement into
confidence are unchanged — but the magnitude is untested on 14B and should be treated as an open
ablation.

## 6. Suggested follow-ups

1. **Propagate extraction confidence into the score.** Weight each attribute by whether it was
   actually extracted so `total_weight` shrinks on missing data, and return a low-confidence
   result rather than 0.4781 or 0.9202 when coverage is poor. This is the single change that
   converts a silent false positive into an honest refusal.
2. **Gate the hallucination guard on coverage, not length.** `coverage_ratio` was 0.3636 here and
   nothing downstream treated that as disqualifying.
3. **Make FPR bidirectional**, or add a separate check for MDCS exceeding surface similarity by a
   wide margin.
4. **Reconcile the shared-absence convention** between `_bool_sim` and the expert-judge formula.
5. **Rerun on `qwen3:14b`** once GPU access is restored, as the ablation described in §5.
6. **Run GDPR ↔ UDRP and DPDP ↔ UDRP separately** to establish whether 0.9202 is specific to this
   pairing or whether the UDRP schema inflates any document fed to it.

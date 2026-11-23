# Manual Verification Worksheet — GDPR vs DPDP Act

**Reported result: MDCS = 0.9202** (tier: strong convergence) — FE 1.0, PS 0.8, OS 0.975, CC 0.8529, NF 0.8993

This file exists so a human can check the result by hand. It separates three questions that are easy to conflate:

1. **Is the arithmetic right?** (§1 — verified, yes)
2. **Are the extracted attribute values right?** (§2 — this is the part that needs you)
3. **Is the section alignment right?** (§3)

The arithmetic being correct is not evidence the result is correct. Every number in §1 follows from the values in §2. If those values are wrong, the score is wrong no matter how cleanly it recomputes.

---

## 1. Arithmetic check (independently recomputed)

Each dimension is a weighted mean of per-attribute similarities, `score = Σ(weight × similarity) / Σ(weight)`. CC additionally mixes in a text-similarity term: `CC = 0.70 × attributes + 0.30 × semantic_cc`. NF is `1 − euclidean_distance / √3` over the (SHALL, MAY, MUST_NOT) ratio vectors.

| Dimension | Recomputed | Reported | Match |
|---|---|---|---|
| FE | 1.0000 | 1.0000 | OK |
| PS | 0.8000 | 0.8000 | OK |
| OS | 0.9750 | 0.9750 | OK |
| CC | 0.8529 | 0.8529 | OK |
| NF | 0.8993 | 0.8993 | OK |
| **MDCS** | **0.9202** | **0.9202** | **OK** |

Final step, in full:

```
MDCS = 0.35×1.0 + 0.25×0.8 + 0.20×0.975 + 0.10×0.8529 + 0.10×0.8993
     = 0.3500 + 0.2000 + 0.1950 + 0.0853 + 0.0899
     = 0.9202
mechanism_penalty = 1.0 (guard did not fire — neither 'EU' nor 'India' is in KNOWN_MECHANISMS)
```

---

## 2. Attribute values — the part that needs human review

**Important caveat on provenance.** The pipeline does not persist `doc1_attrs` / `doc2_attrs`; the SQLite cache stores only `mdcs_result` and `explanation`. The two answer columns below are therefore **reconstructed** from the similarity scores, which is exact for this run because of how the similarity functions are defined:

```
_bool_sim:  both True -> 1.0  |  both False -> 0.5  |  disagree -> 0.0
_num_sim:   both None -> 0.5  |  one None -> 0.25   |  equal -> 1.0
```

Every boolean in this run scored 1.0, and the only three 0.5 values are integer fields — so there is no ambiguity. Had any boolean scored 0.0, the individual values would not be recoverable. **To capture real values on future runs, persist the attribute dicts.**

Fill in the two `correct?` columns against the source documents in [`../../data/dp/`](../../data/dp/). The companion [`verification_worksheet.csv`](verification_worksheet.csv) has the same rows for marking up.

### FE — Functional Equivalence (dimension weight 0.35, score 1.0)

| Attribute | Question put to the model | GDPR | DPDP | sim | wt | contrib | GDPR correct? | DPDP correct? |
|---|---|---|---|---|---|---|---|---|
| `dispute_provider_type` | What type of body resolves the dispute? administrative_body = UDRP-style panel/arbitration, ... | same value | same value | 1.0 | 0.25 | 0.25 | | |
| `three_element_conjunctive_test` | Must ALL three elements be proven (confusingly similar + no legit interest + bad faith)? Tru... | True | True | 1.0 | 0.2 | 0.2 | | |
| `binding_on_registrar` | Is the registrar contractually required to implement the panel's decision? | True | True | 1.0 | 0.1 | 0.1 | | |
| `mandatory_submission_for_registrant` | By registering the domain, did the registrant agree to mandatory dispute submission? | True | True | 1.0 | 0.1 | 0.1 | | |
| `complainant_must_have_trademark` | Must the complainant hold a registered trademark or service mark to file? | True | True | 1.0 | 0.1 | 0.1 | | |
| `panel_decides` | Is the decision made by a panel or arbitrator (not a court judge)? | True | True | 1.0 | 0.1 | 0.1 | | |
| `arbitration_rules_apply` | Does the policy explicitly apply arbitration or administrative panel rules? | True | True | 1.0 | 0.1 | 0.1 | | |
| `scope_ccTLD_only` | Does the policy cover ONLY a specific country-code TLD (ccTLD) — not all domains? | True | True | 1.0 | 0.05 | 0.05 | | |

### PS — Procedural Similarity (dimension weight 0.25, score 0.8)

| Attribute | Question put to the model | GDPR | DPDP | sim | wt | contrib | GDPR correct? | DPDP correct? |
|---|---|---|---|---|---|---|---|---|
| `response_deadline_days` | How many calendar days does the respondent have to file a response after receiving the compl... | None | None | 0.5 | 0.2 | 0.1 | | |
| `panel_decision_days` | How many calendar days does the panel have to issue its decision after appointment? Return t... | None | None | 0.5 | 0.2 | 0.1 | | |
| `single_member_panel_available` | Can a single-member panel (one arbitrator/panelist) be appointed? | True | True | 1.0 | 0.15 | 0.15 | | |
| `three_member_panel_available` | Can a three-member panel (three arbitrators/panelists) be appointed? | True | True | 1.0 | 0.15 | 0.15 | | |
| `complainant_can_select_size` | Can the complainant choose between a 1-member and 3-member panel? | True | True | 1.0 | 0.1 | 0.1 | | |
| `respondent_can_select_size` | Can the respondent upgrade to a 3-member panel even if complainant chose 1-member? | True | True | 1.0 | 0.1 | 0.1 | | |
| `filing_method_online` | Is online or electronic filing of the complaint supported or required? | True | True | 1.0 | 0.05 | 0.05 | | |
| `registrar_lockdown_during_proceeding` | Is the registrar required to lock (freeze) the domain registration during the pendency of th... | True | True | 1.0 | 0.05 | 0.05 | | |

### OS — Outcome Similarity (dimension weight 0.2, score 0.975)

| Attribute | Question put to the model | GDPR | DPDP | sim | wt | contrib | GDPR correct? | DPDP correct? |
|---|---|---|---|---|---|---|---|---|
| `remedy_transfer` | Is transfer of the domain name to the complainant an available remedy? | True | True | 1.0 | 0.25 | 0.25 | | |
| `remedy_cancellation` | Is cancellation of the domain name registration an available remedy? | True | True | 1.0 | 0.25 | 0.25 | | |
| `court_appeal_available` | Can either party challenge the panel decision in a court of law? | True | True | 1.0 | 0.2 | 0.2 | | |
| `mutual_jurisdiction_clause` | Is there a mutual jurisdiction clause requiring the complainant to submit to the same court ... | True | True | 1.0 | 0.1 | 0.1 | | |
| `remedy_financial_penalty` | Can the panel award financial damages, fines, or monetary penalties? | True | True | 1.0 | 0.05 | 0.05 | | |
| `remedy_costs_awarded` | Can the panel order one party to pay the other's costs or fees? | True | True | 1.0 | 0.05 | 0.05 | | |
| `default_decision_if_no_response` | If the respondent fails to respond, can the panel still decide (default proceedings)? | True | True | 1.0 | 0.05 | 0.05 | | |
| `implementation_waiting_period_days` | How many calendar days after the decision must the registrar wait before implementing it (to... | None | None | 0.5 | 0.05 | 0.025 | | |

### CC — Conceptual Coverage (dimension weight 0.1, score 0.8529)

| Attribute | Question put to the model | GDPR | DPDP | sim | wt | contrib | GDPR correct? | DPDP correct? |
|---|---|---|---|---|---|---|---|---|
| `bad_faith_factors_enumerated` | Does the policy list specific factors or circumstances that constitute bad faith? | True | True | 1.0 | 0.25 | 0.25 | | |
| `legitimate_interest_defenses_listed` | Does the policy list specific defenses the respondent can use to show legitimate interest? | True | True | 1.0 | 0.25 | 0.25 | | |
| `bona_fide_offering_defense` | Is a bona fide offering of goods/services before notice of the dispute an explicit legitimat... | True | True | 1.0 | 0.15 | 0.15 | | |
| `commonly_known_by_name_defense` | Is being commonly known by the domain name an explicit legitimate interest defense? | True | True | 1.0 | 0.15 | 0.15 | | |
| `noncommercial_fair_use_defense` | Is non-commercial or fair use an explicit legitimate interest defense? | True | True | 1.0 | 0.1 | 0.1 | | |
| `reverse_domain_hijacking_provision` | Does the policy mention or define reverse domain name hijacking (abuse of proceedings)? | True | True | 1.0 | 0.05 | 0.05 | | |
| `abuse_of_process_provision` | Is there any provision allowing sanctions or findings against a party for filing a complaint... | True | True | 1.0 | 0.05 | 0.05 | | |

CC also includes `semantic_cc` = 0.5098 = (coverage_ratio 0.3636 + direct_mean_score 0.656) / 2, weighted 0.30. Attribute component (`attr_cc`) = 1.0.

### NF — Normative Force (weight 0.10, score 0.8993)

No attributes. Regex counts of modal verbs on the **pre-translation** text, as sentence ratios. Directly checkable by counting occurrences in the source files.

| Vector component | GDPR | DPDP |
|---|---|---|
| SHALL ratio | 0.313 | 0.1429 |
| MAY ratio | 0.0921 | 0.1266 |
| MUST_NOT ratio | 0.036 | 0.0193 |

`euclidean_distance` = 0.1744 → NF = 1 − 0.1744/√3 = 0.8993

---

## 3. Section alignment check

| Metric | Value | Meaning |
|---|---|---|
| `matched` | 4 | labels aligned across both documents |
| `unmatched_a` | 1 | present in GDPR only |
| `unmatched_b` | 2 | present in DPDP only |
| `coverage_ratio` | 0.3636 | 4 of 11 canonical labels |
| `direct_mean_score` | 0.656 | mean LaBSE cosine over aligned pairs |
| `wang_cosine` | 0.656 | the surface-similarity baseline |
| `FPR` | 0.0 | `max(0, wang_cosine − MDCS)` |

Worth checking by hand: GDPR's `evidence_requirements` section span is **70,837 chars — 33% of the whole regulation**. GDPR has no evidence-requirements provision. Confirm whether any of the four aligned labels corresponds to a real structural counterpart, or whether they are regex artifacts over large spans.

Note also that `FPR = 0.000` here not because the result is sound but because MDCS (0.9202) **exceeds** wang_cosine (0.656); `max(0, ...)` clamps the negative difference to zero. The false-positive check only detects the opposite error.

---

## 4. Extracted but never scored (13 of 44)

These are extracted by the LLM on every run and appear in no dimension weight map, so they contribute nothing to MDCS. Listed for completeness — there is nothing to verify here, but note that the three UDRP conjunctive elements are in this list. They influence the score only indirectly, via the post-processing rule that forces `three_element_conjunctive_test = True` when all three are True.

- `bad_faith_factor_count` (int_or_null)
- `complainant_can_be_natural_person` (bool)
- `complaint_to_decision_days` (int_or_null)
- `decision_published_publicly` (bool)
- `mediator_available` (bool)
- `multilingual_proceedings_supported` (bool)
- `panel_nationality_restrictions` (bool)
- `panelist_conflict_of_interest_rules` (bool)
- `panelist_qualifications_specified` (bool)
- `provider_assigns_if_no_selection` (bool)
- `requires_bad_faith` (bool)
- `requires_identical_or_confusingly_similar` (bool)
- `requires_no_legitimate_interest` (bool)

---

## 5. How to use this

1. Work through §2 marking each `correct?` cell against the source documents. A `No` on a row scoring 1.0 means the pipeline credited agreement on a provision that is not there.
2. Count the rows you marked `No` and sum their `contrib` values — that is the portion of each dimension built on incorrect extractions.
3. Spot-check §3 to decide whether the four aligned sections are genuine counterparts.
4. §1 needs no review; it is included so the arithmetic can be ruled out as the source of any disagreement.


# Attribute recovery — do induced dimensions rediscover the 44 hand-written attributes?

**16/44 attributes recovered (36%)** from 162 induced dimensions at similarity ≥ 0.55.

## By MALDCA dimension cluster

| Cluster | Recovered | Total |
|---|---|---|
| A | 3 | 12 |
| B | 2 | 8 |
| C | 5 | 9 |
| D | 3 | 8 |
| E | 3 | 7 |

## Per-attribute best match

| Attribute | Recovered | Sim | Induced dimension | Docs |
|---|---|---|---|---|
| `three_member_panel_available` | ✓ | 0.71 | Panel Appointment | 5 |
| `complainant_can_select_size` | ✓ | 0.66 | Panel Composition Selection | 6 |
| `respondent_can_select_size` | ✓ | 0.65 | Panel Composition Selection | 6 |
| `single_member_panel_available` | ✓ | 0.63 | Panel Composition Selection | 6 |
| `multilingual_proceedings_supported` | ✓ | 0.62 | Language Translation Requirements | 3 |
| `commonly_known_by_name_defense` | ✓ | 0.61 | Domain Name Scope Definition | 13 |
| `remedy_cancellation` | ✓ | 0.61 | Domain Name Registration Alteration | 17 |
| `implementation_waiting_period_days` | ✓ | 0.59 | Extension of Filing Deadlines | 8 |
| `dispute_provider_type` | ✓ | 0.58 | Dispute Resolution Methods | 5 |
| `panel_decides` | ✓ | 0.58 | Panel Composition Selection | 6 |
| `response_deadline_days` | ✓ | 0.57 | Timeframe for Response | 6 |
| `abuse_of_process_provision` | ✓ | 0.57 | Proceedings Termination or Suspension | 8 |
| `complaint_to_decision_days` | ✓ | 0.56 | Extension of Filing Deadlines | 8 |
| `mutual_jurisdiction_clause` | ✓ | 0.56 | Dispute Consolidation Procedure | 3 |
| `provider_assigns_if_no_selection` | ✓ | 0.55 | Panel Composition Selection | 6 |
| `complainant_must_have_trademark` | ✓ | 0.55 | Party Representation | 6 |
| `decision_published_publicly` | · | 0.55 | Publication of Decisions | 5 |
| `panel_decision_days` | · | 0.54 | Timeframe for Response | 6 |
| `remedy_transfer` | · | 0.53 | Domain Name Registration Management | 17 |
| `three_element_conjunctive_test` | · | 0.53 | Burden of Proof Requirements | 4 |
| `default_decision_if_no_response` | · | 0.53 | Decision Making Process | 18 |
| `bad_faith_factor_count` | · | 0.53 | Defect or Invalidity Criteria | 3 |
| `filing_method_online` | · | 0.52 | Formal Requirements for Documents | 4 |
| `complainant_can_be_natural_person` | · | 0.52 | Party Representation | 6 |
| `court_appeal_available` | · | 0.52 | Liability and Decision Notification | 6 |
| `reverse_domain_hijacking_provision` | · | 0.51 | Domain Name Legitimacy Assessment | 11 |
| `mandatory_submission_for_registrant` | · | 0.51 | Response Submission Requirements | 10 |
| `binding_on_registrar` | · | 0.51 | Implementation of Panel Decisions | 9 |
| `remedy_costs_awarded` | · | 0.51 | Fee Refunds and Additional Charges | 4 |
| `bad_faith_factors_enumerated` | · | 0.50 | Defect or Invalidity Criteria | 3 |
| `scope_ccTLD_only` | · | 0.50 | Domain Name Scope Definition | 13 |
| `arbitration_rules_apply` | · | 0.49 | Compliance with Policy and Rules | 5 |
| `registrar_lockdown_during_proceeding` | · | 0.49 | DRS Proceeding Management | 3 |
| `bona_fide_offering_defense` | · | 0.47 | Appeal Information Requirements | 3 |
| `remedy_financial_penalty` | · | 0.47 | Proceeding Management | 4 |
| `requires_no_legitimate_interest` | · | 0.46 | Domain Name Legitimacy Assessment | 11 |
| `panelist_qualifications_specified` | · | 0.46 | Defect or Invalidity Criteria | 3 |
| `noncommercial_fair_use_defense` | · | 0.46 | Third Party Rights Protection | 3 |
| `requires_identical_or_confusingly_similar` | · | 0.46 | Party Representation | 6 |
| `legitimate_interest_defenses_listed` | · | 0.46 | Appeal Information Requirements | 3 |
| `mediator_available` | · | 0.46 | Dispute Resolution Methods | 5 |
| `requires_bad_faith` | · | 0.44 | Bad Faith Complaint Declaration | 3 |
| `panelist_conflict_of_interest_rules` | · | 0.43 | Impartiality and Independence Requirements | 5 |
| `panel_nationality_restrictions` | · | 0.37 | Third Party Rights Protection | 3 |

## Induced dimensions with no hand-written counterpart

151 dimensions matched no attribute. These are candidate comparison dimensions the hand-built codebook missed — the corpus chose them, not the author's priors.

| Dimension | Docs | Discrim. | Closest attribute sim |
|---|---|---|---|
| Policy Modification Authority | 15 | 0.99 | 0.41 |
| Complaint Handling Process | 12 | 0.99 | 0.46 |
| Party Notification Procedures | 11 | 0.97 | 0.39 |
| Domain Name Legitimacy Assessment | 11 | 0.97 | 0.56 |
| Complaint Resolution Outcomes | 11 | 0.97 | 0.47 |
| Domain Name Registration Management | 17 | 0.93 | 0.53 |
| Response Submission Requirements | 10 | 0.93 | 0.51 |
| Registration Intent Evaluation | 10 | 0.93 | 0.53 |
| Notification Obligations | 10 | 0.93 | 0.46 |
| Deemed Action Provisions | 10 | 0.93 | 0.36 |
| Existence of Events | 18 | 0.89 | 0.27 |
| Decision Making Process | 18 | 0.89 | 0.53 |
| Implementation of Panel Decisions | 9 | 0.89 | 0.51 |
| Proceeding Administration | 9 | 0.89 | 0.48 |
| Impartiality and Effectiveness | 9 | 0.89 | 0.39 |
| Party Document Submission | 9 | 0.89 | 0.43 |
| Timeframe Compliance | 9 | 0.89 | 0.49 |
| Dispute Resolution | 9 | 0.89 | 0.55 |
| Submission Format | 9 | 0.89 | 0.49 |
| Document Transmission | 9 | 0.89 | 0.38 |
| _131 more_ | | | |

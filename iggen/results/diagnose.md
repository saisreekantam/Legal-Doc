# Where are the missing matches?

20 same-mechanism pairs · 992 dimensions present in one document but not the other.

For each, the nearest statement in the OTHER document was located by function-phrase similarity, to ask whether that document performs the same institutional work under a different cluster.

| Diagnosis | Count | Share | Meaning |
|---|---|---|---|
| **clustering failure** (≥ 0.75) | 11 | 1% | the other document DOES perform this function; over-fragmentation hid it |
| borderline (0.55–0.75) | 542 | 55% | needs human adjudication |
| absent or extraction miss (< 0.55) | 439 | 44% | either genuine institutional absence (a real signal) or a coder miss |

## Per-pair breakdown

| Pair | dims A | dims B | shared | clustering | borderline | absent/extract |
|---|---|---|---|---|---|---|
| italy_itdrp × usa_usdrp | 37 | 80 | 19 | 5 | 45 | 29 |
| Taiwan_Domain_Name_Dispute_Resolution_Policy_EN × sl | 59 | 34 | 16 | 0 | 44 | 17 |
| 2016_01_audrp_29sept2022 × turkey_iaaucm | 75 | 31 | 15 | 1 | 45 | 30 |
| Dispute_Resolution_Regulations_for_nl_Domain_Names × | 47 | 48 | 14 | 0 | 46 | 21 |
| turkey_iaaucm × usa_usdrp | 31 | 80 | 13 | 2 | 48 | 35 |
| Taiwan_Domain_Name_Dispute_Resolution_Policy_EN × cd | 59 | 22 | 12 | 0 | 31 | 26 |
| estonia_eerdr × iceland_isdrp | 42 | 23 | 11 | 0 | 27 | 16 |
| UDRP_Policy_ICANN_2024 × uae_aedrp | 22 | 16 | 10 | 0 | 13 | 5 |
| cdrppolicy_en × saudi_sdrp | 22 | 20 | 9 | 0 | 10 | 14 |
| serbia_rs_pravilnik × slovenia_sidrp | 27 | 34 | 8 | 1 | 33 | 11 |
| cdrppolicy_en × india_indrp | 22 | 13 | 7 | 0 | 6 | 15 |
| cdrppolicy_en × isleoeman_iomdrp | 22 | 48 | 7 | 0 | 27 | 29 |
| Dispute_Resolution_Regulations_for_nl_Domain_Names × | 47 | 20 | 7 | 0 | 21 | 32 |
| slovenia_sidrp × switzerland_chdrp | 34 | 27 | 6 | 0 | 34 | 15 |
| southafrica_zadna_adr_ocr × uae_aedrp | 61 | 16 | 5 | 0 | 28 | 39 |
| hongkong_hkdrp_policy × serbia_rs_pravilnik | 17 | 27 | 4 | 0 | 20 | 16 |
| india_indrp × italy_itdrp | 13 | 37 | 4 | 2 | 11 | 29 |
| saudi_sdrp × switzerland_chdrp | 20 | 27 | 4 | 0 | 18 | 21 |
| slovenia_sidrp × uae_aedrp | 34 | 16 | 2 | 0 | 25 | 21 |
| Dispute_Resolution_Policy_WIPO_1 × iceland_isdrp | 7 | 23 | 1 | 0 | 10 | 18 |

## Clustering failures — same function, different cluster

These are pure engineering loss. Fixing them needs no domain knowledge.

| Dimension (in one doc) | Nearest function in the other doc | Sim |
|---|---|---|
| Evidence Requirements | the following evidence | 0.76 |
| Proceedings Termination or Suspension | terminate the administrative proceeding | 0.81 |
| Domain Name Scope Definition | obtain the re-assignment of a domain name | 0.76 |
| Panellist Appointment Procedures | appoint its arbitrator from the names on the list of arbitrators of | 0.76 |
| Domain Name Scope Definition | obtain the re-assignment of a domain name | 0.76 |
| Response Submission Requirements | submit its answer | 0.78 |
| Response Delivery Procedures | notify the Complainant and Respondent | 0.82 |
| Existence of Events | be submitted | 0.79 |
| Proceedings Termination or Suspension | terminate the administrative proceeding | 0.81 |
| Party Representation | bilgilendirmek şikâyetçiyi veya şikâyet edileni | 0.78 |
| Existence of Events | be submitted | 0.79 |

## Borderline — needs adjudication

| Dimension (in one doc) | Nearest function in the other doc | Sim |
|---|---|---|
| Dispute Resolution Options | decide on the requested remedy | 0.59 |
| Notification Obligations | send the Registrar | 0.74 |
| Document Transmission | be awarded | 0.67 |
| Dispute Resolution | enforce a decision a decision | 0.59 |
| Submission of Evidence and Documents | further statements or documents from the Parties | 0.66 |
| Proceeding Administration | the Administrative Proceeding | 0.67 |
| Domain Name Legitimacy Assessment | use the domain name | 0.63 |
| Domain Name Registration Management | demonstrating that the Registrant has a legitimate interest in a domain name | 0.65 |
| Decision Basis Criteria | submit statements and documents provided by the actual user | 0.58 |
| Dispute Resolution Policy Compliance | the domain-name holder about the filed complaint | 0.63 |
| Party Representation | by you and the Complainant | 0.61 |
| Conditional Language | give them | 0.66 |
| Stakeholder Notification | the response to the Complainant and the Designated Official the response | 0.58 |
| Panelist Appointment | appoint (indicate the name of the chosen arbitrator) | 0.63 |

## Absent or extraction miss — READ THE TEXT

Automatic methods cannot separate genuine absence from a coder miss. Inspect these against the other document's raw text.

| Dimension (in one doc) | Nearest function in the other doc | Sim |
|---|---|---|
| Submission of Evidence and Documents | all parties involved of the decision issued by CST | 0.42 |
| Inference Drawing Authority | makes its decision | 0.51 |
| Communication to Parties | transmit the full text of the decision to both parties and the Registry | 0.52 |
| Information Publication Location | with any of the approved Providers listed on auDA's website | 0.45 |
| Formal Document Requirements | succeed | 0.44 |
| Evidence Evaluation Authority | that each of these three elements are present | 0.41 |
| Language Translation Requirements | to take any steps to verify the validity of the communication or document the communication or document | 0.53 |
| Extension of Filing Deadlines | submitting a dispute a judicial or administrative proceeding, arbitration, mediat | 0.46 |
| Settlement Facilitation | petition to consolidate the disputes | 0.53 |
| Deemed Action Provisions | render its decision | 0.53 |
| Evidence Evaluation Authority | be wholly responsible for the accuracy of the decision, the corrigendum, and any r | 0.52 |
| Service Provider Reference | zu kooperieren mit der Registerbetreiberin | 0.50 |
| Complaint Delivery Methods | submitting a dispute a judicial or administrative proceeding, arbitration, mediat | 0.45 |
| Bad Faith Complaint Declaration | the formal content of the complaint request | 0.48 |

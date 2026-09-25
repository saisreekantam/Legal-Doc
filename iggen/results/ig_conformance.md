# IG 2.0 conformance

Checked against the specification, not against another run. Cross-corpus agreement on defect rates shows the coder is consistent; only conformance to the grammar can show it is correct.

Checks 1–4 are decidable with no judgment; a failure is a hard violation of the coding scheme. Checks 5–6 are heuristics and are excluded from the violation rate.

| Check | NDRP | DataProtection |
|---|---|---|
| **hard violation (any of 1–4)** | 54.7% | 56.2% |
| 1. non-verbatim span | 22.4% | 16.4% |
| 2. missing necessary component | 7.9% | 8.2% |
| 3. deontic not an operator | 35.6% | 34.2% |
| 4. duplicate spans across slots | 3.8% | 15.1% |
| _5. aim not verb-initial (heuristic)_ | 14.1% | 8.2% |
| _6. actor is a process/instrument (heuristic)_ | 5.0% | 23.3% |

- **NDRP**: 2339 institutional of 2742 statements. Most common: [('deontic not an operator', 833), ('non-verbatim', 525), ('missing necessary', 184), ('duplicate spans', 89)]
- **DataProtection**: 73 institutional of 124 statements. Most common: [('deontic not an operator', 25), ('non-verbatim', 12), ('duplicate spans', 11), ('missing necessary', 6)]

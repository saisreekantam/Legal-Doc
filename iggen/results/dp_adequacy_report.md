# iggen — EU adequacy from induced institutional structure

_12 documents · label=adequacy · 5 positive / 6 negative / 1 unlabelled · reference=eu_gdpr_

2372 institutional statements from 1967 provisions · 33 induced dimensions · 4218s

Comparison dimensions were **induced from this corpus**. No domain schema, no attribute list, no hand-written vocabulary.

## Conformity to the reference — primary result

Reference-anchored conformity is reported first because it is the quantity that survived held-out testing on the NDRP corpus; symmetric convergence did not.

| Metric | In-sample | **Held out (LODO)** |
|---|---|---|
| AUC | 0.733 | **0.400** |
| mean, label=1 | 0.263 | 0.359 |
| mean, label=0 | 0.198 | 0.402 |
| separation | +0.066 | -0.043 |

### Per-document conformity (held out where available)

| Document | label | conformity | dims implemented |
|---|---|---|---|
| Switzerland — Federal Act on Data Protection | 1 | **0.433** | 16/25 |
| India — Digital Personal Data Protection Act | 0 | **0.572** | 11/25 |
| Canada — PIPEDA | 1 | **0.474** | 9/25 |
| Uruguay — Ley 18.331 de Protección de Datos  | 1 | **0.294** | 14/25 |
| Saudi Arabia — Personal Data Protection Law | 0 | **0.431** | 9/25 |
| Turkey — Law on Protection of Personal Data  | 0 | **0.517** | 11/25 |
| Argentina — Ley 25.326 de Protección de los  | 1 | **0.187** | 10/25 |
| Japan — Act on the Protection of Personal In | 1 | **0.409** | 8/25 |
| Philippines — Data Privacy Act of 2012 | 0 | **0.305** | 6/25 |
| China — Personal Information Protection Law | 0 | **0.351** | 5/25 |
| Brazil — Lei Geral de Proteção de Dados 13.7 | 0 | **0.238** | 3/25 |

## Symmetric convergence — secondary

| Metric | Value |
|---|---|
| AUC (same-label detection) | 0.522 |
| mean same-label | 0.165 |
| mean different-label | 0.129 |
| separation | +0.036 |
| pairs scored | 55 |

> **Underpowered.** Below the ~15-document floor where cluster discriminativeness becomes meaningful. Treat as a pilot; confidence intervals are wide and single AUC figures should not be quoted without them.

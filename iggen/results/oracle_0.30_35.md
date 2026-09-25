# Oracle relevance — what are the 44 attributes buying?

Same 35 induced dimensions and the same document profiles throughout. **Only the per-dimension weights change.** The attributes supply relevance only; they never touch how dimensions were induced or how documents were profiled.

| Weighting | pairs | AUC | Δsep | conformity AUC |
|---|---|---|---|---|
| uniform (current iggen) | 325 | **0.853** | +0.120 | 0.960 |
| schema oracle (44 attribute texts) | 325 | **0.845** | +0.128 | 0.960 |
| fitted oracle, IN-SAMPLE (ceiling) | 325 | **0.906** | +0.222 | 0.960 |
| fitted oracle, LODO weights | 650 | **0.885** | — | — |

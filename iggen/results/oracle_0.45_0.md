# Oracle relevance — what are the 44 attributes buying?

Same 162 induced dimensions and the same document profiles throughout. **Only the per-dimension weights change.** The attributes supply relevance only; they never touch how dimensions were induced or how documents were profiled.

| Weighting | pairs | AUC | Δsep | conformity AUC |
|---|---|---|---|---|
| uniform (current iggen) | 325 | **0.812** | +0.055 | 0.890 |
| schema oracle (44 attribute texts) | 325 | **0.804** | +0.057 | 0.870 |
| fitted oracle, IN-SAMPLE (ceiling) | 325 | **0.904** | +0.121 | 0.980 |
| fitted oracle, LODO weights | 650 | **0.864** | — | — |

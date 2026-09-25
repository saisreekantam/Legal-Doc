# Clustering-threshold sweep

`threshold` is cosine DISTANCE: a lower value demands more similarity before two statements are treated as the same institutional function.

| Dist | Raw clusters | Kept dims | Mean dims/doc | Docs w/ 0 | AUC | mean same | mean cross | Δsep |
|---|---|---|---|---|---|---|---|---|
| 0.25 | 1654 | 60 | 8.1 | 5 | **0.681** | 0.041 | 0.002 | +0.039 |
| 0.35 | 1226 | 102 | 15.6 | 3 | **0.778** | 0.056 | 0.007 | +0.049 |
| 0.45 | 747 | 152 | 25.7 | 1 | **0.770** | 0.069 | 0.022 | +0.047 |
| 0.55 | 378 | 151 | 30.6 | 0 | **0.763** | 0.096 | 0.044 | +0.051 |
| 0.65 | 139 | 75 | 22.0 | 0 | **0.765** | 0.167 | 0.092 | +0.075 |
| 0.75 | 38 | 27 | 9.3 | 0 | **0.808** | 0.208 | 0.091 | +0.117 |
| 0.85 | 3 | 1 | 0.1 | 24 | **0.507** | 0.006 | 0.000 | +0.006 |

## Conformity to the reference, by mechanism

| Dist | admin | arbitration | judicial | AUC (admin vs rest) |
|---|---|---|---|---|
| 0.25 | 0.139 | 0.000 | 0.000 | 0.800 |
| 0.35 | 0.151 | 0.000 | 0.013 | 0.730 |
| 0.45 | 0.173 | 0.000 | 0.022 | 0.820 |
| 0.55 | 0.224 | 0.017 | 0.067 | 0.900 |
| 0.65 | 0.307 | 0.227 | 0.095 | 0.910 |
| 0.75 | 0.376 | 0.360 | 0.040 | 0.910 |
| 0.85 | 0.000 | 0.000 | 0.000 | 0.500 |

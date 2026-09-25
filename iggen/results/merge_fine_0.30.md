# Tier 2 — second-stage merging over induced dimensions

Fine-grained induction first, then whole DIMENSIONS are merged — as opposed to reaching the same count by loosening the statement-level threshold, which Tier 1 §3 showed produces larger, looser, worse-separated clusters.

**The stopping criterion is coherence, not count.** Tier 1's error was treating fewer dimensions as intrinsically better.

| dims | mean size | intra-sim | separation | % sep<0 | dims/doc | mean doc freq | AUC | conf AUC |
|---|---|---|---|---|---|---|---|---|
| 108 | 5.93 | 0.811 | **+0.112** | 12% | 17.7 | 4.43 | **0.758** | 0.910 |
| 60 | 10.67 | 0.759 | **+0.143** | 25% | 14.04 | 6.32 | **0.792** | 0.900 |
| 50 | 12.8 | 0.757 | **+0.169** | 18% | 12.26 | 6.62 | **0.835** | 0.940 |
| 45 | 14.22 | 0.750 | **+0.172** | 20% | 11.37 | 6.82 | **0.831** | 0.920 |
| 40 | 16.0 | 0.736 | **+0.172** | 25% | 10.7 | 7.22 | **0.836** | 0.950 |
| 35 | 18.29 | 0.718 | **+0.165** | 29% | 9.89 | 7.63 | **0.853** | 0.960 |
| 30 | 21.33 | 0.689 | **+0.141** | 27% | 9.15 | 8.23 | **0.826** | 0.930 |
| 25 | 25.6 | 0.635 | **+0.091** | 36% | 8.63 | 9.32 | **0.834** | 0.950 |
| 20 | 32.0 | 0.601 | **+0.041** | 40% | 7.7 | 10.4 | **0.820** | 0.925 |

**Best AUC** at 35 dimensions (0.853, separation +0.165).
**Best coherence** at 45 dimensions (separation +0.172, AUC 0.831).

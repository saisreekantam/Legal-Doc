# Tier 2 — second-stage merging over induced dimensions

Fine-grained induction first, then whole DIMENSIONS are merged — as opposed to reaching the same count by loosening the statement-level threshold, which Tier 1 §3 showed produces larger, looser, worse-separated clusters.

**The stopping criterion is coherence, not count.** Tier 1's error was treating fewer dimensions as intrinsically better.

| dims | mean size | intra-sim | separation | % sep<0 | dims/doc | mean doc freq | AUC | conf AUC |
|---|---|---|---|---|---|---|---|---|
| 91 | 5.29 | 0.854 | **+0.146** | 10% | 14.11 | 4.19 | **0.686** | 0.780 |
| 60 | 8.02 | 0.824 | **+0.203** | 7% | 12.04 | 5.42 | **0.768** | 0.910 |
| 50 | 9.62 | 0.803 | **+0.199** | 14% | 10.96 | 5.92 | **0.751** | 0.870 |
| 45 | 10.69 | 0.799 | **+0.211** | 16% | 10.26 | 6.16 | **0.762** | 0.880 |
| 40 | 12.03 | 0.798 | **+0.235** | 15% | 9.37 | 6.33 | **0.788** | 0.920 |
| 35 | 13.74 | 0.788 | **+0.241** | 17% | 8.96 | 6.91 | **0.793** | 0.920 |
| 30 | 16.03 | 0.776 | **+0.235** | 23% | 8.19 | 7.37 | **0.804** | 0.910 |
| 25 | 19.24 | 0.748 | **+0.229** | 24% | 7.59 | 8.2 | **0.803** | 0.900 |
| 20 | 24.05 | 0.707 | **+0.193** | 25% | 6.67 | 9.0 | **0.756** | 0.880 |

**Best AUC** at 30 dimensions (0.804, separation +0.235).
**Best coherence** at 35 dimensions (separation +0.241, AUC 0.793).

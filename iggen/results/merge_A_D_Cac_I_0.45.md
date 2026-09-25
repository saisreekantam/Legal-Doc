# Tier 2 — second-stage merging over induced dimensions

Fine-grained induction first, then whole DIMENSIONS are merged — as opposed to reaching the same count by loosening the statement-level threshold, which Tier 1 §3 showed produces larger, looser, worse-separated clusters.

**The stopping criterion is coherence, not count.** Tier 1's error was treating fewer dimensions as intrinsically better.

| dims | mean size | intra-sim | separation | % sep<0 | dims/doc | mean doc freq | AUC | conf AUC |
|---|---|---|---|---|---|---|---|---|
| 157 | 7.0 | 0.665 | **-0.029** | 69% | 27.85 | 4.79 | **0.746** | 0.880 |
| 140 | 7.85 | 0.662 | **-0.023** | 64% | 26.26 | 5.06 | **0.755** | 0.900 |
| 120 | 9.16 | 0.657 | **-0.015** | 60% | 24.0 | 5.4 | **0.788** | 0.920 |
| 100 | 10.99 | 0.649 | **-0.015** | 55% | 22.04 | 5.95 | **0.792** | 0.940 |
| 90 | 12.21 | 0.643 | **-0.019** | 53% | 20.7 | 6.21 | **0.802** | 0.950 |
| 75 | 14.65 | 0.626 | **-0.038** | 60% | 19.44 | 7.0 | **0.779** | 0.960 |
| 60 | 18.32 | 0.614 | **-0.042** | 58% | 17.7 | 7.97 | **0.793** | 0.910 |
| 45 | 24.42 | 0.584 | **-0.063** | 62% | 14.96 | 8.98 | **0.766** | 0.920 |

**Best AUC** at 90 dimensions (0.802, separation -0.019).
**Best coherence** at 120 dimensions (separation -0.015, AUC 0.788).

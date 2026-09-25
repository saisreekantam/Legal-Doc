# Tier 2 — second-stage merging over induced dimensions

Fine-grained induction first, then whole DIMENSIONS are merged — as opposed to reaching the same count by loosening the statement-level threshold, which Tier 1 §3 showed produces larger, looser, worse-separated clusters.

**The stopping criterion is coherence, not count.** Tier 1's error was treating fewer dimensions as intrinsically better.

| dims | mean size | intra-sim | separation | % sep<0 | dims/doc | mean doc freq | AUC | conf AUC |
|---|---|---|---|---|---|---|---|---|
| 162 | 8.2 | 0.674 | **-0.011** | 60% | 31.3 | 5.22 | **0.812** | 0.890 |
| 130 | 10.22 | 0.670 | **+0.003** | 49% | 27.37 | 5.68 | **0.820** | 0.920 |
| 110 | 12.08 | 0.660 | **+0.001** | 47% | 26.0 | 6.38 | **0.817** | 0.870 |
| 90 | 14.77 | 0.643 | **-0.011** | 56% | 23.78 | 7.13 | **0.829** | 0.880 |
| 75 | 17.72 | 0.628 | **-0.021** | 57% | 22.15 | 7.97 | **0.826** | 0.870 |
| 64 | 17.5 | 0.619 | **-0.022** | 58% | 19.93 | 8.41 | **0.807** | 0.850 |
| 49 | 22.78 | 0.596 | **-0.042** | 63% | 16.85 | 9.29 | **0.788** | 0.860 |
| 39 | 28.62 | 0.581 | **-0.049** | 67% | 15.48 | 10.72 | **0.795** | 0.850 |
| 29 | 38.48 | 0.549 | **-0.074** | 69% | 12.85 | 11.97 | **0.794** | 0.850 |

**Best AUC** at 90 dimensions (0.829, separation -0.011).
**Best coherence** at 130 dimensions (separation +0.003, AUC 0.820).

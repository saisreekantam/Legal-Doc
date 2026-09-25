# Tier 2 — second-stage merging over induced dimensions

Fine-grained induction first, then whole DIMENSIONS are merged — as opposed to reaching the same count by loosening the statement-level threshold, which Tier 1 §3 showed produces larger, looser, worse-separated clusters.

**The stopping criterion is coherence, not count.** Tier 1's error was treating fewer dimensions as intrinsically better.

| dims | mean size | intra-sim | separation | % sep<0 | dims/doc | mean doc freq | AUC | conf AUC |
|---|---|---|---|---|---|---|---|---|
| 125 | 6.62 | 0.767 | **+0.077** | 28% | 22.26 | 4.81 | **0.775** | 0.930 |
| 125 | 6.62 | 0.767 | **+0.077** | 28% | 22.26 | 4.81 | **0.775** | 0.930 |
| 120 | 6.89 | 0.766 | **+0.080** | 28% | 21.96 | 4.94 | **0.783** | 0.950 |
| 100 | 8.27 | 0.757 | **+0.094** | 22% | 19.52 | 5.27 | **0.777** | 0.940 |
| 90 | 9.19 | 0.747 | **+0.096** | 24% | 18.89 | 5.67 | **0.786** | 0.940 |
| 75 | 11.03 | 0.735 | **+0.105** | 25% | 17.11 | 6.16 | **0.817** | 0.940 |
| 60 | 13.78 | 0.721 | **+0.114** | 28% | 14.93 | 6.72 | **0.825** | 0.960 |
| 45 | 18.38 | 0.697 | **+0.110** | 33% | 13.19 | 7.91 | **0.853** | 0.960 |

**Best AUC** at 45 dimensions (0.853, separation +0.110).
**Best coherence** at 60 dimensions (separation +0.114, AUC 0.825).

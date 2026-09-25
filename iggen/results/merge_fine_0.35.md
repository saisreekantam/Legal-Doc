# Tier 2 — second-stage merging over induced dimensions

Fine-grained induction first, then whole DIMENSIONS are merged — as opposed to reaching the same count by loosening the statement-level threshold, which Tier 1 §3 showed produces larger, looser, worse-separated clusters.

**The stopping criterion is coherence, not count.** Tier 1's error was treating fewer dimensions as intrinsically better.

| dims | mean size | intra-sim | separation | % sep<0 | dims/doc | mean doc freq | AUC | conf AUC |
|---|---|---|---|---|---|---|---|---|
| 125 | 6.62 | 0.767 | **+0.077** | 28% | 22.26 | 4.81 | **0.775** | 0.930 |
| 60 | 13.78 | 0.721 | **+0.114** | 28% | 14.93 | 6.72 | **0.825** | 0.960 |
| 50 | 16.54 | 0.705 | **+0.107** | 34% | 14.11 | 7.62 | **0.832** | 0.960 |
| 45 | 18.38 | 0.697 | **+0.110** | 33% | 13.19 | 7.91 | **0.853** | 0.960 |
| 40 | 20.68 | 0.682 | **+0.100** | 40% | 12.59 | 8.5 | **0.846** | 0.960 |
| 35 | 23.63 | 0.674 | **+0.104** | 40% | 11.59 | 8.94 | **0.842** | 0.960 |
| 30 | 27.57 | 0.635 | **+0.058** | 47% | 11.07 | 9.97 | **0.843** | 0.960 |
| 25 | 33.08 | 0.596 | **+0.019** | 48% | 10.37 | 11.2 | **0.847** | 0.960 |
| 20 | 41.35 | 0.550 | **-0.051** | 65% | 9.44 | 12.75 | **0.833** | 0.960 |

**Best AUC** at 45 dimensions (0.853, separation +0.110).
**Best coherence** at 60 dimensions (separation +0.114, AUC 0.825).

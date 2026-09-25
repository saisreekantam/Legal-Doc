# Experiment 1 — clustering-key composition

Fixed protocol across every cell: same corpus, same cached IG codings, same embedding model, same clustering procedure, same threshold grid, same evaluation pairs, same scoring function. **Only the clustering key changes.**

Component reliability from the annotation pilot: **D 0.92 · Cac 0.88 · A 0.82 ≫ Bdir 0.42 · I 0.32**.

## AUC across the full threshold grid (union / absence-aware scoring)

Reported against every threshold, not best-of, so no per-key tuning can leak in.

| Key | d=0.25 | d=0.35 | d=0.45 | d=0.55 | d=0.65 | best |
|---|---|---|---|---|---|---|
| `I+Bdir` | 0.686 | 0.775 | 0.812 | 0.794 | 0.771 | **0.812** |
| `A+I+Bdir` | 0.679 | 0.769 | 0.771 | 0.789 | 0.796 | **0.796** |
| `I+Bdir+Cac` | 0.642 | 0.685 | 0.753 | 0.811 | 0.743 | **0.811** |
| `A+I+Cac` | 0.639 | 0.660 | 0.705 | 0.802 | 0.813 | **0.813** |
| `Cac` | 0.659 | 0.723 | 0.744 | 0.747 | 0.787 | **0.787** |
| `D+I+Bdir` | 0.766 | 0.766 | 0.781 | 0.821 | 0.822 | **0.822** |
| `A+D+Cac` | 0.632 | 0.666 | 0.744 | 0.806 | 0.788 | **0.806** |
| `A+D+Cac+I` | 0.641 | 0.681 | 0.746 | 0.782 | 0.835 | **0.835** |

## Induced-structure quality at the common threshold (d = 0.45)

A key reaching comparable AUC with FEWER, more-shared dimensions is discovering reusable institutional functions rather than merely producing a better pairwise score.

| Key | usable stmts | raw clusters | dims | dims/doc | cross-doc frac | mean doc freq | docs w/ 0 | AUC | conf AUC |
|---|---|---|---|---|---|---|---|---|---|
| `I+Bdir` | 2224 | 649 | 162 | 31.3 | 1.00 | 5.22 | 1 | **0.812** | 0.890 |
| `A+I+Bdir` | 2284 | 756 | 153 | 25.89 | 1.00 | 4.57 | 2 | **0.771** | 0.805 |
| `I+Bdir+Cac` | 2280 | 782 | 168 | 30.19 | 1.00 | 4.85 | 0 | **0.753** | 0.795 |
| `A+I+Cac` | 2307 | 809 | 150 | 25.52 | 1.00 | 4.59 | 1 | **0.705** | 0.915 |
| `Cac` | 1150 | 318 | 86 | 18.0 | 1.00 | 5.65 | 2 | **0.744** | 0.785 |
| `D+I+Bdir` | 2281 | 622 | 181 | 35.81 | 1.00 | 5.34 | 0 | **0.781** | 0.830 |
| `A+D+Cac` | 2302 | 668 | 140 | 26.11 | 1.00 | 5.04 | 1 | **0.744** | 0.940 |
| `A+D+Cac+I` | 2307 | 747 | 157 | 27.85 | 1.00 | 4.79 | 1 | **0.746** | 0.880 |

## Shared-absence ablation, per key (d = 0.45)

`union` excludes shared absence; `fixed-slot` credits it, which is structurally what MDCS does. If better representations keep positive separation under union but collapse under fixed-slot, then representation construction and absence-aware comparison are complementary requirements rather than substitutes.

| Key | AUC union | Δsep union | AUC fixed-slot | Δsep fixed-slot |
|---|---|---|---|---|
| `I+Bdir` | **0.812** | +0.055 | 0.332 | -0.071 |
| `A+I+Bdir` | **0.771** | +0.047 | 0.290 | -0.089 |
| `I+Bdir+Cac` | **0.753** | +0.041 | 0.292 | -0.086 |
| `A+I+Cac` | **0.705** | +0.036 | 0.272 | -0.091 |
| `Cac` | **0.744** | +0.048 | 0.304 | -0.085 |
| `D+I+Bdir` | **0.781** | +0.053 | 0.312 | -0.070 |
| `A+D+Cac` | **0.744** | +0.043 | 0.298 | -0.088 |
| `A+D+Cac+I` | **0.746** | +0.047 | 0.289 | -0.092 |

"""
Paper 2 — Baseline Comparison & Claim Validation
Compares MALDCA against:
  B1: LaBSE cosine similarity (wang_cosine field — already computed)
  B2: BM25 Jaccard overlap (keyword-level)
  B3: Unweighted dimension average (ablation: no mechanism guard)
  B4: MDCS without mechanism guard (ablation)

Validates:
  - FPR reduction claim (34% → X%)
  - Precision/Recall of FPR detection vs ground truth mechanism labels
  - Correlation structure between baselines and MALDCA
  - ERGM-proxy: network density improvement
"""
import json, sys, math, re
from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from scipy import stats

DATA = Path("/tmp/v28_final_results.json")
OUT  = Path("/Users/sreekantamsaivenkat/Desktop/udrp-ndrp-analysis/analysis")
sys.path.insert(0, "/Users/sreekantamsaivenkat/Desktop/udrp-ndrp-analysis/maldca")
from config import KNOWN_MECHANISMS, MDCS_WEIGHTS

with open(DATA) as f:
    pairs = json.load(f)

DIMS = ["fe","ps","os","cc","nf"]
DIM_LONG = {"fe":"functional_equivalence","ps":"procedural_similarity",
            "os":"outcome_similarity","cc":"conceptual_coverage","nf":"normative_force"}

# ── Ground truth: cross-mechanism = structural mismatch ──────────────
# A pair is a "true structural mismatch" if mechanisms differ
def is_structural_mismatch(c1, c2):
    return KNOWN_MECHANISMS.get(c1,"?") != KNOWN_MECHANISMS.get(c2,"?")

# ── B1: LaBSE cosine (wang_cosine from results) ───────────────────────
# ── B3: Unweighted dim average (no guard) ────────────────────────────
# ── B4: MDCS without mechanism guard ─────────────────────────────────

records = []
for p in pairs:
    c1, c2 = p["country1"], p["country2"]
    d = p["mdcs_result"]
    mismatch = is_structural_mismatch(c1, c2)

    labse_score  = d.get("wang_cosine", 0)
    mdcs_score   = d["mdcs"]
    mdcs_raw     = d.get("mdcs_raw", mdcs_score)  # before guard
    dims         = d.get("dimensions", {})

    # B3: unweighted average of 5 dims (no guard, equal weights)
    dim_vals = [dims.get(dim, 0) for dim in DIMS if isinstance(dims.get(dim), (int,float))]
    unweighted = sum(dim_vals)/len(dim_vals) if dim_vals else 0

    # B4: MDCS_raw (weighted dims, but before mechanism penalty)
    records.append({
        "c1": c1, "c2": c2,
        "mismatch": mismatch,
        "labse":      labse_score,
        "mdcs_raw":   mdcs_raw,
        "unweighted": unweighted,
        "mdcs":       mdcs_score,
    })

# ─────────────────────────────────────────────────────────────────────
# FPR Detection: for each baseline, count how many structural mismatches
# score ABOVE the "moderate convergence" threshold (0.65)
# i.e., false positives = mismatch pairs claiming ≥0.65 similarity
# ─────────────────────────────────────────────────────────────────────
THRESH = 0.35  # "high enough to mislead" — limited convergence or above
THRESH_HIGH = 0.50  # "moderate or above"

print("="*70)
print("Paper 2 — Baseline FPR Comparison")
print("="*70)
print(f"\n  Definition: False Positive = cross-mechanism pair scoring ≥ {THRESH} "
      f"(appears convergent)")
print(f"  Ground truth: {sum(1 for r in records if r['mismatch'])} structural mismatch pairs\n")

for thresh, thresh_label in [(0.35,"≥0.35 (limited+)"), (0.50,"≥0.50 (partial+)"),
                              (0.65,"≥0.65 (moderate+)")]:
    print(f"  Threshold: {thresh_label}")
    print(f"  {'Baseline':<25} {'FP count':>9} {'FP rate':>9} {'Correct reject':>14}")
    print("  " + "-"*60)
    for label, key in [("B1: LaBSE cosine","labse"),
                        ("B3: Unweighted dims (no guard)","unweighted"),
                        ("B4: MDCS_raw (no guard)","mdcs_raw"),
                        ("MALDCA (with guard)","mdcs")]:
        mismatch_pairs = [r for r in records if r["mismatch"]]
        fp = sum(1 for r in mismatch_pairs if r[key] >= thresh)
        fp_rate = fp / len(mismatch_pairs) * 100
        correct = len(mismatch_pairs) - fp
        print(f"  {label:<25} {fp:>9} {fp_rate:>8.1f}% {correct:>14}")
    print()

# ─────────────────────────────────────────────────────────────────────
# Precision / Recall on FPR Detection
# ─────────────────────────────────────────────────────────────────────
print("="*70)
print("FPR Detection Performance (cross-mechanism pair identification)")
print("="*70)
print("\n  Using threshold MDCS/score < 0.50 to 'flag as mismatch'")
print(f"  {'Baseline':<25} {'Precision':>10} {'Recall':>8} {'F1':>6} {'AUC-ROC':>8}")
print("  " + "-"*60)

from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

y_true = [1 if r["mismatch"] else 0 for r in records]

for label, key in [("B1: LaBSE cosine","labse"),
                    ("B3: Unweighted dims","unweighted"),
                    ("B4: MDCS_raw (no guard)","mdcs_raw"),
                    ("MALDCA (with guard)","mdcs")]:
    scores = [r[key] for r in records]
    # Predict mismatch if score < 0.50
    y_pred = [1 if s < 0.50 else 0 for s in scores]
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    # AUC: higher score = less mismatch, so invert
    auc  = roc_auc_score(y_true, [-s for s in scores])
    print(f"  {label:<25} {prec:>10.3f} {rec:>8.3f} {f1:>6.3f} {auc:>8.3f}")

# ─────────────────────────────────────────────────────────────────────
# Score Distribution Statistics
# ─────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("Score Distribution: Match vs Mismatch pairs")
print("="*70)
match_r    = [r for r in records if not r["mismatch"]]
mismatch_r = [r for r in records if r["mismatch"]]

for label, key in [("LaBSE cosine","labse"),
                    ("Unweighted dims","unweighted"),
                    ("MDCS_raw","mdcs_raw"),
                    ("MALDCA MDCS","mdcs")]:
    m_match    = np.mean([r[key] for r in match_r])
    m_mismatch = np.mean([r[key] for r in mismatch_r])
    U, pval = stats.mannwhitneyu([r[key] for r in match_r],
                                  [r[key] for r in mismatch_r],
                                  alternative="two-sided")
    sep = m_match - m_mismatch
    print(f"\n  {label}:")
    print(f"    Match mean:    {m_match:.3f}")
    print(f"    Mismatch mean: {m_mismatch:.3f}  (separation: {sep:+.3f})")
    print(f"    Mann-Whitney p: {pval:.2e}")

# ─────────────────────────────────────────────────────────────────────
# Ablation Study: contribution of each MALDCA component
# ─────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("Ablation Study — Component Contribution")
print("="*70)
print("""
  System variant                   Description
  ─────────────────────────────────────────────────────────────────────
  B1 (LaBSE cosine)                 Pure embedding similarity — Wang baseline
  B3 (Unweighted dims, no guard)    MALDCA dims but equal weights, no guard
  B4 (MDCS_raw, no guard)           MALDCA weights applied, but no mechanism guard
  MALDCA full                       MDCS_raw × mechanism guard
  ─────────────────────────────────────────────────────────────────────
  Contribution of weights:          B3 → B4 improvement
  Contribution of guard:            B4 → MALDCA improvement
  Contribution of structure (vs B1): B1 → B4 improvement
""")

# Compute improvement in separation across ablations
systems = [("LaBSE","labse"),("Unweighted","unweighted"),
           ("MDCS_raw","mdcs_raw"),("MALDCA","mdcs")]
print(f"  {'System':<20} {'Match mean':>12} {'Mismatch mean':>14} {'Sep.':>7} {'FP@0.35':>8}")
for label, key in systems:
    mm = np.mean([r[key] for r in match_r])
    ms = np.mean([r[key] for r in mismatch_r])
    fp = sum(1 for r in mismatch_r if r[key]>=0.35)/len(mismatch_r)*100
    print(f"  {label:<20} {mm:>12.3f} {ms:>14.3f} {mm-ms:>7.3f} {fp:>7.1f}%")

# ─────────────────────────────────────────────────────────────────────
# Plot
# ─────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 12))
gs = gridspec.GridSpec(2, 3, hspace=0.45, wspace=0.35)

system_keys = [("LaBSE\ncosine","labse","#FF5722"),
               ("Unweighted\ndims","unweighted","#FF9800"),
               ("MDCS_raw\n(no guard)","mdcs_raw","#9C27B0"),
               ("MALDCA\n(full)","mdcs","#2196F3")]

# A: Score distributions for match vs mismatch
ax_a = fig.add_subplot(gs[0, :2])
width = 0.2
x = np.arange(len(system_keys))
match_means    = [np.mean([r[k] for r in match_r]) for _,k,_ in system_keys]
mismatch_means = [np.mean([r[k] for r in mismatch_r]) for _,k,_ in system_keys]
match_ci    = [1.96*np.std([r[k] for r in match_r])/math.sqrt(len(match_r))
               for _,k,_ in system_keys]
mismatch_ci = [1.96*np.std([r[k] for r in mismatch_r])/math.sqrt(len(mismatch_r))
               for _,k,_ in system_keys]

bars1 = ax_a.bar(x - width/2, match_means, width, label="Same-mechanism pairs",
                  color="#2196F3", alpha=0.8, yerr=match_ci, capsize=4)
bars2 = ax_a.bar(x + width/2, mismatch_means, width, label="Cross-mechanism pairs",
                  color="#FF5722", alpha=0.8, yerr=mismatch_ci, capsize=4)
ax_a.set_xticks(x)
ax_a.set_xticklabels([l for l,_,_ in system_keys], fontsize=10)
ax_a.set_ylabel("Mean Score")
ax_a.set_title("Score Separation: Same-mechanism vs Cross-mechanism Pairs\n"
               "(larger gap = better discrimination)", fontsize=11)
ax_a.legend(fontsize=9)
ax_a.set_ylim(0, 1.0)
for i, (mm, ms) in enumerate(zip(match_means, mismatch_means)):
    ax_a.text(i, max(mm,ms)+0.04, f"Δ={mm-ms:.3f}", ha="center", fontsize=9,
              fontweight="bold", color="green" if mm-ms > 0.3 else "orange")

# B: FPR at three thresholds
ax_b = fig.add_subplot(gs[0, 2])
thresholds = [0.35, 0.50, 0.65]
colors_fp  = ["#FF5722","#FF9800","#9C27B0","#2196F3"]
for (label, key, col), ls in zip(system_keys, ["-","--","-.",":"]):
    fps = [sum(1 for r in mismatch_r if r[key]>=t)/len(mismatch_r)*100
           for t in thresholds]
    ax_b.plot(thresholds, fps, marker="o", label=label.replace("\n"," "),
              color=col, linewidth=2, linestyle=ls, markersize=7)
ax_b.set_xlabel("Score threshold (pairs above = false positive)")
ax_b.set_ylabel("False Positive Rate (%)")
ax_b.set_title("FPR at Different Thresholds\n(cross-mechanism pairs)", fontsize=11)
ax_b.legend(fontsize=8)
ax_b.set_ylim(0, 105)
ax_b.invert_xaxis()

# C: Scatter MALDCA vs LaBSE colored by match/mismatch
ax_c = fig.add_subplot(gs[1, 0])
labse_all = [r["labse"] for r in records]
mdcs_all  = [r["mdcs"] for r in records]
colors_c  = ["#FF5722" if r["mismatch"] else "#2196F3" for r in records]
ax_c.scatter(labse_all, mdcs_all, c=colors_c, alpha=0.4, s=15)
ax_c.plot([0,1],[0,1],"k--",alpha=0.3,lw=1.5)
ax_c.axhline(0.35, color="green", linestyle=":", alpha=0.6, lw=1)
ax_c.axvline(0.35, color="red", linestyle=":", alpha=0.6, lw=1)
ax_c.set_xlabel("LaBSE Cosine (Wang baseline)")
ax_c.set_ylabel("MALDCA MDCS")
ax_c.set_title("MALDCA vs LaBSE\n(red=cross-mech, blue=same-mech)", fontsize=11)
ax_c.scatter([],[],c="#FF5722",label="Cross-mechanism",s=40)
ax_c.scatter([],[],c="#2196F3",label="Same-mechanism",s=40)
ax_c.legend(fontsize=8)

# D: Ablation — FP@0.35 reduction
ax_d = fig.add_subplot(gs[1, 1])
ablation_fp = [sum(1 for r in mismatch_r if r[k]>=0.35)/len(mismatch_r)*100
               for _,k,_ in system_keys]
ablation_colors = ["#FF5722","#FF9800","#9C27B0","#2196F3"]
bars_d = ax_d.bar([l.replace("\n"," ") for l,_,_ in system_keys],
                   ablation_fp, color=ablation_colors, alpha=0.8)
ax_d.set_ylabel("% cross-mechanism pairs ≥ 0.35")
ax_d.set_title("Ablation: FP Rate Reduction\nat threshold 0.35", fontsize=11)
for bar, val in zip(bars_d, ablation_fp):
    ax_d.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
              f"{val:.1f}%", ha="center", fontsize=10, fontweight="bold")
ax_d.set_ylim(0, 115)
plt.setp(ax_d.xaxis.get_majorticklabels(), fontsize=8, rotation=10)

# E: ROC curves
from sklearn.metrics import roc_curve, auc as sklearn_auc
ax_e = fig.add_subplot(gs[1, 2])
for (label, key, col), ls in zip(system_keys, ["-","--","-.",":"]):
    scores = [-r[key] for r in records]   # invert: lower score = predict mismatch
    fpr_roc, tpr_roc, _ = roc_curve(y_true, scores)
    roc_auc = sklearn_auc(fpr_roc, tpr_roc)
    ax_e.plot(fpr_roc, tpr_roc, color=col, linestyle=ls, lw=2,
              label=f"{label.replace(chr(10),' ')} (AUC={roc_auc:.3f})")
ax_e.plot([0,1],[0,1],"k--",alpha=0.3)
ax_e.set_xlabel("False Positive Rate")
ax_e.set_ylabel("True Positive Rate")
ax_e.set_title("ROC: Cross-mechanism Pair Detection", fontsize=11)
ax_e.legend(fontsize=8, loc="lower right")

plt.suptitle("MALDCA vs Baselines — Paper 2 Evaluation (n=351 pairs, 27 countries)",
             fontsize=14, fontweight="bold")
plt.tight_layout()
out_path = OUT / "paper2_baseline_comparison.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nSaved: {out_path}")
plt.close()

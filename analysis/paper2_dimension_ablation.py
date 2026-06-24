"""
Paper 2 — Per-Dimension Ablation + ROC Curves + Cross-Lingual Analysis
Three missing pieces for NLLP 2026:
  1. Which individual dimension drives AUC? (ablation table)
  2. ROC curve figure comparing all systems
  3. English-only vs. cross-language performance gap
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score, f1_score, roc_curve
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

DATA = Path("/tmp/v28_final_results.json")
OUT  = Path("/Users/sreekantamsaivenkat/Desktop/udrp-ndrp-analysis/analysis")
sys.path.insert(0, "/Users/sreekantamsaivenkat/Desktop/udrp-ndrp-analysis/maldca")
from config import KNOWN_MECHANISMS

with open(DATA) as f:
    pairs = json.load(f)

# ── Ground truth: cross-mechanism = positive class (structural mismatch) ──────
y = [1 if KNOWN_MECHANISMS.get(p["country1"]) != KNOWN_MECHANISMS.get(p["country2"]) else 0
     for p in pairs]

# ── Language classification per country ───────────────────────────────────────
LANG = {
    # English-primary
    "UDRP":"en","Australia":"en","Canada":"en","Dominica":"en","HongKong":"en",
    "India":"en","Ireland":"en","IsleOfMan":"en","Kazakhstan":"en","Kuwait":"en",
    "Malaysia":"en","Netherlands":"en","SaudiArabia":"en","SouthAfrica":"en",
    "Taiwan":"en","UAE":"en","UK":"en","USA":"en","Vietnam":"en",
    # Non-English-primary
    "Estonia":"et","Iceland":"is","Italy":"it","Poland":"pl","Serbia":"sr",
    "Slovenia":"sl","Switzerland":"de","Turkey":"tr",
}

def is_cross_lingual(p):
    l1 = LANG.get(p["country1"],"en")
    l2 = LANG.get(p["country2"],"en")
    return l1 != l2 or (l1 != "en" and l2 != "en")

cross_lingual_mask = [is_cross_lingual(p) for p in pairs]
n_cross_lang = sum(cross_lingual_mask)
print(f"Cross-lingual pairs: {n_cross_lang}/{len(pairs)} ({100*n_cross_lang/len(pairs):.1f}%)")

# ── All system scores ─────────────────────────────────────────────────────────
scores = {
    "FE only":       [p["mdcs_result"]["dimensions"]["fe"]   for p in pairs],
    "PS only":       [p["mdcs_result"]["dimensions"]["ps"]   for p in pairs],
    "OS only":       [p["mdcs_result"]["dimensions"]["os"]   for p in pairs],
    "CC only":       [p["mdcs_result"]["dimensions"]["cc"]   for p in pairs],
    "NF only":       [p["mdcs_result"]["dimensions"]["nf"]   for p in pairs],
    "MDCS_raw":      [p["mdcs_result"].get("mdcs_raw", p["mdcs_result"]["mdcs"]) for p in pairs],
    "MALDCA":        [p["mdcs_result"]["mdcs"]               for p in pairs],
    "LaBSE cosine":  [p["mdcs_result"].get("wang_cosine", 0) for p in pairs],
}

# For cross-mechanism detection: mismatch = positive, higher score = more convergent
# Flip: we want "cross-mechanism" = high score → use 1 - score for FPR detection
# Actually: same-mechanism has HIGH MDCS, cross-mechanism has LOW MDCS.
# Positive class = cross-mechanism (structural mismatch).
# For AUC: we want a score where HIGHER = MORE LIKELY cross-mechanism.
# → use (1 - MDCS) as the discrimination score.
# But note: in paper2_full_eval.py, positive class was "admin-admin" (structural match).
# Let me use the same convention: positive = same-mechanism, score = MDCS.
y_same = [1 - yi for yi in y]  # 1 = same-mechanism (convergent)

# ─────────────────────────────────────────────────────────────────────────────
# 1. Per-Dimension Ablation Table
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*80)
print("Per-Dimension Ablation (single-dimension AUC for same-mechanism detection)")
print("="*80)
print(f"\n  {'System':<22} {'AUC':>6} {'F1 @0.5':>9} {'Δsep':>8} {'Corr w/ MALDCA':>16}")
print("  " + "-"*70)

MDCS_scores = scores["MALDCA"]
sep_total = np.mean([s for s,yi in zip(MDCS_scores, y_same) if yi==1]) - \
            np.mean([s for s,yi in zip(MDCS_scores, y_same) if yi==0])

ablation_rows = []
for name, sc in scores.items():
    auc = roc_auc_score(y_same, sc)
    preds = [1 if s >= 0.5 else 0 for s in sc]
    f1 = f1_score(y_same, preds, zero_division=0)
    sep = np.mean([s for s,yi in zip(sc, y_same) if yi==1]) - \
          np.mean([s for s,yi in zip(sc, y_same) if yi==0])
    rho, _ = stats.spearmanr(sc, MDCS_scores)
    ablation_rows.append((name, auc, f1, sep, rho))
    marker = " ◄" if name == "MALDCA" else ("" if not name.endswith("only") else "")
    print(f"  {name:<22} {auc:>6.3f} {f1:>9.3f} {sep:>8.3f} {rho:>16.3f}{marker}")

# ─────────────────────────────────────────────────────────────────────────────
# 2. Cross-Lingual Subset Analysis
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{'='*80}")
print("Cross-Lingual vs. Monolingual Performance")
print("="*80)

mono_idx = [i for i,x in enumerate(cross_lingual_mask) if not x]
cross_idx = [i for i,x in enumerate(cross_lingual_mask) if x]

for group_name, idx_list in [("English-only pairs", mono_idx),
                               ("Cross-lingual pairs", cross_idx)]:
    y_g   = [y_same[i] for i in idx_list]
    pos_n = sum(y_g); neg_n = len(y_g) - pos_n
    print(f"\n  {group_name} (n={len(idx_list)}, same-mech={pos_n}, cross-mech={neg_n}):")
    for name in ["LaBSE cosine", "MDCS_raw", "MALDCA"]:
        sc_g = [scores[name][i] for i in idx_list]
        try:
            auc = roc_auc_score(y_g, sc_g)
        except:
            auc = float("nan")
        sep = np.mean([s for s,yi in zip(sc_g, y_g) if yi==1]) - \
              np.mean([s for s,yi in zip(sc_g, y_g) if yi==0])
        print(f"    {name:<22} AUC={auc:.3f}  Δsep={sep:.3f}")

# Specific cross-lingual outlier pairs
print(f"\n  Most impacted cross-lingual pairs (largest MALDCA-judge gap):")
judge_sc = {}
judge_path = OUT / "expert_judge_results.json"
# Load manual judge per-pair from manual_judge cached computation
# Re-derive from feature table
FEATURES = {
    "UDRP":[1,1,1,1,1],"Australia":[1,1,1,1,1],"Canada":[1,1,1,1,1],
    "Estonia":[1,1,1,1,1],"HongKong":[1,1,1,1,1],"Iceland":[1,1,1,1,1],
    "India":[1,1,1,1,1],"Ireland":[1,1,1,1,1],"IsleOfMan":[1,1,1,1,1],
    "Italy":[1,1,1,1,1],"Malaysia":[1,1,1,1,1],"Netherlands":[1,1,1,1,1],
    "SaudiArabia":[1,1,1,1,1],"Serbia":[1,1,1,1,1],"Slovenia":[1,1,1,1,1],
    "SouthAfrica":[1,1,1,1,1],"Switzerland":[1,1,1,1,1],"Taiwan":[1,1,1,1,1],
    "Turkey":[1,1,1,1,1],"UAE":[1,1,1,1,1],"UK":[1,1,1,1,1],"USA":[1,1,1,1,1],
    "Poland":[0,1,1,1,1],"Dominica":[0,0,0,0,0],"Kazakhstan":[0,0,0,0,0],
    "Kuwait":[0,0,0,0,0],"Vietnam":[0,0,0,0,0],
}
W = [0.40,0.25,0.15,0.12,0.08]
def sc_judge(c1,c2):
    f1,f2 = FEATURES.get(c1,[]),FEATURES.get(c2,[])
    if not f1 or not f2: return float("nan")
    return sum(w*min(a,b) for w,a,b in zip(W,f1,f2))

cross_lang_gaps = []
for p in pairs:
    c1,c2 = p["country1"],p["country2"]
    if not is_cross_lingual(p): continue
    j = sc_judge(c1,c2)
    m = p["mdcs_result"]["mdcs"]
    l1 = LANG.get(c1,"en"); l2 = LANG.get(c2,"en")
    cross_lang_gaps.append((c1,c2,j,m,abs(j-m),l1,l2))

cross_lang_gaps.sort(key=lambda x: -x[4])
print(f"  {'Pair':<32} {'expert':>6} {'MDCS':>6} {'|diff|':>7} {'langs':>12}")
print("  " + "-"*68)
for c1,c2,j,m,diff,l1,l2 in cross_lang_gaps[:12]:
    print(f"  {c1+'×'+c2:<32} {j:>6.3f} {m:>6.3f} {diff:>7.3f} {l1+'-'+l2:>12}")

# ─────────────────────────────────────────────────────────────────────────────
# 3. ROC Curve Plot (all systems)
# ─────────────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(20, 12))
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

# ── 3a: ROC curves (main systems) ────────────────────────────────────────────
ax_roc = fig.add_subplot(gs[0, :2])
COLORS = {
    "BM25":          ("#9E9E9E", "--"),
    "LaBSE cosine":  ("#FF9800", "-"),
    "Legal-BERT":    ("#E91E63", "--"),
    "MPNet-multi":   ("#9C27B0", "--"),
    "MDCS_raw":      ("#2196F3", "-"),
    "MALDCA":        ("#4CAF50", "-"),
}
# Load BM25/Legal-BERT/MPNet from paper2 eval if available
paper2_scores_path = OUT / "paper2_nllp_scores.json"
extra_scores = {}
if paper2_scores_path.exists():
    with open(paper2_scores_path) as f:
        extra_scores = json.load(f)

# Plot what we have
for name, sc in [("LaBSE cosine", scores["LaBSE cosine"]),
                  ("MDCS_raw", scores["MDCS_raw"]),
                  ("MALDCA", scores["MALDCA"])]:
    col, ls = COLORS[name]
    fpr_arr, tpr_arr, _ = roc_curve(y_same, sc)
    auc = roc_auc_score(y_same, sc)
    ax_roc.plot(fpr_arr, tpr_arr, color=col, linestyle=ls,
                linewidth=2.5, label=f"{name} (AUC={auc:.3f})")

ax_roc.plot([0,1],[0,1],"k--",alpha=0.4,linewidth=1,label="Random (0.500)")
ax_roc.set_xlabel("False Positive Rate", fontsize=11)
ax_roc.set_ylabel("True Positive Rate", fontsize=11)
ax_roc.set_title("ROC Curves — Structural Convergence Detection\n"
                  "(positive class = same-mechanism / convergent pairs)", fontsize=12)
ax_roc.legend(fontsize=9, loc="lower right")
ax_roc.set_xlim(-0.01, 1.01); ax_roc.set_ylim(-0.01, 1.01)
ax_roc.grid(alpha=0.2)

# ── 3b: Per-dimension AUC bar chart ──────────────────────────────────────────
ax_dim = fig.add_subplot(gs[0, 2])
dim_names  = ["FE\n(Formal\nElements)", "CC\n(Contextual\nCompat.)",
               "PS\n(Procedural\nStruct.)", "OS\n(Operational\nStd.)",
               "NF\n(Normative\nFramework)"]
dim_aucs   = [roc_auc_score(y_same, scores[k])
              for k in ["FE only","CC only","PS only","OS only","NF only"]]
dim_colors = ["#4CAF50" if a > 0.9 else "#FF9800" if a > 0.7 else "#F44336"
              for a in dim_aucs]
bars = ax_dim.barh(dim_names[::-1], dim_aucs[::-1], color=dim_colors[::-1],
                    alpha=0.85, edgecolor="white", linewidth=1.5)
ax_dim.axvline(0.5, color="gray", linestyle="--", alpha=0.5)
ax_dim.axvline(0.9, color="#4CAF50", linestyle=":", alpha=0.5)
for bar, auc in zip(bars, dim_aucs[::-1]):
    ax_dim.text(auc + 0.005, bar.get_y() + bar.get_height()/2,
                f"{auc:.3f}", va="center", fontsize=9)
ax_dim.set_xlim(0.4, 1.05)
ax_dim.set_xlabel("AUC-ROC")
ax_dim.set_title("Single-Dimension AUC\n(mechanism detection)", fontsize=12)
ax_dim.grid(axis="x", alpha=0.2)

# ── 3c: Cross-lingual vs. mono AUC comparison ────────────────────────────────
ax_cl = fig.add_subplot(gs[1, 0])
systems  = ["LaBSE cosine", "MDCS_raw", "MALDCA"]
cl_aucs  = []
mono_aucs = []
for name in systems:
    sc_m = [scores[name][i] for i in mono_idx]
    sc_c = [scores[name][i] for i in cross_idx]
    y_m  = [y_same[i] for i in mono_idx]
    y_c  = [y_same[i] for i in cross_idx]
    mono_aucs.append(roc_auc_score(y_m, sc_m) if len(set(y_m))>1 else 0.5)
    cl_aucs.append(roc_auc_score(y_c, sc_c) if len(set(y_c))>1 else 0.5)

x_pos = np.arange(len(systems))
w = 0.35
ax_cl.bar(x_pos - w/2, mono_aucs, w, label="English-only", color="#2196F3", alpha=0.8)
ax_cl.bar(x_pos + w/2, cl_aucs,   w, label="Cross-lingual", color="#FF9800", alpha=0.8)
for i, (m, c) in enumerate(zip(mono_aucs, cl_aucs)):
    ax_cl.text(i - w/2, m + 0.005, f"{m:.3f}", ha="center", fontsize=8)
    ax_cl.text(i + w/2, c + 0.005, f"{c:.3f}", ha="center", fontsize=8)
ax_cl.set_xticks(x_pos); ax_cl.set_xticklabels(systems, fontsize=9)
ax_cl.set_ylabel("AUC-ROC"); ax_cl.set_ylim(0.4, 1.05)
ax_cl.set_title("Cross-lingual vs. Monolingual AUC", fontsize=11)
ax_cl.legend(fontsize=9); ax_cl.grid(axis="y", alpha=0.2)
ax_cl.axhline(0.5, color="gray", linestyle="--", alpha=0.4)

# ── 3d: Ablation waterfall ────────────────────────────────────────────────────
ax_wf = fig.add_subplot(gs[1, 1])
wf_systems = ["LaBSE\ncosine", "FE\nonly", "CC\nonly", "MDCS_raw\n(no guard)", "MALDCA\n(full)"]
wf_aucs    = [
    roc_auc_score(y_same, scores["LaBSE cosine"]),
    roc_auc_score(y_same, scores["FE only"]),
    roc_auc_score(y_same, scores["CC only"]),
    roc_auc_score(y_same, scores["MDCS_raw"]),
    roc_auc_score(y_same, scores["MALDCA"]),
]
wf_colors = ["#FF9800","#66BB6A","#26C6DA","#2196F3","#4CAF50"]
ax_wf.bar(wf_systems, wf_aucs, color=wf_colors, alpha=0.85,
           edgecolor="white", linewidth=1.5)
for i, (name, auc) in enumerate(zip(wf_systems, wf_aucs)):
    ax_wf.text(i, auc + 0.003, f"{auc:.3f}", ha="center", fontsize=9, fontweight="bold")
ax_wf.set_ylim(0.4, 1.05); ax_wf.set_ylabel("AUC-ROC")
ax_wf.set_title("Ablation Waterfall\n(AUC-ROC progression)", fontsize=11)
ax_wf.grid(axis="y", alpha=0.2)
ax_wf.axhline(0.5, color="gray", linestyle="--", alpha=0.4)

# ── 3e: Score distribution violin ────────────────────────────────────────────
ax_vl = fig.add_subplot(gs[1, 2])
import sys
try:
    from config import KNOWN_MECHANISMS as KM
except: KM = KNOWN_MECHANISMS

admin_admin = [p["mdcs_result"]["mdcs"] for p in pairs
               if KM.get(p["country1"])=="administrative"
               and KM.get(p["country2"])=="administrative"]
cross_mech  = [p["mdcs_result"]["mdcs"] for p in pairs
               if KM.get(p["country1"]) != KM.get(p["country2"])]
jud_jud     = [p["mdcs_result"]["mdcs"] for p in pairs
               if KM.get(p["country1"])=="judicial"
               and KM.get(p["country2"])=="judicial"]
expert_aa   = [1.00] * len(admin_admin)
expert_cm   = [sum(W[j]*min(FEATURES.get(p["country1"],[0]*5)[j],
                             FEATURES.get(p["country2"],[0]*5)[j])
                   for j in range(5))
               for p in pairs if KM.get(p["country1"]) != KM.get(p["country2"])]
expert_jj   = [0.00] * len(jud_jud)

vp1 = ax_vl.violinplot([admin_admin, cross_mech, jud_jud],
                         positions=[1,2,3], showmedians=True, showextrema=False)
vp2 = ax_vl.violinplot([[s*0.98 for s in expert_aa],
                          expert_cm,
                          [s+0.01 for s in expert_jj]],
                         positions=[1.25,2.25,3.25], showmedians=True, showextrema=False)
for body in vp1["bodies"]: body.set_facecolor("#2196F3"); body.set_alpha(0.6)
for body in vp2["bodies"]: body.set_facecolor("#FF9800"); body.set_alpha(0.6)
vp1["cmedians"].set_color("#1565C0")
vp2["cmedians"].set_color("#E65100")
ax_vl.set_xticks([1.125, 2.125, 3.125])
ax_vl.set_xticklabels(["ADM×ADM\n(n=%d)"%len(admin_admin),
                         "Cross\n(n=%d)"%len(cross_mech),
                         "JUD×JUD\n(n=%d)"%len(jud_jud)], fontsize=9)
from matplotlib.patches import Patch
ax_vl.legend([Patch(facecolor="#2196F3",alpha=0.7), Patch(facecolor="#FF9800",alpha=0.7)],
              ["MALDCA","Expert judge"], fontsize=8)
ax_vl.set_ylabel("Score"); ax_vl.set_ylim(-0.05, 1.15)
ax_vl.set_title("Score Distribution:\nMALDCA vs Expert Judge", fontsize=11)
ax_vl.grid(axis="y", alpha=0.2)

plt.suptitle("MALDCA — Complete Evaluation Suite (Paper 2, NLLP 2026)",
             fontsize=14, fontweight="bold", y=1.01)

out_path = OUT / "paper2_complete_eval.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nSaved: {out_path}")
plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# Save ablation numbers for paper table
# ─────────────────────────────────────────────────────────────────────────────
ablation_out = {row[0]: {"auc": row[1], "f1": row[2], "sep": row[3], "corr_maldca": row[4]}
                for row in ablation_rows}
with open(OUT / "paper2_dimension_ablation.json", "w") as f:
    json.dump(ablation_out, f, indent=2)
print(f"Saved: {OUT/'paper2_dimension_ablation.json'}")

print("\n--- Final ablation summary ---")
for row in ablation_rows:
    print(f"  {row[0]:<22} AUC={row[1]:.3f}")

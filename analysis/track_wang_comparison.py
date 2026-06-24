"""
Track — Wang et al. (2025) vs MALDCA Deep Comparison
- Confusion matrix of communities
- Country-level agreement/disagreement analysis
- Vietnam false-positive deep-dive
- FPR evidence table for paper
"""
import json, sys
from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

DATA = Path("/tmp/v28_final_results.json")
OUT  = Path("/Users/sreekantamsaivenkat/Desktop/udrp-ndrp-analysis/analysis")
sys.path.insert(0, "/Users/sreekantamsaivenkat/Desktop/udrp-ndrp-analysis/maldca")
from config import KNOWN_MECHANISMS

with open(DATA) as f:
    pairs = json.load(f)

# ── Wang Table A2 communities ─────────────────────────────────────────
WANG = {
    "Australia":1,"HongKong":1,"India":1,"Ireland":1,"Israel":1,
    "Malaysia":1,"Netherlands":1,"SaudiArabia":1,"Serbia":1,
    "SouthAfrica":1,"Taiwan":1,"UAE":1,"UK":1,"USA":1,"Vietnam":1,
    "Algeria":2,"Belgium":2,"Cameroon":2,"Canada":2,"Dominica":2,
    "Estonia":2,"Finland":2,"Iceland":2,"Italy":2,"Kazakhstan":2,
    "Kuwait":2,"Slovenia":2,"Switzerland":2,
}

# ── MALDCA community (from Track B) ──────────────────────────────────
# Re-derive from mechanism (since Louvain perfectly split on mechanism)
MALDCA_COMM = {}
for c, mech in KNOWN_MECHANISMS.items():
    if c == "UDRP": continue
    MALDCA_COMM[c] = 1 if mech == "administrative" else 2

# ── Confusion matrix ──────────────────────────────────────────────────
overlap = [c for c in MALDCA_COMM if c in WANG]
print("="*70)
print("Wang et al. (2025) vs MALDCA Community Comparison")
print("="*70)
print(f"\n  Overlapping countries: {len(overlap)}")

confusion = np.zeros((2,2), dtype=int)
agree = []
disagree = []
for c in overlap:
    w = WANG[c] - 1   # 0-indexed
    m = MALDCA_COMM[c] - 1
    confusion[m, w] += 1
    if w == m:
        agree.append(c)
    else:
        disagree.append(c)

# Compute agreement metrics
tp = confusion[0,0]; tn = confusion[1,1]
fp = confusion[0,1]; fn = confusion[1,0]
accuracy = (tp + tn) / len(overlap)
print(f"\n  Confusion Matrix (MALDCA rows, Wang cols):")
print(f"                Wang-C1   Wang-C2")
print(f"  MALDCA-C1:     {confusion[0,0]:>4}      {confusion[0,1]:>4}")
print(f"  MALDCA-C2:     {confusion[1,0]:>4}      {confusion[1,1]:>4}")
print(f"\n  Overall agreement: {len(agree)}/{len(overlap)} ({accuracy*100:.1f}%)")
print(f"\n  Countries that AGREE:")
for c in sorted(agree):
    comm = WANG[c]
    mech = KNOWN_MECHANISMS.get(c,"?")
    print(f"    {c:<18} Wang=C{comm} MALDCA=C{MALDCA_COMM[c]} ({mech})")

print(f"\n  Countries that DISAGREE ({len(disagree)}):")
for c in sorted(disagree):
    w, m = WANG[c], MALDCA_COMM[c]
    mech = KNOWN_MECHANISMS.get(c,"?")
    print(f"    {c:<18} Wang=C{w} MALDCA=C{m} ({mech})")

# ── UDRP scores for disagree countries ───────────────────────────────
udrp_scores = {}
for p in pairs:
    c1, c2 = p["country1"], p["country2"]
    if c1 == "UDRP": udrp_scores[c2] = p["mdcs_result"]["mdcs"]
    elif c2 == "UDRP": udrp_scores[c1] = p["mdcs_result"]["mdcs"]

print(f"\n  UDRP scores for disagreement countries:")
print(f"  {'Country':<18} {'Wang':>5} {'MALDCA':>7} {'MDCS':>6} {'Mech'}")
print("  " + "-"*55)
for c in sorted(disagree):
    s = udrp_scores.get(c, 0)
    print(f"  {c:<18} C{WANG[c]:>4} C{MALDCA_COMM[c]:>6} {s:>6.3f} "
          f"{KNOWN_MECHANISMS.get(c,'?')}")

# ── Vietnam deep-dive ─────────────────────────────────────────────────
print(f"\n" + "="*70)
print("Vietnam False-Positive Deep Dive")
print("="*70)
vn_pairs = [p for p in pairs if "Vietnam" in (p["country1"], p["country2"])]
print(f"\n  All {len(vn_pairs)} Vietnam pairs:")
print(f"  {'Partner':<18} {'MDCS':>6} {'wang_cos':>9} {'FPR':>7} {'guard':>6}")
print("  " + "-"*55)
for p in sorted(vn_pairs, key=lambda x: -x["mdcs_result"]["mdcs"]):
    d = p["mdcs_result"]
    partner = p["country2"] if p["country1"]=="Vietnam" else p["country1"]
    print(f"  {partner:<18} {d['mdcs']:>6.3f} {d['wang_cosine']:>9.3f} "
          f"{d['fpr']:>7.3f} {'YES' if d.get('mechanism_guard_fired') else 'no':>6}")

# ── FPR Evidence Table for paper ─────────────────────────────────────
print(f"\n" + "="*70)
print("FPR Evidence Table (semantic false positives — for paper)")
print("="*70)
fpr_flagged = [(p["country1"], p["country2"],
                p["mdcs_result"]["wang_cosine"],
                p["mdcs_result"]["mdcs"],
                p["mdcs_result"]["fpr"])
               for p in pairs if p["mdcs_result"].get("is_semantic_false_positive")]

print(f"\n  {'Country Pair':<35} {'Wang cosine':>12} {'MDCS':>7} {'FPR gap':>8}")
print("  " + "-"*65)
for c1, c2, wang, mdcs, fpr in sorted(fpr_flagged, key=lambda x: -x[4])[:25]:
    print(f"  {c1+' × '+c2:<35} {wang:>12.3f} {mdcs:>7.3f} {fpr:>8.3f}")

# ── Plot ──────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# 1. Confusion matrix heatmap
im = axes[0].imshow(confusion, cmap="Blues", vmin=0)
axes[0].set_xticks([0,1]); axes[0].set_yticks([0,1])
axes[0].set_xticklabels(["Wang-C1\n(UDRP-like)","Wang-C2\n(Divergent)"], fontsize=9)
axes[0].set_yticklabels(["MALDCA-C1\n(Admin)", "MALDCA-C2\n(Judicial)"], fontsize=9)
for i in range(2):
    for j in range(2):
        axes[0].text(j, i, str(confusion[i,j]), ha="center", va="center",
                     fontsize=16, fontweight="bold",
                     color="white" if confusion[i,j] > confusion.max()/2 else "black")
axes[0].set_title(f"Community Agreement\nAccuracy={accuracy*100:.1f}% ({len(agree)}/{len(overlap)})",
                  fontsize=11)

# 2. UDRP scores: agree vs disagree
agree_scores    = [udrp_scores.get(c,0) for c in agree]
disagree_scores = [udrp_scores.get(c,0) for c in disagree]
axes[1].boxplot([agree_scores, disagree_scores],
                tick_labels=["Agree\n(n=%d)"%len(agree), "Disagree\n(n=%d)"%len(disagree)],
                patch_artist=True,
                boxprops=dict(facecolor="#4CAF50",alpha=0.7),
                medianprops=dict(color="black",linewidth=2))
axes[1].scatter([1]*len(agree_scores), agree_scores, alpha=0.6, color="black", s=30, zorder=3)
axes[1].scatter([2]*len(disagree_scores), disagree_scores, alpha=0.6, color="#FF5722", s=60, zorder=3)
for i, c in enumerate(disagree):
    axes[1].annotate(c, (2, udrp_scores.get(c,0)), fontsize=6,
                     xytext=(5, 0), textcoords="offset points")
axes[1].set_ylabel("MDCS vs UDRP")
axes[1].set_title("UDRP Scores: Wang Agreement vs Disagreement Countries", fontsize=11)
axes[1].set_ylim(0, 1.05)

# 3. Vietnam peer comparison
vn_mdcs = {(p["country2"] if p["country1"]=="Vietnam" else p["country1"]): p["mdcs_result"]["mdcs"]
           for p in vn_pairs}
partners_sorted = sorted(vn_mdcs.items(), key=lambda x: -x[1])
partner_names = [c for c,_ in partners_sorted[:15]]
partner_vals  = [vn_mdcs[c] for c in partner_names]
bar_colors = ["#FF5722" if KNOWN_MECHANISMS.get(c)=="judicial" else "#2196F3"
              for c in partner_names]
axes[2].barh(partner_names, partner_vals, color=bar_colors, alpha=0.8)
axes[2].axvline(0.35, color="red", linestyle="--", alpha=0.7, label="Limited conv. threshold")
axes[2].set_xlabel("MDCS vs Vietnam")
axes[2].set_title("Vietnam Peer Scores\n(Wang classified as Community 1 / UDRP-like)", fontsize=11)
axes[2].legend(fontsize=8)
axes[2].set_xlim(0, 1)

plt.suptitle("MALDCA vs Wang et al. (2025) — Community Disagreement Analysis",
             fontsize=13, fontweight="bold")
plt.tight_layout()
out_path = OUT / "wang_comparison.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nSaved: {out_path}")
plt.close()

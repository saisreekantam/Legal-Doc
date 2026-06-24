"""
Track D — Mechanism Typology Analysis
Within-type vs cross-type MDCS; guard-fired audit; Kuwait/Vietnam/Dominica deep-dive.
"""
import json, statistics as st
from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np

DATA = Path("/tmp/v28_final_results.json")
OUT  = Path("/Users/sreekantamsaivenkat/Desktop/udrp-ndrp-analysis/analysis")

sys_path_insert = __import__("sys").path.insert
sys_path_insert(0, "/Users/sreekantamsaivenkat/Desktop/udrp-ndrp-analysis/maldca")
from config import KNOWN_MECHANISMS

with open(DATA) as f:
    pairs = json.load(f)

# ── Categorise pairs ──
bins  = defaultdict(list)
guard = []
for p in pairs:
    c1, c2  = p["country1"], p["country2"]
    d       = p["mdcs_result"]
    mdcs    = d["mdcs"]
    ma, mb  = KNOWN_MECHANISMS.get(c1,"?"), KNOWN_MECHANISMS.get(c2,"?")
    fired   = d.get("mechanism_guard_fired", False)

    if ma == mb:
        bins[f"{ma}–{ma}"].append(mdcs)
    else:
        bins["cross-mechanism"].append(mdcs)
        guard.append({"c1":c1,"c2":c2,"ma":ma,"mb":mb,"mdcs":mdcs,
                      "fpr":d.get("is_semantic_false_positive",False)})

print("=" * 65)
print("Track D — Mechanism Typology")
print("=" * 65)
print(f"\n{'Pair Type':<32} {'n':>4} {'mean':>7} {'median':>7} {'std':>6} {'min':>6} {'max':>6}")
print("-" * 65)
for pt, scores in sorted(bins.items(), key=lambda x: -st.mean(x[1])):
    n = len(scores)
    print(f"  {pt:<30} {n:>4} {st.mean(scores):>7.3f} {st.median(scores):>7.3f} "
          f"{st.stdev(scores) if n>1 else 0:>6.3f} {min(scores):>6.3f} {max(scores):>6.3f}")

print(f"\n  Total pairs: {len(pairs)}")
print(f"  Guard-fired: {len(guard)} ({len(guard)/len(pairs)*100:.1f}%)")
fpr_in_guard = [g for g in guard if g["fpr"]]
print(f"  FPR in guard: {len(fpr_in_guard)}/{len(guard)} ({len(fpr_in_guard)/len(guard)*100:.1f}%)")

# ── Deep dive: highest-MDCS cross-mechanism pairs (false positives) ──
print("\n── Top 15 Cross-Mechanism Pairs by MDCS (semantic false positives) ──")
for g in sorted(guard, key=lambda x: -x["mdcs"])[:15]:
    fpr_tag = " ⚠FPR" if g["fpr"] else ""
    print(f"  {g['c1']:15} × {g['c2']:15}  ({g['ma']:14} vs {g['mb']:12})  MDCS={g['mdcs']:.3f}{fpr_tag}")

# ── Plot: violin/box per mechanism type ──
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Left: box plots by pair type
type_order = ["administrative–administrative", "judicial–judicial", "cross-mechanism"]
data_to_plot = [bins.get(t, []) for t in type_order]
labels = ["Admin–Admin\n(n=%d)" % len(bins.get("administrative–administrative",[])),
          "Judicial–Judicial\n(n=%d)" % len(bins.get("judicial–judicial",[])),
          "Cross-Mechanism\n(n=%d)" % len(bins.get("cross-mechanism",[]))]

bp = axes[0].boxplot(data_to_plot, labels=labels, patch_artist=True,
                     medianprops=dict(color="black", linewidth=2))
colors = ["#2196F3", "#FF5722", "#9C27B0"]
for patch, color in zip(bp["boxes"], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
axes[0].set_ylabel("MDCS Score")
axes[0].set_title("MDCS Distribution by Mechanism Type")
axes[0].set_ylim(0, 1.05)
axes[0].axhline(0.65, color="gray", linestyle="--", alpha=0.5, label="Moderate threshold")
axes[0].legend(fontsize=8)

# Right: scatter of all cross-mechanism pairs coloured by country pair type
jud_countries = [c for c,m in KNOWN_MECHANISMS.items() if m=="judicial"]
adm_countries = [c for c,m in KNOWN_MECHANISMS.items() if m=="administrative"]

adm_vs_jud = [g["mdcs"] for g in guard if g["ma"]=="administrative" or g["mb"]=="administrative"]
jud_vs_jud = [g["mdcs"] for g in guard if g["ma"]=="judicial" and g["mb"]=="judicial"]

axes[1].scatter(range(len(guard)), [g["mdcs"] for g in sorted(guard, key=lambda x: x["mdcs"])],
                c=["#FF5722" if g["ma"]==g["mb"] else "#9C27B0"
                   for g in sorted(guard, key=lambda x: x["mdcs"])],
                alpha=0.7, s=40)
axes[1].axhline(0.20, color="red", linestyle="--", alpha=0.7, label="FPR threshold (0.20)")
axes[1].set_xlabel("Cross-mechanism pair (ranked by MDCS)")
axes[1].set_ylabel("MDCS Score")
axes[1].set_title(f"All {len(guard)} Cross-Mechanism Pairs (guard fired)")
axes[1].legend(fontsize=8)

plt.suptitle("Track D — Mechanism Guard Analysis (n=351 pairs)", fontsize=13, fontweight="bold")
plt.tight_layout()
out_path = OUT / "track_d_mechanism_typology.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nSaved: {out_path}")
plt.close()

# ── Save JSON ──
result = {
    "bins": {k: {"n": len(v), "mean": st.mean(v), "median": st.median(v),
                 "std": st.stdev(v) if len(v)>1 else 0}
             for k, v in bins.items()},
    "guard_pairs": guard,
}
with open(OUT / "track_d_mechanism.json", "w") as f:
    json.dump(result, f, indent=2)
print(f"Saved: {OUT / 'track_d_mechanism.json'}")

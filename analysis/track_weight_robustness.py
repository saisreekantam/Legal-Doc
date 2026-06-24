"""
Track — Weight Robustness Test
Perturbs each MDCS weight ±10% and checks:
1. Do country rankings change?
2. Do tier assignments change?
3. What is the worst-case ranking displacement?
"""
import json, sys, itertools
from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np

DATA = Path("/tmp/v28_final_results.json")
OUT  = Path("/Users/sreekantamsaivenkat/Desktop/udrp-ndrp-analysis/analysis")
sys.path.insert(0, "/Users/sreekantamsaivenkat/Desktop/udrp-ndrp-analysis/maldca")
from config import KNOWN_MECHANISMS, MDCS_WEIGHTS, WEIGHT_SENSITIVITY_BOUNDS, MECHANISM_GUARD_ALPHA

with open(DATA) as f:
    pairs = json.load(f)

DIMS = ["fe","ps","os","cc","nf"]
DIM_LONG = {"fe":"functional_equivalence","ps":"procedural_similarity",
            "os":"outcome_similarity","cc":"conceptual_coverage","nf":"normative_force"}
BASE_WEIGHTS = {d: MDCS_WEIGHTS[DIM_LONG[d]] for d in DIMS}

TIERS = [(0.80,"strong"),(0.65,"moderate"),(0.50,"partial"),
         (0.35,"limited"),(0.00,"divergence")]
def tier(s):
    for t, label in TIERS:
        if s >= t: return label
    return "divergence"

def recompute_mdcs(dim_scores, penalty, weights):
    raw = sum(weights[d] * dim_scores.get(d, 0) for d in DIMS)
    return raw * penalty

# Extract per-pair dim scores + penalty
pair_data = []
for p in pairs:
    d = p["mdcs_result"]
    dims = d.get("dimensions", {})
    penalty = d.get("mechanism_penalty", 1.0)
    pair_data.append({
        "c1": p["country1"], "c2": p["country2"],
        "dims": {k: v for k, v in dims.items() if isinstance(v, (int, float))},
        "penalty": penalty,
        "mdcs_base": d["mdcs"],
    })

# ── Sensitivity sweep: perturb each weight by ±10% ───────────────────
print("="*70)
print("Weight Robustness — UDRP Ranking Stability")
print("="*70)

# Base UDRP ranking
def get_udrp_ranking(weights):
    udrp_scores = {}
    for p in pair_data:
        if p["c1"] == "UDRP" or p["c2"] == "UDRP":
            country = p["c2"] if p["c1"] == "UDRP" else p["c1"]
            mdcs = recompute_mdcs(p["dims"], p["penalty"], weights)
            udrp_scores[country] = mdcs
    return sorted(udrp_scores.items(), key=lambda x: -x[1])

base_ranking = get_udrp_ranking(BASE_WEIGHTS)
base_rank    = {c: i for i, (c, _) in enumerate(base_ranking)}
base_tier    = {c: tier(s) for c, s in base_ranking}

print(f"\n  Base weights: " + ", ".join(f"{d.upper()}={w:.2f}" for d,w in BASE_WEIGHTS.items()))
print(f"\n  Testing ±10% perturbation on each weight individually...")

results = {}
for perturb_dim in DIMS:
    displacements = []
    tier_changes  = []
    for delta in [-0.10, +0.10]:
        new_weights = dict(BASE_WEIGHTS)
        new_weights[perturb_dim] = max(0.01, BASE_WEIGHTS[perturb_dim] + delta)
        # renormalize to sum=1
        total = sum(new_weights.values())
        new_weights = {d: w/total for d, w in new_weights.items()}

        new_ranking = get_udrp_ranking(new_weights)
        new_rank    = {c: i for i, (c, _) in enumerate(new_ranking)}
        new_tier    = {c: tier(s) for c, s in new_ranking}

        for c in base_rank:
            disp = abs(new_rank.get(c, 0) - base_rank[c])
            displacements.append(disp)
            if new_tier.get(c) != base_tier.get(c):
                tier_changes.append(c)

    max_disp = max(displacements)
    n_tier_ch = len(set(tier_changes))
    results[perturb_dim] = {"max_disp": max_disp, "n_tier_changes": n_tier_ch}
    print(f"    ±10% {perturb_dim.upper()}: max rank shift={max_disp}, tier changes={n_tier_ch}")

# ── Full grid sensitivity on all pairs ──────────────────────────────
print("\n  Full ±10% grid on all 351 pairs:")
all_mdcs_base = [p["mdcs_base"] for p in pair_data]

perturb_cases = []
for dim in DIMS:
    for delta in [-0.10, -0.05, +0.05, +0.10]:
        new_w = dict(BASE_WEIGHTS)
        new_w[dim] = max(0.01, BASE_WEIGHTS[dim] + delta)
        total = sum(new_w.values())
        new_w = {d: v/total for d, v in new_w.items()}
        new_scores = [recompute_mdcs(p["dims"], p["penalty"], new_w) for p in pair_data]
        corr = np.corrcoef(all_mdcs_base, new_scores)[0,1]
        max_diff = max(abs(a-b) for a,b in zip(all_mdcs_base, new_scores))
        perturb_cases.append((dim, delta, corr, max_diff))

max_worst = max(m for _,_,_,m in perturb_cases)
min_corr  = min(c for _,_,c,_ in perturb_cases)
print(f"    Worst-case max |ΔMDCS|: {max_worst:.4f}")
print(f"    Minimum correlation with base: {min_corr:.6f}")
print(f"    → Weights are {'STABLE' if max_worst < 0.05 else 'SENSITIVE'} "
      f"(all perturbations produce r>{min_corr:.3f} with base)")

# ── Plot ──────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Left: max rank displacement per perturbed weight
dims_upper = [d.upper() for d in DIMS]
max_disps  = [results[d]["max_disp"] for d in DIMS]
tier_chs   = [results[d]["n_tier_changes"] for d in DIMS]
x = np.arange(len(DIMS))
w_bar = 0.35
axes[0].bar(x - w_bar/2, max_disps, w_bar, label="Max rank displacement", color="#2196F3", alpha=0.8)
axes[0].bar(x + w_bar/2, tier_chs,  w_bar, label="Countries with tier change", color="#FF5722", alpha=0.8)
axes[0].set_xticks(x); axes[0].set_xticklabels(dims_upper, fontsize=10)
axes[0].set_ylabel("Count")
axes[0].set_title("Weight Robustness: ±10% Perturbation Impact\non UDRP Country Rankings", fontsize=11)
axes[0].legend(fontsize=8)
axes[0].axhline(2, color="gray", linestyle="--", alpha=0.5, label="threshold")

# Right: scatter of base vs worst-case perturbed MDCS
worst_dim, worst_delta = max(perturb_cases, key=lambda x: x[3])[:2]
new_w2 = dict(BASE_WEIGHTS)
new_w2[worst_dim] = max(0.01, BASE_WEIGHTS[worst_dim] + worst_delta)
total2 = sum(new_w2.values()); new_w2 = {d: v/total2 for d,v in new_w2.items()}
worst_scores = [recompute_mdcs(p["dims"], p["penalty"], new_w2) for p in pair_data]

axes[1].scatter(all_mdcs_base, worst_scores, alpha=0.3, s=10, color="#9C27B0")
axes[1].plot([0,1],[0,1],"k--",alpha=0.4,lw=1.5)
axes[1].set_xlabel("Base MDCS (v2.7 weights)", fontsize=10)
axes[1].set_ylabel(f"Perturbed MDCS ({worst_dim.upper()}{worst_delta:+.2f})", fontsize=10)
axes[1].set_title(f"Worst-Case Perturbation Scatter\n(max |ΔMDCS|={max_worst:.4f})", fontsize=11)

plt.suptitle("MALDCA Weight Robustness Analysis (n=351 pairs)", fontsize=13, fontweight="bold")
plt.tight_layout()
out_path = OUT / "weight_robustness.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nSaved: {out_path}")
plt.close()

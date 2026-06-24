"""
Full N×N MDCS Heatmap + UDRP Ranking Table
Paper-ready figures.
"""
import json, sys
from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np

DATA = Path("/tmp/v28_final_results.json")
OUT  = Path("/Users/sreekantamsaivenkat/Desktop/udrp-ndrp-analysis/analysis")
sys.path.insert(0, "/Users/sreekantamsaivenkat/Desktop/udrp-ndrp-analysis/maldca")
from config import KNOWN_MECHANISMS

with open(DATA) as f:
    pairs = json.load(f)

# ── Build N×N matrix ──────────────────────────────────────────────────
countries = sorted(set(c for p in pairs for c in (p["country1"], p["country2"])))
n = len(countries)
idx = {c: i for i, c in enumerate(countries)}

matrix = np.full((n, n), np.nan)
np.fill_diagonal(matrix, 1.0)

for p in pairs:
    c1, c2 = p["country1"], p["country2"]
    mdcs = p["mdcs_result"]["mdcs"]
    matrix[idx[c1], idx[c2]] = mdcs
    matrix[idx[c2], idx[c1]] = mdcs

# ── Sort countries: UDRP first, then by UDRP score descending ──────
udrp_idx = idx["UDRP"]
udrp_scores = {c: matrix[idx[c], udrp_idx] for c in countries if c != "UDRP"}
order = ["UDRP"] + sorted(udrp_scores, key=lambda c: -udrp_scores[c])
order_idx = [idx[c] for c in order]
matrix_sorted = matrix[np.ix_(order_idx, order_idx)]

# ── Heatmap ──────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(18, 16))
cmap = plt.cm.RdYlGn
im = ax.imshow(matrix_sorted, cmap=cmap, vmin=0, vmax=1, aspect="auto")

# Annotate cells
for i in range(n):
    for j in range(n):
        val = matrix_sorted[i, j]
        if not np.isnan(val):
            color = "black" if 0.3 < val < 0.75 else "white"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=4.5, color=color)

ax.set_xticks(range(n))
ax.set_yticks(range(n))
ax.set_xticklabels(order, rotation=45, ha="right", fontsize=7)
ax.set_yticklabels(order, fontsize=7)

# Mechanism color bar on left
mech_colors = {"administrative":"#2196F3","judicial":"#FF5722","administrative":"#2196F3"}
for i, c in enumerate(order):
    mech = KNOWN_MECHANISMS.get(c, "administrative")
    color = "#FF5722" if mech == "judicial" else "#2196F3"
    ax.add_patch(plt.Rectangle((-1.5, i-0.5), 0.8, 1, color=color, clip_on=False))

ax.set_xlim(-1.5, n - 0.5)
plt.colorbar(im, ax=ax, label="MDCS Score", shrink=0.6, pad=0.02)
ax.set_title("MALDCA — Full 27×27 MDCS Matrix\n(sorted by UDRP convergence score)",
             fontsize=14, fontweight="bold", pad=15)
ax.text(-2.2, -1.2, "■ Admin  ■ Judicial", fontsize=7,
        color="gray", transform=ax.transData)

plt.tight_layout()
out_path = OUT / "heatmap_full_27x27.png"
plt.savefig(out_path, dpi=200, bbox_inches="tight")
print(f"Saved: {out_path}")
plt.close()

# ── UDRP Ranking Table ────────────────────────────────────────────────
print("\n" + "="*70)
print("UDRP Convergence Ranking (all 26 NDRPs vs UDRP)")
print("="*70)
print(f"\n{'Rank':>4}  {'Country':<18} {'MDCS':>6}  {'Tier':<22} {'Mechanism'}")
print("-"*70)

tiers = [(0.80,"strong convergence"),(0.65,"moderate convergence"),
         (0.50,"partial convergence"),(0.35,"limited convergence"),(0.00,"structural divergence")]
def tier(s):
    for t, label in tiers:
        if s >= t: return label
    return "structural divergence"

for rank, c in enumerate(order[1:], 1):   # skip UDRP itself
    s = udrp_scores[c]
    mech = KNOWN_MECHANISMS.get(c, "?")
    flag = " ⚠" if mech == "judicial" else ""
    print(f"  {rank:>2}.  {c:<18} {s:>6.3f}  {tier(s):<22} {mech}{flag}")

# Save ranking JSON
ranking = [{"rank": i+1, "country": c, "mdcs_vs_udrp": round(udrp_scores[c], 4),
            "tier": tier(udrp_scores[c]),
            "mechanism": KNOWN_MECHANISMS.get(c,"?")}
           for i, c in enumerate(order[1:])]
with open(OUT / "udrp_ranking.json", "w") as f:
    json.dump(ranking, f, indent=2)
print(f"\nSaved: {OUT / 'udrp_ranking.json'}")

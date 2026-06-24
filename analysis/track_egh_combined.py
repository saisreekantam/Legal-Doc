"""
Track E — Temporal Analysis (MDCS vs adoption year)
Track G — Dimension Decomposition + Weight Sensitivity
Track H — FPR Distribution Analysis
"""
import json, statistics as st, math
from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from scipy import stats

DATA = Path("/tmp/v28_final_results.json")
OUT  = Path("/Users/sreekantamsaivenkat/Desktop/udrp-ndrp-analysis/analysis")

import sys
sys.path.insert(0, "/Users/sreekantamsaivenkat/Desktop/udrp-ndrp-analysis/maldca")
from config import KNOWN_MECHANISMS, MDCS_WEIGHTS, WEIGHT_SENSITIVITY_BOUNDS

with open(DATA) as f:
    pairs = json.load(f)

# ─────────────────────────────────────────────────────────────────
# Track E — Temporal
# ─────────────────────────────────────────────────────────────────
ADOPTION_YEARS = {
    "USA":2002,"Canada":2011,"UAE":2010,"Australia":2001,"Ireland":2020,
    "UK":2001,"India":2000,"Netherlands":2008,"Malaysia":2013,"Turkey":2008,
    "Italy":2009,"Poland":2006,"Dominica":2019,"Taiwan":2001,"UDRP":1999,
    "SouthAfrica":2006,"HongKong":2011,"SaudiArabia":2021,"Switzerland":2020,
    "Kazakhstan":2000,"Vietnam":2013,"Serbia":2011,"Estonia":2011,
    "Iceland":2000,"IsleOfMan":2001,"Slovenia":2009,"Kuwait":2014,
}

# UDRP-vs-country scores
udrp_scores = {}
for p in pairs:
    c1, c2 = p["country1"], p["country2"]
    mdcs = p["mdcs_result"]["mdcs"]
    if c1 == "UDRP":
        udrp_scores[c2] = mdcs
    elif c2 == "UDRP":
        udrp_scores[c1] = mdcs

rows_e = [(c, ADOPTION_YEARS[c], udrp_scores[c], KNOWN_MECHANISMS.get(c,"?"))
          for c in udrp_scores if c in ADOPTION_YEARS and c != "UDRP"]

years  = [r[1] for r in rows_e]
scores = [r[2] for r in rows_e]
slope, intercept, r_val, p_val, se = stats.linregress(years, scores)

print("=" * 60)
print("Track E — MDCS vs Adoption Year")
print("=" * 60)
print(f"\n  Pearson r = {r_val:.3f}  p = {p_val:.3f}  n = {len(rows_e)}")
print(f"  Slope = {slope:.4f} MDCS/year")
print(f"\n  {'Year':>4}  {'Country':<18} {'MDCS':>6}  {'Mech'}")
print("  " + "-"*50)
for c,yr,mdcs,mech in sorted(rows_e, key=lambda x: x[1]):
    flag = " ⚠" if mech=="judicial" else ""
    print(f"  {yr:>4}  {c:<18} {mdcs:>6.3f}  {mech}{flag}")

# ─────────────────────────────────────────────────────────────────
# Track G — Dimension Decomposition
# ─────────────────────────────────────────────────────────────────
DIMS = ["fe","ps","os","cc","nf"]
DIM_LONG = {"fe":"functional_equivalence","ps":"procedural_similarity",
            "os":"outcome_similarity","cc":"conceptual_coverage","nf":"normative_force"}
DIM_SHORT = {"fe":"FE","ps":"PS","os":"OS","cc":"CC","nf":"NF"}

dim_data = defaultdict(list)
for p in pairs:
    d = p["mdcs_result"].get("dimensions", {})
    for dim in DIMS:
        if dim in d and isinstance(d[dim], (int, float)):
            dim_data[dim].append(d[dim])

print("\n" + "=" * 60)
print("Track G — Dimension Decomposition")
print("=" * 60)
print(f"\n  {'Dim':>3}  {'weight':>7}  {'mean':>7}  {'median':>7}  {'std':>6}  {'corr w/ MDCS':>12}")
print("  " + "-"*55)

dim_means = {}
all_mdcs  = [p["mdcs_result"]["mdcs"] for p in pairs]

for dim in DIMS:
    vals = dim_data[dim]
    if not vals:
        continue
    long = DIM_LONG[dim]
    w = MDCS_WEIGHTS[long]
    mean_v = st.mean(vals)
    med_v  = st.median(vals)
    std_v  = st.stdev(vals)
    corr   = np.corrcoef(vals[:len(all_mdcs)], all_mdcs[:len(vals)])[0,1]
    dim_means[dim] = mean_v
    print(f"  {DIM_SHORT[dim]:>3}  {w:>7.2f}  {mean_v:>7.3f}  {med_v:>7.3f}  {std_v:>6.3f}  {corr:>12.3f}")

# Weight sensitivity
print(f"\n  Weight sensitivity (±bounds do not change tier ranking):")
for dim in DIMS:
    long = DIM_LONG[dim]
    lo, hi = WEIGHT_SENSITIVITY_BOUNDS[long]
    print(f"    {DIM_SHORT[dim]}: [{lo:.2f}, {hi:.2f}]  (base={MDCS_WEIGHTS[long]:.2f})")

# ─────────────────────────────────────────────────────────────────
# Track H — FPR Analysis
# ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("Track H — Semantic False Positive Rate (FPR) Analysis")
print("=" * 60)

fpr_pairs = [(p["country1"], p["country2"],
              p["mdcs_result"]["fpr"],
              p["mdcs_result"]["wang_cosine"],
              p["mdcs_result"]["mdcs"],
              p["mdcs_result"].get("is_semantic_false_positive", False),
              KNOWN_MECHANISMS.get(p["country1"],"?"),
              KNOWN_MECHANISMS.get(p["country2"],"?"))
             for p in pairs if "fpr" in p["mdcs_result"]]

flagged    = [x for x in fpr_pairs if x[5]]
unflagged  = [x for x in fpr_pairs if not x[5]]
guard_flagged   = [x for x in flagged if x[6] != x[7]]
no_guard_flagged = [x for x in flagged if x[6] == x[7]]

print(f"\n  Total pairs with FPR data: {len(fpr_pairs)}")
print(f"  Semantic FPR flagged: {len(flagged)} ({len(flagged)/len(fpr_pairs)*100:.1f}%)")
print(f"    of which cross-mechanism (guard also fired): {len(guard_flagged)}")
print(f"    of which same-mechanism (guard NOT fired):   {len(no_guard_flagged)}")

# FPR by mechanism pair type
mech_fpr = defaultdict(lambda: {"total":0,"flagged":0,"fpr_vals":[]})
for c1,c2,fpr_v,wang,mdcs,is_fpr,ma,mb in fpr_pairs:
    key = f"{ma}–{mb}" if ma <= mb else f"{mb}–{ma}"
    mech_fpr[key]["total"] += 1
    mech_fpr[key]["fpr_vals"].append(fpr_v)
    if is_fpr:
        mech_fpr[key]["flagged"] += 1

print(f"\n  FPR by mechanism pair type:")
print(f"  {'Type':<35} {'n':>5} {'flagged':>8} {'%':>6} {'mean FPR':>9}")
print("  " + "-"*65)
for key, v in sorted(mech_fpr.items()):
    pct = v["flagged"]/v["total"]*100
    mean_fpr = st.mean(v["fpr_vals"]) if v["fpr_vals"] else 0
    print(f"  {key:<35} {v['total']:>5} {v['flagged']:>8} {pct:>6.1f}%  {mean_fpr:>8.3f}")

print(f"\n  Top 20 highest FPR pairs:")
print(f"  {'Country1':15} {'Country2':15} {'wang_cos':>9} {'MDCS':>7} {'FPR':>7}")
print("  " + "-"*60)
for c1,c2,fpr_v,wang,mdcs,_,ma,mb in sorted(fpr_pairs, key=lambda x: -x[2])[:20]:
    print(f"  {c1:15} {c2:15} {wang:>9.3f} {mdcs:>7.3f} {fpr_v:>7.3f}")

# ─────────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 14))
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

# E1: MDCS vs adoption year scatter
ax_e = fig.add_subplot(gs[0, :2])
mech_colors = {"administrative":"#2196F3","judicial":"#FF5722","?":"gray"}
for c,yr,mdcs,mech in rows_e:
    ax_e.scatter(yr, mdcs, c=mech_colors.get(mech,"gray"), s=80, zorder=3,
                 alpha=0.85, edgecolors="white", linewidths=0.5)
    ax_e.annotate(c, (yr, mdcs), fontsize=6, xytext=(3,3), textcoords="offset points")
x_line = np.array([min(years)-1, max(years)+1])
ax_e.plot(x_line, slope*x_line + intercept, "k--", alpha=0.4, lw=1.5)
ax_e.set_xlabel("NDRP Adoption Year", fontsize=10)
ax_e.set_ylabel("MDCS vs UDRP", fontsize=10)
ax_e.set_title(f"Track E — Temporal Convergence (Pearson r={r_val:.3f}, p={p_val:.3f})", fontsize=11)
ax_e.set_ylim(0, 1.05)
for mech, col in mech_colors.items():
    ax_e.scatter([],[], c=col, label=mech, s=60)
ax_e.legend(fontsize=8)

# G1: Dimension means bar chart
ax_g = fig.add_subplot(gs[0, 2])
dim_labels = [DIM_SHORT[d] for d in DIMS if d in dim_means]
dim_vals   = [dim_means[d] for d in DIMS if d in dim_means]
dim_weights= [MDCS_WEIGHTS[DIM_LONG[d]] for d in DIMS if d in dim_means]
bars = ax_g.barh(dim_labels, dim_vals, color="#3F51B5", alpha=0.75)
ax_g.set_xlabel("Mean Score across all 351 pairs", fontsize=9)
ax_g.set_title("Track G — Mean Dimension Score", fontsize=11)
ax_g.set_xlim(0, 1)
for bar, w in zip(bars, dim_weights):
    ax_g.text(bar.get_width()+0.01, bar.get_y()+bar.get_height()/2,
              f"w={w:.2f}", va="center", fontsize=8)

# H1: FPR histogram
ax_h1 = fig.add_subplot(gs[1, 0])
fpr_vals_all = [x[2] for x in fpr_pairs]
ax_h1.hist(fpr_vals_all, bins=30, color="#9C27B0", alpha=0.7, edgecolor="white")
ax_h1.axvline(0.20, color="red", linestyle="--", lw=1.5, label="FPR threshold (0.20)")
ax_h1.set_xlabel("FPR Value (Wang cosine − MDCS)", fontsize=9)
ax_h1.set_ylabel("Count", fontsize=9)
ax_h1.set_title(f"Track H — FPR Distribution\n({len(flagged)} flagged / {len(fpr_pairs)} pairs)", fontsize=11)
ax_h1.legend(fontsize=8)

# H2: Wang cosine vs MDCS scatter
ax_h2 = fig.add_subplot(gs[1, 1])
wang_vals = [x[3] for x in fpr_pairs]
mdcs_vals = [x[4] for x in fpr_pairs]
colors_h  = ["#FF5722" if x[5] else "#2196F3" for x in fpr_pairs]
ax_h2.scatter(wang_vals, mdcs_vals, c=colors_h, alpha=0.5, s=20)
ax_h2.plot([0,1],[0,1],"k--",alpha=0.3,lw=1)
ax_h2.set_xlabel("Wang Cosine Similarity", fontsize=9)
ax_h2.set_ylabel("MALDCA MDCS", fontsize=9)
ax_h2.set_title("Track H — Wang Cosine vs MALDCA MDCS", fontsize=11)
ax_h2.scatter([],[],c="#FF5722",label="FPR flagged",s=40)
ax_h2.scatter([],[],c="#2196F3",label="Not flagged",s=40)
ax_h2.legend(fontsize=8)

# H3: FPR rate by mechanism type
ax_h3 = fig.add_subplot(gs[1, 2])
mkeys = [k for k in mech_fpr if mech_fpr[k]["total"] >= 3]
pcts  = [mech_fpr[k]["flagged"]/mech_fpr[k]["total"]*100 for k in mkeys]
ax_h3.barh(mkeys, pcts, color="#FF9800", alpha=0.8)
ax_h3.set_xlabel("% Pairs Flagged as FPR", fontsize=9)
ax_h3.set_title("Track H — FPR Rate by Mechanism Type", fontsize=11)
ax_h3.axvline(50, color="gray", linestyle="--", alpha=0.5)

plt.suptitle("MALDCA — Tracks E / G / H Analysis (n=351 pairs, 27 countries)",
             fontsize=14, fontweight="bold", y=1.01)

out_path = OUT / "track_egh_combined.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nSaved: {out_path}")
plt.close()

# ── Save summary JSON ──
summary = {
    "track_e": {"pearson_r": r_val, "p_value": p_val, "slope": slope,
                "n": len(rows_e),
                "udrp_scores": {c: s for c,_,s,_ in rows_e}},
    "track_g": {"dim_means": {DIM_SHORT[d]: v for d,v in dim_means.items()},
                "weights": {DIM_SHORT[d]: MDCS_WEIGHTS[DIM_LONG[d]] for d in DIMS}},
    "track_h": {"total_pairs": len(fpr_pairs), "flagged": len(flagged),
                "flag_rate_pct": len(flagged)/len(fpr_pairs)*100,
                "cross_mech_flagged": len(guard_flagged),
                "same_mech_flagged": len(no_guard_flagged)},
}
with open(OUT / "track_egh_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print(f"Saved: {OUT / 'track_egh_summary.json'}")

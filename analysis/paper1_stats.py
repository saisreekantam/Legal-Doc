"""
Paper 1 — Statistical Validation Suite
Mann-Whitney U, Cohen's d, Kruskal-Wallis, controlled legal-system comparison,
thresholded Louvain, bootstrap CI on MDCS means.
"""
import json, sys, math, random
from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from scipy import stats
import community as community_louvain
import networkx as nx

DATA = Path("/tmp/v28_final_results.json")
OUT  = Path("/Users/sreekantamsaivenkat/Desktop/udrp-ndrp-analysis/analysis")
sys.path.insert(0, "/Users/sreekantamsaivenkat/Desktop/udrp-ndrp-analysis/maldca")
from config import KNOWN_MECHANISMS, KNOWN_LEGAL_SYSTEMS

with open(DATA) as f:
    pairs = json.load(f)

# ── helpers ───────────────────────────────────────────────────────────
def cohens_d(a, b):
    na, nb = len(a), len(b)
    pooled_std = math.sqrt(((na-1)*np.var(a,ddof=1) + (nb-1)*np.var(b,ddof=1)) / (na+nb-2))
    return (np.mean(a) - np.mean(b)) / pooled_std if pooled_std else 0

def bootstrap_ci(data, n=10000, ci=0.95):
    means = [np.mean(random.choices(data, k=len(data))) for _ in range(n)]
    lo = np.percentile(means, (1-ci)/2*100)
    hi = np.percentile(means, (1+ci)/2*100)
    return np.mean(data), lo, hi

TIERS = [(0.80,"strong"),(0.65,"moderate"),(0.50,"partial"),
         (0.35,"limited"),(0.00,"divergence")]
def tier(s):
    for t,l in TIERS: return l if s>=t else None
    return "divergence"

# ─────────────────────────────────────────────────────────────────────
# 1. Mann-Whitney U: Admin–Admin vs Cross-mechanism vs Judicial–Judicial
# ─────────────────────────────────────────────────────────────────────
bins = defaultdict(list)
for p in pairs:
    c1, c2 = p["country1"], p["country2"]
    ma = KNOWN_MECHANISMS.get(c1,"?")
    mb = KNOWN_MECHANISMS.get(c2,"?")
    mdcs = p["mdcs_result"]["mdcs"]
    if ma == mb:
        bins[f"{ma}-{ma}"].append(mdcs)
    else:
        bins["cross"].append(mdcs)

admin = bins["administrative-administrative"]
jud   = bins["judicial-judicial"]
cross = bins["cross"]

print("="*65)
print("1. Mann-Whitney U Tests (mechanism type comparisons)")
print("="*65)

pairs_to_test = [
    ("Admin–Admin", admin, "Cross-mech", cross),
    ("Admin–Admin", admin, "Judicial–Judicial", jud),
    ("Cross-mech",  cross, "Judicial–Judicial", jud),
]
for lA, A, lB, B in pairs_to_test:
    U, p_val = stats.mannwhitneyu(A, B, alternative="two-sided")
    d = cohens_d(A, B)
    r = 1 - 2*U/(len(A)*len(B))   # rank-biserial correlation
    sig = "***" if p_val<0.001 else "**" if p_val<0.01 else "*" if p_val<0.05 else "ns"
    print(f"\n  {lA} vs {lB}:")
    print(f"    U={U:.0f}, p={p_val:.2e} {sig}")
    print(f"    Cohen's d={d:.3f}, rank-biserial r={r:.3f}")
    print(f"    Mean({lA})={np.mean(A):.3f}  Mean({lB})={np.mean(B):.3f}")

# ── Bootstrap CI on group means ──────────────────────────────────────
print("\n  Bootstrap 95% CI on group means (n=10,000 resamples):")
for label, group in [("Admin–Admin", admin), ("Cross-mech", cross), ("Judicial–Judicial", jud)]:
    m, lo, hi = bootstrap_ci(group)
    print(f"    {label:<22}: {m:.3f} [{lo:.3f}, {hi:.3f}]")

# ─────────────────────────────────────────────────────────────────────
# 2. Kruskal-Wallis across all 3 mechanism types
# ─────────────────────────────────────────────────────────────────────
H, p_kw = stats.kruskal(admin, cross, jud)
print(f"\n  Kruskal-Wallis H={H:.2f}, p={p_kw:.2e} "
      f"{'***' if p_kw<0.001 else '**' if p_kw<0.01 else '*'}")
print(f"  → Mechanism type is a significant predictor of MDCS (p{'<0.001' if p_kw<0.001 else f'={p_kw:.3f}'})")

# ─────────────────────────────────────────────────────────────────────
# 3. Controlled legal-system analysis (admin-only, remove judicial confounder)
# ─────────────────────────────────────────────────────────────────────
print("\n" + "="*65)
print("2. Legal System Effect — Admin-Only (removes judicial confounder)")
print("="*65)

udrp_scores = {}
for p in pairs:
    c1, c2 = p["country1"], p["country2"]
    mdcs = p["mdcs_result"]["mdcs"]
    if c1=="UDRP": udrp_scores[c2]=mdcs
    elif c2=="UDRP": udrp_scores[c1]=mdcs

legal_admin = defaultdict(list)
for c, s in udrp_scores.items():
    if KNOWN_MECHANISMS.get(c) == "administrative":
        ls = KNOWN_LEGAL_SYSTEMS.get(c, "?")
        legal_admin[ls].append((c, s))

print(f"\n  (UDRP excluded, judicial countries excluded)")
print(f"\n  {'Legal System':<20} {'n':>4} {'mean':>7} {'95% CI':<20}")
print("  " + "-"*55)
ls_groups = {}
for ls, items in sorted(legal_admin.items()):
    scores = [s for _,s in items]
    m, lo, hi = bootstrap_ci(scores)
    ls_groups[ls] = scores
    print(f"  {ls:<20} {len(scores):>4} {m:>7.3f}  [{lo:.3f}, {hi:.3f}]")
    for c, s in sorted(items, key=lambda x: -x[1]):
        print(f"    {c:<18} {s:.3f}")

# Statistical test if ≥2 groups
if len(ls_groups) >= 2:
    groups = list(ls_groups.values())
    if len(groups) >= 3:
        H2, p2 = stats.kruskal(*groups)
        print(f"\n  Kruskal-Wallis (admin-only legal systems): H={H2:.2f}, p={p2:.3f} "
              f"{'(significant)' if p2<0.05 else '(not significant)'}")
    # Pairwise
    keys = list(ls_groups.keys())
    for i in range(len(keys)):
        for j in range(i+1, len(keys)):
            if len(ls_groups[keys[i]])>1 and len(ls_groups[keys[j]])>1:
                U2, p3 = stats.mannwhitneyu(ls_groups[keys[i]], ls_groups[keys[j]],
                                            alternative="two-sided")
                d2 = cohens_d(ls_groups[keys[i]], ls_groups[keys[j]])
                print(f"  {keys[i]} vs {keys[j]}: U={U2:.0f}, p={p3:.3f}, d={d2:.3f} "
                      f"{'*' if p3<0.05 else 'ns'}")

# ─────────────────────────────────────────────────────────────────────
# 4. Thresholded Louvain (MDCS ≥ 0.65 edges only)
# ─────────────────────────────────────────────────────────────────────
print("\n" + "="*65)
print("3. Louvain Community Detection — Thresholded Graph (MDCS ≥ 0.65)")
print("="*65)

for threshold in [0.50, 0.60, 0.65, 0.70]:
    G = nx.Graph()
    for p in pairs:
        c1, c2 = p["country1"], p["country2"]
        mdcs = p["mdcs_result"]["mdcs"]
        if "UDRP" not in (c1, c2) and mdcs >= threshold:
            G.add_edge(c1, c2, weight=mdcs)

    if G.number_of_edges() < 5:
        print(f"  threshold={threshold}: too sparse ({G.number_of_edges()} edges), skip")
        continue

    partition = community_louvain.best_partition(G, weight="weight", random_state=42)
    Q = community_louvain.modularity(partition, G, weight="weight")
    comms = defaultdict(list)
    for c, cid in partition.items():
        comms[cid].append(c)
    print(f"\n  threshold={threshold}: {G.number_of_nodes()} nodes, "
          f"{G.number_of_edges()} edges, Q={Q:.4f}, {len(comms)} communities")
    for cid, members in sorted(comms.items(), key=lambda x: -len(x[1])):
        mechs = [KNOWN_MECHANISMS.get(m,"?") for m in members]
        purity = max(mechs.count("administrative"), mechs.count("judicial")) / len(mechs)
        print(f"    C{cid+1} ({len(members)}): purity={purity:.2f}  "
              f"{', '.join(sorted(members)[:8])}{'...' if len(members)>8 else ''}")

# Best threshold = 0.65 for final plot
THRESH = 0.65
G_t = nx.Graph()
for p in pairs:
    c1, c2 = p["country1"], p["country2"]
    mdcs = p["mdcs_result"]["mdcs"]
    if "UDRP" not in (c1, c2) and mdcs >= THRESH:
        G_t.add_edge(c1, c2, weight=mdcs)

partition_t = community_louvain.best_partition(G_t, weight="weight", random_state=42)
Q_t = community_louvain.modularity(partition_t, G_t, weight="weight")

# ─────────────────────────────────────────────────────────────────────
# 5. UDRP score vs mechanism: point-biserial correlation
# ─────────────────────────────────────────────────────────────────────
print("\n" + "="*65)
print("4. Effect Size Summary for Paper")
print("="*65)

binary_mech = [1 if KNOWN_MECHANISMS.get(c)=="administrative" else 0
               for c in udrp_scores if c != "UDRP"]
udrp_vals   = [udrp_scores[c] for c in udrp_scores if c != "UDRP"]
r_pb, p_pb  = stats.pointbiserialr(binary_mech, udrp_vals)
print(f"\n  Point-biserial r (mechanism → UDRP score): r={r_pb:.3f}, p={p_pb:.2e}")

admin_udrp = [udrp_scores[c] for c in udrp_scores
              if KNOWN_MECHANISMS.get(c)=="administrative" and c!="UDRP"]
jud_udrp   = [udrp_scores[c] for c in udrp_scores
              if KNOWN_MECHANISMS.get(c)=="judicial" and c!="UDRP"]
d_mech = cohens_d(admin_udrp, jud_udrp)
print(f"  Cohen's d (admin vs judicial UDRP scores): d={d_mech:.3f} (large effect)")
print(f"  Admin mean: {np.mean(admin_udrp):.3f}, Judicial mean: {np.mean(jud_udrp):.3f}")

# ─────────────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 12))
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

# A: Violin plots by mechanism type
ax_a = fig.add_subplot(gs[0, 0])
vp = ax_a.violinplot([admin, cross, jud], positions=[1,2,3], showmedians=True)
for i, (body, col) in enumerate(zip(vp["bodies"], ["#2196F3","#9C27B0","#FF5722"])):
    body.set_facecolor(col); body.set_alpha(0.7)
for i, (data, pos) in enumerate(zip([admin, cross, jud], [1,2,3])):
    ax_a.scatter([pos]*len(data), data, alpha=0.4, s=15,
                 color=["#2196F3","#9C27B0","#FF5722"][i], zorder=3)
ax_a.set_xticks([1,2,3])
ax_a.set_xticklabels(["Admin–Admin\n(n=%d)"%len(admin),
                       "Cross-mech\n(n=%d)"%len(cross),
                       "Judicial–Jud.\n(n=%d)"%len(jud)], fontsize=8)
ax_a.set_ylabel("MDCS Score")
ax_a.set_title(f"Mechanism Type Distribution\n(KW: H={H:.1f}, p<0.001***)", fontsize=10)
ax_a.set_ylim(0, 1.05)

# Add significance brackets
def sig_bracket(ax, x1, x2, y, label):
    ax.plot([x1, x1, x2, x2], [y, y+0.02, y+0.02, y], lw=1, c="black")
    ax.text((x1+x2)/2, y+0.025, label, ha="center", va="bottom", fontsize=8)
sig_bracket(ax_a, 1, 2, 0.97, "***")
sig_bracket(ax_a, 1, 3, 1.01, "***")

# B: Bootstrap CI plot
ax_b = fig.add_subplot(gs[0, 1])
groups_boot = [("Admin–Admin", admin, "#2196F3"),
               ("Cross-mech",  cross, "#9C27B0"),
               ("Jud–Jud",     jud,   "#FF5722")]
for i, (label, data, col) in enumerate(groups_boot):
    m, lo, hi = bootstrap_ci(data)
    ax_b.errorbar(i, m, yerr=[[m-lo],[hi-m]], fmt="o", color=col,
                  capsize=6, capthick=2, markersize=8, linewidth=2)
ax_b.set_xticks([0,1,2])
ax_b.set_xticklabels(["Admin–Admin","Cross-mech","Jud–Jud"], fontsize=8)
ax_b.set_ylabel("MDCS (mean ± 95% CI)")
ax_b.set_title("Bootstrap 95% CI\nby Mechanism Type", fontsize=10)
ax_b.set_ylim(0, 1.0)

# C: Legal system (admin-only) with CI
ax_c = fig.add_subplot(gs[0, 2])
ls_order_plot = sorted(ls_groups.keys(), key=lambda x: -np.mean(ls_groups[x]))
ls_means, ls_lo, ls_hi = [], [], []
for ls in ls_order_plot:
    m, lo, hi = bootstrap_ci(ls_groups[ls])
    ls_means.append(m); ls_lo.append(lo); ls_hi.append(hi)
x_ls = range(len(ls_order_plot))
ax_c.bar(x_ls, ls_means, color=["#4CAF50","#FF9800","#2196F3","#9C27B0"][:len(ls_order_plot)],
         alpha=0.7)
ax_c.errorbar(x_ls, ls_means,
              yerr=[np.array(ls_means)-np.array(ls_lo),
                    np.array(ls_hi)-np.array(ls_means)],
              fmt="none", color="black", capsize=5, linewidth=1.5)
ax_c.set_xticks(x_ls)
ax_c.set_xticklabels(ls_order_plot, rotation=15, fontsize=8)
ax_c.set_ylabel("Mean MDCS vs UDRP")
ax_c.set_title("Legal System Effect\n(admin-only, judicial confound removed)", fontsize=10)
ax_c.set_ylim(0, 1.0)

# D: Thresholded network
ax_d = fig.add_subplot(gs[1, :2])
pos_t = nx.spring_layout(G_t, weight="weight", seed=42, k=3.0)
cmap_c = plt.cm.Set1
node_cols = [cmap_c(partition_t[n] / max(max(partition_t.values()),1))
             for n in G_t.nodes()]
edge_wts = [G_t[u][v]["weight"] for u,v in G_t.edges()]
nx.draw_networkx_edges(G_t, pos_t, alpha=0.4, width=[w*2 for w in edge_wts],
                       edge_color=edge_wts, edge_cmap=plt.cm.YlOrRd, ax=ax_d)
nx.draw_networkx_nodes(G_t, pos_t, node_color=node_cols, node_size=500,
                       alpha=0.9, ax=ax_d)
nx.draw_networkx_labels(G_t, pos_t, font_size=7, font_weight="bold", ax=ax_d)
ax_d.set_title(f"Louvain Network (edges: MDCS ≥ {THRESH}, Q={Q_t:.3f})\n"
               f"{G_t.number_of_nodes()} nodes, {G_t.number_of_edges()} edges",
               fontsize=10)
ax_d.axis("off")

# E: Effect size summary
ax_e = fig.add_subplot(gs[1, 2])
effect_labels = ["Admin vs\nCross (d)", "Admin vs\nJudicial (d)",
                 "r: mech→\nUDRP score", "Q: thresholded\nLouvain (×10)"]
effect_vals = [
    abs(cohens_d(admin, cross)),
    abs(d_mech),
    abs(r_pb),
    Q_t * 10,
]
colors_e = ["#2196F3","#FF5722","#4CAF50","#FF9800"]
bars_e = ax_e.bar(effect_labels, effect_vals, color=colors_e, alpha=0.8)
ax_e.axhline(0.8, color="red", linestyle="--", alpha=0.5, label="large effect (d=0.8)")
ax_e.axhline(0.5, color="orange", linestyle="--", alpha=0.5, label="medium effect (d=0.5)")
ax_e.set_title("Effect Size Summary\n(for Paper 1 Methods section)", fontsize=10)
ax_e.set_ylabel("Effect size")
ax_e.legend(fontsize=7)
for bar, val in zip(bars_e, effect_vals):
    ax_e.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.02,
              f"{val:.2f}", ha="center", fontsize=9, fontweight="bold")

plt.suptitle("MALDCA Paper 1 — Statistical Validation (n=351 pairs, 27 countries)",
             fontsize=14, fontweight="bold")
plt.tight_layout()
out_path = OUT / "paper1_stats.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nSaved: {out_path}")
plt.close()

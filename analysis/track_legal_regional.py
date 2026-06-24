"""
Legal System × Language × Regional Analysis
- Does civil/common law predict convergence?
- Does document language matter?
- Regional clustering patterns
"""
import json, sys, statistics as st
from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np

DATA = Path("/tmp/v28_final_results.json")
OUT  = Path("/Users/sreekantamsaivenkat/Desktop/udrp-ndrp-analysis/analysis")
sys.path.insert(0, "/Users/sreekantamsaivenkat/Desktop/udrp-ndrp-analysis/maldca")
from config import KNOWN_MECHANISMS, KNOWN_LEGAL_SYSTEMS, KNOWN_LANGUAGES

with open(DATA) as f:
    pairs = json.load(f)

# ── UDRP scores per country ──────────────────────────────────────────
udrp = {}
for p in pairs:
    c1, c2 = p["country1"], p["country2"]
    mdcs = p["mdcs_result"]["mdcs"]
    if c1 == "UDRP": udrp[c2] = mdcs
    elif c2 == "UDRP": udrp[c1] = mdcs

# ── 1. Legal System Analysis ─────────────────────────────────────────
print("="*65)
print("Legal System vs UDRP Convergence")
print("="*65)

legal_bins = defaultdict(list)
for c, score in udrp.items():
    ls = KNOWN_LEGAL_SYSTEMS.get(c, "?")
    legal_bins[ls].append((c, score))

for ls, items in sorted(legal_bins.items()):
    scores = [s for _, s in items]
    mech_flags = [KNOWN_MECHANISMS.get(c, "?") for c, _ in items]
    print(f"\n  {ls.upper()} (n={len(scores)}):")
    print(f"    mean={st.mean(scores):.3f}  median={st.median(scores):.3f}  "
          f"std={st.stdev(scores) if len(scores)>1 else 0:.3f}")
    for c, s in sorted(items, key=lambda x: -x[1]):
        mech = KNOWN_MECHANISMS.get(c, "?")
        flag = " ⚠judicial" if mech == "judicial" else ""
        print(f"      {c:<18} {s:.3f}{flag}")

# ── 2. Language Analysis ─────────────────────────────────────────────
print("\n" + "="*65)
print("Document Language vs UDRP Convergence (admin-mechanism only)")
print("="*65)

lang_bins = defaultdict(list)
for c, score in udrp.items():
    if KNOWN_MECHANISMS.get(c) == "administrative":
        lang = KNOWN_LANGUAGES.get(c, "?")
        lang_bins[lang].append((c, score))

for lang, items in sorted(lang_bins.items(), key=lambda x: -st.mean([s for _, s in x[1]])):
    scores = [s for _, s in items]
    print(f"\n  Language '{lang}' (n={len(scores)}, mean={st.mean(scores):.3f}):")
    for c, s in sorted(items, key=lambda x: -x[1]):
        print(f"    {c:<18} {s:.3f}")

# Translation penalty check: non-English vs English admin
en_scores = [s for c, s in udrp.items()
             if KNOWN_LANGUAGES.get(c) in ("en","en-gb","en-us")
             and KNOWN_MECHANISMS.get(c) == "administrative"]
nonen_scores = [s for c, s in udrp.items()
                if KNOWN_LANGUAGES.get(c) not in ("en","en-gb","en-us","?")
                and KNOWN_MECHANISMS.get(c) == "administrative"]

print(f"\n  English-language admin NDRPs: mean={st.mean(en_scores):.3f} (n={len(en_scores)})")
print(f"  Non-English admin NDRPs:      mean={st.mean(nonen_scores):.3f} (n={len(nonen_scores)})")
diff = st.mean(en_scores) - st.mean(nonen_scores)
print(f"  Difference: {diff:+.3f} ({'English higher' if diff>0 else 'Non-English higher'})")

# ── 3. Regional Analysis ─────────────────────────────────────────────
REGIONS = {
    "North America":   ["USA","Canada"],
    "Europe":          ["UK","Ireland","Netherlands","Italy","Poland","Switzerland",
                        "Serbia","Estonia","Iceland","IsleOfMan","Slovenia"],
    "Asia-Pacific":    ["Australia","Taiwan","HongKong","India","Malaysia",
                        "Vietnam","Kazakhstan"],
    "Middle East":     ["UAE","SaudiArabia","Kuwait"],
    "Africa":          ["SouthAfrica"],
    "Latin America":   ["Dominica"],
    "Other":           ["Turkey"],
}

print("\n" + "="*65)
print("Regional UDRP Convergence Analysis")
print("="*65)

region_data = {}
for region, countries in REGIONS.items():
    scores = [udrp[c] for c in countries if c in udrp]
    mechs  = [KNOWN_MECHANISMS.get(c,"?") for c in countries if c in udrp]
    n_admin = mechs.count("administrative")
    n_jud   = mechs.count("judicial")
    if scores:
        region_data[region] = {
            "mean": st.mean(scores), "n": len(scores),
            "n_admin": n_admin, "n_judicial": n_jud,
            "countries": [(c, udrp[c]) for c in countries if c in udrp]
        }
        print(f"\n  {region} (n={len(scores)}, admin={n_admin}, judicial={n_jud}):")
        print(f"    mean MDCS={st.mean(scores):.3f}")
        for c, s in sorted(region_data[region]["countries"], key=lambda x: -x[1]):
            flag = " ⚠" if KNOWN_MECHANISMS.get(c)=="judicial" else ""
            print(f"      {c:<18} {s:.3f}{flag}")

# ── Plots ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# Plot 1: Legal system box
ls_order = ["common_law","civil_law","mixed","administrative"]
ls_labels = ["Common Law","Civil Law","Mixed","Admin. (UDRP)"]
ls_data   = [[s for _, s in legal_bins.get(ls, [])] for ls in ls_order]
ls_data_clean = [d for d in ls_data if d]
ls_labels_clean = [l for l, d in zip(ls_labels, ls_data) if d]

bp = axes[0].boxplot(ls_data_clean, labels=ls_labels_clean, patch_artist=True,
                     medianprops=dict(color="black", linewidth=2))
colors_ls = ["#4CAF50","#2196F3","#FF9800","#9C27B0"]
for patch, col in zip(bp["boxes"], colors_ls):
    patch.set_facecolor(col); patch.set_alpha(0.7)
axes[0].set_title("UDRP Convergence by Legal System", fontsize=11)
axes[0].set_ylabel("MDCS vs UDRP")
axes[0].set_ylim(0, 1.05)
axes[0].axhline(0.65, color="gray", linestyle="--", alpha=0.5)

# Add individual points
for i, (data, label) in enumerate(zip(ls_data_clean, ls_labels_clean), 1):
    axes[0].scatter([i]*len(data), data, alpha=0.6, zorder=3, s=40, color="black")

# Plot 2: Language bar
lang_means = {lang: st.mean([s for _,s in items])
              for lang, items in lang_bins.items() if items}
lang_sorted = sorted(lang_means.items(), key=lambda x: -x[1])
lang_labels = [f"{l}\n(n={len(lang_bins[l])})" for l, _ in lang_sorted]
axes[1].bar(lang_labels, [v for _, v in lang_sorted],
            color="#3F51B5", alpha=0.8)
axes[1].set_title("UDRP Convergence by Document Language\n(admin NDRPs only)", fontsize=11)
axes[1].set_ylabel("Mean MDCS vs UDRP")
axes[1].set_ylim(0, 1.0)
axes[1].axhline(0.65, color="gray", linestyle="--", alpha=0.5, label="moderate threshold")

# Plot 3: Regional bar
reg_sorted = sorted(region_data.items(), key=lambda x: -x[1]["mean"])
reg_labels = [f"{r}\n(n={v['n']})" for r, v in reg_sorted]
reg_vals   = [v["mean"] for _, v in reg_sorted]
bar_colors = ["#FF5722" if v["n_judicial"] > v["n_admin"] else "#2196F3"
              for _, v in reg_sorted]
axes[2].bar(reg_labels, reg_vals, color=bar_colors, alpha=0.8)
axes[2].set_title("UDRP Convergence by Region\n(blue=admin-dominant, red=judicial-dominant)", fontsize=11)
axes[2].set_ylabel("Mean MDCS vs UDRP")
axes[2].set_ylim(0, 1.0)
axes[2].axhline(0.65, color="gray", linestyle="--", alpha=0.5)
plt.setp(axes[2].xaxis.get_majorticklabels(), fontsize=7)

plt.suptitle("Legal System / Language / Regional Analysis — MALDCA (n=351 pairs)",
             fontsize=13, fontweight="bold")
plt.tight_layout()
out_path = OUT / "track_legal_regional.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nSaved: {out_path}")
plt.close()

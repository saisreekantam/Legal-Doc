"""
Track — Dimension Radar Charts per country + FE Attribute Breakdown
Shows which specific UDRP attributes each country matches/misses.
"""
import json, sys, math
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

# ── Pull country vs UDRP dimension profiles ───────────────────────────
udrp_dim = {}   # country → {fe, ps, os, cc, nf}
udrp_fe  = {}   # country → {attribute → score}

for p in pairs:
    c1, c2 = p["country1"], p["country2"]
    d = p["mdcs_result"]
    if c1 == "UDRP" or c2 == "UDRP":
        country = c2 if c1 == "UDRP" else c1
        udrp_dim[country] = d.get("dimensions", {})
        fe_detail = d.get("dimension_detail", {}).get("fe", {})
        udrp_fe[country] = fe_detail

# ── FE Attribute Breakdown Table ──────────────────────────────────────
FE_ATTRS = [
    "dispute_provider_type",
    "three_element_conjunctive_test",
    "binding_on_registrar",
    "mandatory_submission_for_registrant",
    "complainant_must_have_trademark",
    "panel_decides",
    "arbitration_rules_apply",
    "scope_ccTLD_only",
]
FE_SHORT = {
    "dispute_provider_type":               "Provider Type",
    "three_element_conjunctive_test":      "3-Element Test",
    "binding_on_registrar":                "Binding on Registrar",
    "mandatory_submission_for_registrant": "Mandatory Submission",
    "complainant_must_have_trademark":     "Trademark Req.",
    "panel_decides":                       "Panel Decides",
    "arbitration_rules_apply":             "Arbitration Rules",
    "scope_ccTLD_only":                    "ccTLD Scope Only",
}

print("="*90)
print("FE Attribute Scores per Country vs UDRP")
print("="*90)
header = f"{'Country':<18}" + "".join(f" {FE_SHORT[a][:10]:>10}" for a in FE_ATTRS) + "  FE"
print(header)
print("-"*90)

countries_sorted = sorted(udrp_dim.keys(), key=lambda c: -udrp_dim[c].get("fe", 0))
for c in countries_sorted:
    fe_attrs = udrp_fe.get(c, {})
    fe_score = udrp_dim[c].get("fe", 0)
    row = f"{c:<18}"
    for attr in FE_ATTRS:
        val = fe_attrs.get(attr, "?")
        if isinstance(val, float):
            sym = "✓" if val >= 0.8 else ("~" if val >= 0.4 else "✗")
            row += f" {sym:>10}"
        else:
            row += f" {'?':>10}"
    mech = KNOWN_MECHANISMS.get(c, "?")
    flag = " ⚠" if mech == "judicial" else ""
    print(f"{row}  {fe_score:.2f}{flag}")

# ── Attribute Adoption Rate across all 26 NDRPs ───────────────────────
print("\n" + "="*65)
print("FE Attribute Adoption Rate (% of 26 NDRPs scoring ≥0.8)")
print("="*65)
attr_rates = {}
for attr in FE_ATTRS:
    scores = [udrp_fe.get(c, {}).get(attr, 0) for c in udrp_dim if c != "UDRP"]
    scores_num = [s for s in scores if isinstance(s, (int, float))]
    rate = sum(1 for s in scores_num if s >= 0.8) / len(scores_num) * 100 if scores_num else 0
    attr_rates[attr] = rate
    bar = "█" * int(rate / 5)
    print(f"  {FE_SHORT[attr]:<30}  {rate:>5.1f}%  {bar}")

# ── Radar Plot: sample of key countries ───────────────────────────────
DIM_LABELS = ["FE", "PS", "OS", "CC", "NF"]
DIMS       = ["fe", "ps", "os", "cc", "nf"]

highlight_countries = ["SaudiArabia", "Australia", "India", "Poland",
                       "Vietnam", "Kazakhstan", "Switzerland", "IsleOfMan"]
highlight_countries = [c for c in highlight_countries if c in udrp_dim]

n_cats = len(DIMS)
angles = [2 * math.pi * i / n_cats for i in range(n_cats)]
angles += angles[:1]

fig, axes = plt.subplots(2, 4, figsize=(20, 10),
                         subplot_kw=dict(polar=True))
axes = axes.flatten()

cmap = plt.cm.tab10
for ax_i, (c, ax) in enumerate(zip(highlight_countries, axes)):
    vals = [udrp_dim[c].get(d, 0) for d in DIMS]
    vals += vals[:1]
    color = "#FF5722" if KNOWN_MECHANISMS.get(c) == "judicial" else cmap(ax_i / 8)

    ax.plot(angles, vals, color=color, linewidth=2)
    ax.fill(angles, vals, color=color, alpha=0.25)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(DIM_LABELS, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.50, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.5", "0.75", "1.0"], fontsize=6)
    mdcs = udrp_dim[c].get("fe", 0)
    mech = KNOWN_MECHANISMS.get(c, "?")
    ax.set_title(f"{c}\n(FE={mdcs:.2f}, {mech})", fontsize=9, pad=10,
                 color="#FF5722" if mech == "judicial" else "black")

plt.suptitle("MALDCA Dimension Profiles vs UDRP — Selected Countries\n(radars show FE/PS/OS/CC/NF scores)",
             fontsize=13, fontweight="bold")
plt.tight_layout()
out_path = OUT / "radar_dimension_profiles.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nSaved: {out_path}")
plt.close()

# ── FE Attribute Heatmap ──────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 10))
attr_matrix = np.zeros((len(countries_sorted), len(FE_ATTRS)))
for i, c in enumerate(countries_sorted):
    for j, attr in enumerate(FE_ATTRS):
        val = udrp_fe.get(c, {}).get(attr, 0)
        attr_matrix[i, j] = val if isinstance(val, (int, float)) else 0

cmap2 = plt.cm.RdYlGn
im = ax.imshow(attr_matrix, cmap=cmap2, vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(len(FE_ATTRS)))
ax.set_yticks(range(len(countries_sorted)))
ax.set_xticklabels([FE_SHORT[a] for a in FE_ATTRS], rotation=30, ha="right", fontsize=9)
ax.set_yticklabels([f"{c} ({udrp_dim[c].get('fe',0):.2f})" for c in countries_sorted],
                   fontsize=8)
for i in range(len(countries_sorted)):
    for j in range(len(FE_ATTRS)):
        val = attr_matrix[i, j]
        text_color = "black" if 0.3 < val < 0.75 else "white"
        ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                fontsize=7, color=text_color)

# Mark judicial countries
for i, c in enumerate(countries_sorted):
    if KNOWN_MECHANISMS.get(c) == "judicial":
        ax.text(-0.7, i, "⚠", ha="center", va="center", fontsize=9, color="#FF5722")

plt.colorbar(im, ax=ax, label="Attribute Score (0=absent, 1=present)", shrink=0.6)
ax.set_title("FE Attribute Scores per Country vs UDRP (sorted by FE score)",
             fontsize=12, fontweight="bold", pad=15)
plt.tight_layout()
out_path = OUT / "fe_attribute_heatmap.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"Saved: {out_path}")
plt.close()

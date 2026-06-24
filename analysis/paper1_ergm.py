"""
Paper 1 — Network Regression (Dyadic ERGM-equivalent) + Reform Roadmap
======================================================================
Two missing Paper 1 pieces:

A) Multivariate dyadic regression: simultaneously control all confounders
   (mechanism, legal system, region, language, year) to confirm mechanism
   is the dominant predictor after adjustment.

B) 3-tier UDRP reform roadmap: which countries need which changes,
   derived from FE attribute gap analysis.
"""
import json, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

try:
    import statsmodels.api as sm
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    HAS_SM = True
except ImportError:
    HAS_SM = False
    print("WARNING: statsmodels not found; regression table will be skipped.")
    print("Install: pip install statsmodels")

DATA = Path("/tmp/v28_final_results.json")
OUT  = Path("/Users/sreekantamsaivenkat/Desktop/udrp-ndrp-analysis/analysis")
sys.path.insert(0, "/Users/sreekantamsaivenkat/Desktop/udrp-ndrp-analysis/maldca")
from config import KNOWN_MECHANISMS

with open(DATA) as f:
    pairs = json.load(f)

# ── Country metadata for dyadic covariates ─────────────────────────────────
LEGAL_SYS = {
    "Australia":"common","Canada":"common","Dominica":"common","HongKong":"common",
    "India":"common","Ireland":"common","IsleOfMan":"common","Kazakhstan":"civil",
    "Kuwait":"civil","Malaysia":"common","Netherlands":"civil","Poland":"civil",
    "SaudiArabia":"civil","Serbia":"civil","Slovenia":"civil","SouthAfrica":"mixed",
    "Switzerland":"civil","Taiwan":"civil","Turkey":"civil","UAE":"civil",
    "UK":"common","USA":"common","UDRP":"common","Estonia":"civil","Iceland":"civil",
    "Italy":"civil","Vietnam":"civil",
}
REGION = {
    "Australia":"Asia-Pacific","Canada":"North-America","Dominica":"Caribbean",
    "Estonia":"Europe","HongKong":"Asia-Pacific","Iceland":"Europe","India":"Asia-Pacific",
    "Ireland":"Europe","IsleOfMan":"Europe","Italy":"Europe","Kazakhstan":"Central-Asia",
    "Kuwait":"Middle-East","Malaysia":"Asia-Pacific","Netherlands":"Europe","Poland":"Europe",
    "SaudiArabia":"Middle-East","Serbia":"Europe","Slovenia":"Europe",
    "SouthAfrica":"Africa","Switzerland":"Europe","Taiwan":"Asia-Pacific","Turkey":"Europe",
    "UAE":"Middle-East","UK":"Europe","USA":"North-America","Vietnam":"Asia-Pacific",
    "UDRP":"Global",
}
ADOPT_YEAR = {
    "UDRP":1999,"Australia":2002,"Canada":2000,"Dominica":2019,"Estonia":2010,
    "HongKong":2000,"Iceland":2010,"India":2005,"Ireland":2003,"IsleOfMan":2012,
    "Italy":2018,"Kazakhstan":2005,"Kuwait":2015,"Malaysia":2008,"Netherlands":2008,
    "Poland":2011,"SaudiArabia":2012,"Serbia":2011,"Slovenia":2011,
    "SouthAfrica":2006,"Switzerland":2004,"Taiwan":2001,"Turkey":2013,
    "UAE":2013,"UK":2001,"USA":2002,"Vietnam":2008,
}
LANG_PRIMARY = {
    "UDRP":"en","Australia":"en","Canada":"en","Dominica":"en","Estonia":"et",
    "HongKong":"en","Iceland":"is","India":"en","Ireland":"en","IsleOfMan":"en",
    "Italy":"it","Kazakhstan":"en","Kuwait":"ar","Malaysia":"en","Netherlands":"nl",
    "Poland":"pl","SaudiArabia":"ar","Serbia":"sr","Slovenia":"sl","SouthAfrica":"en",
    "Switzerland":"de","Taiwan":"zh","Turkey":"tr","UAE":"ar","UK":"en","USA":"en",
    "Vietnam":"vi",
}

# ─────────────────────────────────────────────────────────────────────────────
# A. Dyadic Regression (OLS with heteroskedasticity-robust SE)
# ─────────────────────────────────────────────────────────────────────────────
print("="*80)
print("A. Dyadic Regression: Predictors of MDCS (n=351 pairs)")
print("="*80)

rows = []
for p in pairs:
    c1, c2 = p["country1"], p["country2"]
    mdcs = p["mdcs_result"]["mdcs"]

    same_mech    = int(KNOWN_MECHANISMS.get(c1) == KNOWN_MECHANISMS.get(c2))
    both_admin   = int(KNOWN_MECHANISMS.get(c1) == "administrative"
                       and KNOWN_MECHANISMS.get(c2) == "administrative")
    same_legal   = int(LEGAL_SYS.get(c1) == LEGAL_SYS.get(c2))
    same_region  = int(REGION.get(c1) == REGION.get(c2))
    same_lang    = int(LANG_PRIMARY.get(c1) == LANG_PRIMARY.get(c2))
    year_diff    = abs(ADOPT_YEAR.get(c1, 2005) - ADOPT_YEAR.get(c2, 2005))
    both_common  = int(LEGAL_SYS.get(c1) == "common" and LEGAL_SYS.get(c2) == "common")
    both_civil   = int(LEGAL_SYS.get(c1) == "civil"  and LEGAL_SYS.get(c2) == "civil")

    rows.append({
        "mdcs": mdcs, "both_admin": both_admin, "same_mech": same_mech,
        "same_legal": same_legal, "same_region": same_region,
        "same_lang": same_lang, "year_diff": year_diff,
        "both_common": both_common, "both_civil": both_civil,
    })

mdcs_arr        = np.array([r["mdcs"]        for r in rows])
both_admin_arr  = np.array([r["both_admin"]   for r in rows])
same_legal_arr  = np.array([r["same_legal"]   for r in rows])
same_region_arr = np.array([r["same_region"]  for r in rows])
same_lang_arr   = np.array([r["same_lang"]    for r in rows])
year_diff_arr   = np.array([r["year_diff"]    for r in rows]) / 20.0  # normalize

# Model 1: mechanism only (baseline)
# Model 2: mechanism + legal system + region + language + year
X_m1 = sm.add_constant(both_admin_arr) if HAS_SM else None
X_m2 = np.column_stack([
    np.ones(len(rows)),
    both_admin_arr,
    same_legal_arr,
    same_region_arr,
    same_lang_arr,
    year_diff_arr,
])

if HAS_SM:
    m1 = sm.OLS(mdcs_arr, sm.add_constant(both_admin_arr)).fit(cov_type="HC3")
    m2 = sm.OLS(mdcs_arr, sm.add_constant(
        np.column_stack([both_admin_arr, same_legal_arr,
                          same_region_arr, same_lang_arr, year_diff_arr])
    )).fit(cov_type="HC3")

    print(f"\n  Model 1 — Mechanism only (both_admin)")
    print(f"  R²={m1.rsquared:.3f}, adj. R²={m1.rsquared_adj:.3f}, "
          f"F={m1.fvalue:.1f}, p={m1.f_pvalue:.2e}")
    print(f"\n  {'Variable':<28} {'β':>8} {'SE':>8} {'t':>8} {'p':>10}")
    print("  " + "-"*65)
    varnames_m1 = ["(Intercept)", "Both admin-panel"]
    for vn, coef, se, tv, pv in zip(varnames_m1, m1.params, m1.bse, m1.tvalues, m1.pvalues):
        sig = "***" if pv < 0.001 else "**" if pv < 0.01 else "*" if pv < 0.05 else ""
        print(f"  {vn:<28} {coef:>8.4f} {se:>8.4f} {tv:>8.3f} {pv:>10.4e} {sig}")

    print(f"\n  Model 2 — Full model (mechanism + confounders)")
    print(f"  R²={m2.rsquared:.3f}, adj. R²={m2.rsquared_adj:.3f}, "
          f"F={m2.fvalue:.1f}, p={m2.f_pvalue:.2e}")
    print(f"\n  {'Variable':<28} {'β':>8} {'SE':>8} {'t':>8} {'p':>10}")
    print("  " + "-"*65)
    varnames_m2 = ["(Intercept)", "Both admin-panel (**)",
                   "Same legal system", "Same region",
                   "Same language", "Year diff (norm.)"]
    for vn, coef, se, tv, pv in zip(varnames_m2, m2.params, m2.bse, m2.tvalues, m2.pvalues):
        sig = "***" if pv < 0.001 else "**" if pv < 0.01 else "*" if pv < 0.05 else ""
        print(f"  {vn:<28} {coef:>8.4f} {se:>8.4f} {tv:>8.3f} {pv:>10.4e} {sig}")

    # Partial R² for mechanism after removing all other predictors
    m_no_mech = sm.OLS(mdcs_arr, sm.add_constant(
        np.column_stack([same_legal_arr, same_region_arr, same_lang_arr, year_diff_arr])
    )).fit(cov_type="HC3")
    partial_r2_mech = (m2.rsquared - m_no_mech.rsquared) / (1 - m_no_mech.rsquared)
    print(f"\n  Partial R² for mechanism (controlling all other vars): {partial_r2_mech:.4f}")
    print(f"  → Mechanism explains {partial_r2_mech*100:.1f}% of residual variance after")
    print(f"    controlling for legal system, region, language, and adoption year.")

else:
    # Fallback: manual OLS
    print("\n  (statsmodels not available — computing manual OLS)")
    X = X_m2; y = mdcs_arr
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    y_hat = X @ beta
    ss_res = np.sum((y - y_hat)**2)
    ss_tot = np.sum((y - y.mean())**2)
    r2 = 1 - ss_res / ss_tot
    n, k = X.shape
    r2_adj = 1 - (1-r2)*(n-1)/(n-k-1)
    print(f"\n  Full model: R²={r2:.3f}, adj. R²={r2_adj:.3f}")
    varnames_m2 = ["(Intercept)", "Both admin-panel", "Same legal system",
                   "Same region", "Same language", "Year diff (norm.)"]
    for vn, b in zip(varnames_m2, beta):
        print(f"  {vn:<28}  β={b:>8.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# B. 3-Tier UDRP Reform Roadmap
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{'='*80}")
print("B. 3-Tier UDRP Reform Roadmap")
print("="*80)

# UDRP scores per country
udrp_scores = {}
for p in pairs:
    c1, c2 = p["country1"], p["country2"]
    if c1 == "UDRP": udrp_scores[c2] = p["mdcs_result"]
    elif c2 == "UDRP": udrp_scores[c1] = p["mdcs_result"]

# FE attribute presence per country (from dimension_detail)
fe_attrs_by_country = {}
for p in pairs:
    c1, c2 = p["country1"], p["country2"]
    dd = p["mdcs_result"].get("dimension_detail", {})
    fe = dd.get("fe", {})
    if isinstance(fe, dict):
        for c in [c1, c2]:
            if c not in fe_attrs_by_country:
                fe_attrs_by_country[c] = fe

# Key FE attributes to check
KEY_FE = [
    "three_element_conjunctive_test",
    "binding_on_registrar",
    "mandatory_submission_for_registrant",
    "complainant_must_have_trademark",
    "panel_decides",
    "dispute_provider_type",
]

print(f"\n  Tier 1 — Foundational (UDRP score < 0.35: structural overhaul needed)")
print(f"  Tier 2 — Partial (0.35 ≤ UDRP score < 0.65: mechanism gaps to fill)")
print(f"  Tier 3 — Advanced (UDRP score ≥ 0.65: fine-tuning only)")
print()

tier_countries = {"1": [], "2": [], "3": []}
for country, result in sorted(udrp_scores.items(), key=lambda x: x[1]["mdcs"]):
    if country == "UDRP": continue
    mdcs = result["mdcs"]
    mech = KNOWN_MECHANISMS.get(country, "?")
    tier = "1" if mdcs < 0.35 else "2" if mdcs < 0.65 else "3"
    tier_countries[tier].append((country, mdcs, mech))

for tier, label in [("1","Structural Overhaul"),("2","Mechanism Gap Fill"),("3","Fine-Tuning")]:
    print(f"  Tier {tier}: {label}")
    for country, mdcs, mech in sorted(tier_countries[tier], key=lambda x: x[1]):
        fe_d = fe_attrs_by_country.get(country, {})
        missing = []
        for attr in KEY_FE:
            val = fe_d.get(attr)
            if isinstance(val, (int, float)) and val < 0.5:
                missing.append(attr.replace("_", " "))
            elif val == False or val == "none" or val == 0:
                missing.append(attr.replace("_", " "))
        mstr = "; ".join(missing[:3]) if missing else "no major FE gaps"
        print(f"    {country:<18} UDRP={mdcs:.3f}  [{mech}]  Missing: {mstr}")
    print()

# ─────────────────────────────────────────────────────────────────────────────
# C. Plots for Paper 1
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 7))

# C1. Regression coefficient plot (forest plot)
if HAS_SM:
    coef_names  = ["Both admin-panel", "Same legal\nsystem", "Same region",
                   "Same language", "Year diff\n(normalized)"]
    coef_vals   = m2.params[1:]
    coef_ci_lo  = m2.conf_int(alpha=0.05)[1:, 0]
    coef_ci_hi  = m2.conf_int(alpha=0.05)[1:, 1]
    coef_pvals  = m2.pvalues[1:]

    y_pos = np.arange(len(coef_names))
    colors = ["#4CAF50" if p < 0.001 else "#FF9800" if p < 0.05 else "#9E9E9E"
              for p in coef_pvals]
    axes[0].barh(y_pos, coef_vals, xerr=[coef_vals-coef_ci_lo, coef_ci_hi-coef_vals],
                  color=colors, alpha=0.8, capsize=5, error_kw={"linewidth":2})
    axes[0].axvline(0, color="black", linewidth=1.2, linestyle="--")
    axes[0].set_yticks(y_pos); axes[0].set_yticklabels(coef_names, fontsize=10)
    axes[0].set_xlabel("Regression Coefficient β (HC3 robust)", fontsize=10)
    axes[0].set_title(f"Dyadic Regression Coefficients\n"
                       f"(Full model R²={m2.rsquared:.3f}, n=351)", fontsize=11)
    sig_patch = mpatches.Patch(color="#4CAF50", alpha=0.8, label="p<0.001")
    ns_patch  = mpatches.Patch(color="#9E9E9E", alpha=0.8, label="n.s.")
    axes[0].legend(handles=[sig_patch, ns_patch], fontsize=9)
    axes[0].grid(axis="x", alpha=0.2)

# C2. Tier breakdown — reform cost
tier_data = {"1": tier_countries["1"], "2": tier_countries["2"], "3": tier_countries["3"]}
tier_colors = {"1": "#F44336", "2": "#FF9800", "3": "#4CAF50"}
tier_labels = {"1": "Tier 1\nStructural\nOverhaul", "2": "Tier 2\nMechanism\nGap", "3": "Tier 3\nFine\nTuning"}
all_countries_sorted = sorted(udrp_scores.items(), key=lambda x: x[1]["mdcs"])

country_names = [c for c, _ in all_countries_sorted if c != "UDRP"]
country_mdcs  = [r["mdcs"] for c, r in all_countries_sorted if c != "UDRP"]
bar_colors    = []
for c, mdcs, mech in [(c, udrp_scores[c]["mdcs"], KNOWN_MECHANISMS.get(c,"?"))
                       for c in country_names]:
    if mdcs < 0.35: bar_colors.append("#F44336")
    elif mdcs < 0.65: bar_colors.append("#FF9800")
    else: bar_colors.append("#4CAF50")

bars = axes[1].barh(country_names, country_mdcs, color=bar_colors, alpha=0.85,
                     edgecolor="white", linewidth=0.8)
axes[1].axvline(0.35, color="#F44336",  linestyle="--", alpha=0.7, label="Tier 1/2 boundary")
axes[1].axvline(0.65, color="#4CAF50", linestyle="--", alpha=0.7, label="Tier 2/3 boundary")
axes[1].axvline(0.80, color="#1565C0", linestyle=":",  alpha=0.5, label="Strong convergence")
axes[1].set_xlabel("MDCS vs UDRP")
axes[1].set_title("UDRP Reform Tier Classification\n(by MDCS score)", fontsize=11)
axes[1].legend(fontsize=8)
axes[1].grid(axis="x", alpha=0.2)
axes[1].set_xlim(0, 1.0)

# C3. R² decomposition: partial R² bar chart
if HAS_SM:
    preds = {
        "Both admin-panel\n(mechanism)": both_admin_arr,
        "Same legal system":  same_legal_arr,
        "Same region":        same_region_arr,
        "Same language":      same_lang_arr,
        "Year difference":    year_diff_arr,
    }
    partial_r2s = {}
    for name, pred in preds.items():
        others = [v for k, v in preds.items() if k != name]
        X_without = sm.add_constant(np.column_stack(others))
        m_without = sm.OLS(mdcs_arr, X_without).fit()
        pr2 = max(0, (m2.rsquared - m_without.rsquared) / (1 - m_without.rsquared))
        partial_r2s[name] = pr2

    pnames = list(partial_r2s.keys())
    pvals_list  = list(partial_r2s.values())
    pr2_colors = ["#4CAF50" if v > 0.3 else "#FF9800" if v > 0.05 else "#9E9E9E"
                  for v in pvals_list]
    axes[2].barh(pnames, pvals_list, color=pr2_colors, alpha=0.85, edgecolor="white")
    for i, v in enumerate(pvals_list):
        axes[2].text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9)
    axes[2].set_xlabel("Partial R² (unique variance explained)")
    axes[2].set_title(f"Variance Decomposition\n(partial R² for each predictor)", fontsize=11)
    axes[2].grid(axis="x", alpha=0.2)
    axes[2].set_xlim(0, max(pvals_list) * 1.3 + 0.05)

plt.suptitle("Paper 1 — Dyadic Regression & Reform Roadmap",
             fontsize=13, fontweight="bold")
plt.tight_layout()
out_path = OUT / "paper1_regression_roadmap.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nSaved: {out_path}")
plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# D. Specific reform recommendations for each Tier 1 & 2 country
# ─────────────────────────────────────────────────────────────────────────────
print("="*80)
print("D. Specific Reform Recommendations (for Paper 1 Table)")
print("="*80)

REFORM_ACTIONS = {
    # Tier 1 — complete structural overhaul
    "Dominica":   ["Establish mandatory administrative panel",
                   "Adopt three-element conjunctive test",
                   "Make panel decisions binding on registrar",
                   "Require trademark right for standing"],
    "Vietnam":    ["Establish mandatory administrative panel under VNNIC",
                   "Adopt three-element test aligned with UDRP §4(a)",
                   "Remove court-only dispute pathway",
                   "Bind registrars to panel decisions"],
    "Kazakhstan": ["Establish administrative panel body at KazNIC",
                   "Adopt UDRP-aligned substantive test",
                   "Remove 'KazNIC does not adjudicate' clause",
                   "Create mandatory submission for registrants"],
    "Kuwait":     ["Expand complaints policy to cover trademark disputes",
                   "Establish administrative panel mechanism",
                   "Adopt three-element test for bad-faith cybersquatting",
                   "Bind accredited registrars to panel decisions"],
    # Tier 2 — mechanism gaps
    "Poland":     ["Replace Court of Arbitration with dedicated admin panel",
                   "Reduce cost and complexity to match UDRP timelines",
                   "Ensure panel decisions bypass court confirmation"],
}

for tier, countries_list in [("1 (Structural Overhaul)", tier_countries["1"]),
                               ("2 (Mechanism Gap Fill)", tier_countries["2"])]:
    print(f"\n  Tier {tier}:")
    for country, mdcs, mech in countries_list:
        actions = REFORM_ACTIONS.get(country, ["Review dimensional gaps — see FE analysis"])
        print(f"\n    {country} (MDCS vs UDRP = {mdcs:.3f}, {mech}):")
        for i, action in enumerate(actions, 1):
            print(f"      {i}. {action}")

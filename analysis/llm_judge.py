"""
LLM-as-Judge evaluation for NLLP 2026.
Uses Claude Haiku to score 60 stratified pairs on structural convergence.
Computes agreement between judge scores and all baselines.
"""
import json, re, random, time, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import anthropic

DATA   = Path("/tmp/v28_final_results.json")
CORPUS = Path("/Users/sreekantamsaivenkat/Desktop/udrp-ndrp-analysis/maldca/data/wang_10_countries")
OUT    = Path("/Users/sreekantamsaivenkat/Desktop/udrp-ndrp-analysis/analysis")
CACHE  = OUT / "llm_judge_cache.json"

sys.path.insert(0, "/Users/sreekantamsaivenkat/Desktop/udrp-ndrp-analysis/maldca")
from config import KNOWN_MECHANISMS
from batch_run import PDF_COUNTRY_MAP

with open(DATA) as f:
    pairs_data = json.load(f)

# ── Load existing cache ───────────────────────────────────────────────
judge_cache = {}
if CACHE.exists():
    with open(CACHE) as f:
        judge_cache = json.load(f)
    print(f"Loaded {len(judge_cache)} cached judge scores")

# ── Load document texts ───────────────────────────────────────────────
import subprocess
def read_doc(fp):
    fp = Path(fp)
    if not fp.exists(): return ""
    if fp.suffix == ".txt": return fp.read_text(errors="ignore")
    try:
        r = subprocess.run(["pdftotext", str(fp), "-"],
                           capture_output=True, text=True, timeout=30)
        return r.stdout
    except: return ""

country_text = {}
for fname, country in PDF_COUNTRY_MAP.items():
    path = CORPUS / fname
    if path.exists():
        t = read_doc(path)
        if t.strip():
            country_text[country] = t[:3000]   # 3k chars per doc in prompt

# ── Stratified sample ─────────────────────────────────────────────────
random.seed(42)
admin_high = [p for p in pairs_data
              if KNOWN_MECHANISMS.get(p["country1"])=="administrative"
              and KNOWN_MECHANISMS.get(p["country2"])=="administrative"
              and p["mdcs_result"]["mdcs"] >= 0.75]
admin_mid  = [p for p in pairs_data
              if KNOWN_MECHANISMS.get(p["country1"])=="administrative"
              and KNOWN_MECHANISMS.get(p["country2"])=="administrative"
              and 0.50 <= p["mdcs_result"]["mdcs"] < 0.75]
admin_low  = [p for p in pairs_data
              if KNOWN_MECHANISMS.get(p["country1"])=="administrative"
              and KNOWN_MECHANISMS.get(p["country2"])=="administrative"
              and p["mdcs_result"]["mdcs"] < 0.50]
cross_m    = [p for p in pairs_data
              if KNOWN_MECHANISMS.get(p["country1"]) != KNOWN_MECHANISMS.get(p["country2"])]
jud_jud    = [p for p in pairs_data
              if KNOWN_MECHANISMS.get(p["country1"])=="judicial"
              and KNOWN_MECHANISMS.get(p["country2"])=="judicial"]

sample = (random.sample(admin_high, min(15, len(admin_high))) +
          random.sample(admin_mid,  min(15, len(admin_mid))) +
          random.sample(admin_low,  min(10, len(admin_low))) +
          random.sample(cross_m,    min(15, len(cross_m))) +
          random.sample(jud_jud,    min(5,  len(jud_jud))))

print(f"Sample: {len(sample)} pairs selected for LLM judge")

# ── Judge prompt ──────────────────────────────────────────────────────
SYSTEM = """You are an expert in comparative international law, specifically ICANN's
Uniform Domain Name Dispute Resolution Policy (UDRP) and national ccTLD policies.
Your task is to assess structural convergence between domain dispute policies.
STRUCTURAL convergence means: same dispute mechanism type, same core legal tests,
same panel authority. It is NOT the same as textual/vocabulary similarity."""

USER_TMPL = """Rate the STRUCTURAL convergence between these two domain name dispute policies.

=== POLICY A: {c1} ===
{text_a}

=== POLICY B: {c2} ===
{text_b}

Evaluate on these criteria (each 0.0 or 1.0):
1. Both use an ADMINISTRATIVE PANEL mechanism (not courts): yes=1.0, no=0.0, one only=0.5
2. Both require a THREE-ELEMENT conjunctive test (trademark + bad faith + no legitimate interest): yes=1.0, partial=0.5, no=0.0
3. Panel decision is BINDING on the domain registrar: yes=1.0, no=0.0
4. MANDATORY submission for domain registrants: yes=1.0, no=0.0
5. Overall structural convergence (considering all above + procedural alignment): 0.0-1.0

Return ONLY valid JSON (no markdown):
{{"admin_mechanism": <0.0|0.5|1.0>, "three_element_test": <0.0|0.5|1.0>, "binding_on_registrar": <0.0|1.0>, "mandatory_submission": <0.0|1.0>, "structural_convergence": <0.0-1.0>, "reasoning": "<max 30 words>"}}"""

# ── Run judge ─────────────────────────────────────────────────────────
client = anthropic.Anthropic()
new_scores = 0

for i, p in enumerate(sample):
    c1, c2 = p["country1"], p["country2"]
    key = f"{c1}|{c2}"
    rev_key = f"{c2}|{c1}"

    if key in judge_cache or rev_key in judge_cache:
        continue

    t1 = country_text.get(c1, "")
    t2 = country_text.get(c2, "")
    if not t1 or not t2:
        print(f"  [{i+1}] SKIP {c1}×{c2}: missing text")
        continue

    prompt = USER_TMPL.format(c1=c1, text_a=t1[:2500], c2=c2, text_b=t2[:2500])

    try:
        msg = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=300,
            system=SYSTEM,
            messages=[{"role": "user", "content": prompt}]
        )
        resp = msg.content[0].text.strip()
        # Strip markdown code fences if present
        resp = re.sub(r'```json\s*|\s*```', '', resp).strip()
        m = re.search(r'\{.*\}', resp, re.DOTALL)
        if m:
            obj = json.loads(m.group())
            judge_cache[key] = obj
            new_scores += 1
            mdcs_real = p["mdcs_result"]["mdcs"]
            sc = obj.get("structural_convergence", 0.5)
            mech = KNOWN_MECHANISMS.get(c1,"?")+"×"+KNOWN_MECHANISMS.get(c2,"?")
            print(f"  [{i+1:>2}] {c1:15}×{c2:15}  judge={sc:.2f}  MDCS={mdcs_real:.3f}  [{mech}]")
        else:
            print(f"  [{i+1}] {c1}×{c2}: parse failed — {resp[:80]}")
        time.sleep(0.3)   # rate limit
    except Exception as e:
        print(f"  [{i+1}] {c1}×{c2}: ERROR {e}")

# Save cache
with open(CACHE, "w") as f:
    json.dump(judge_cache, f, indent=2)
print(f"\nCached {len(judge_cache)} scores (+{new_scores} new). Saved to {CACHE}")

# ── Analysis ──────────────────────────────────────────────────────────
print("\n" + "="*70)
print("LLM Judge vs Baseline Comparison")
print("="*70)

# Load pre-computed baseline scores
metrics_path = OUT / "paper2_metrics.json"

# Map judge scores to pairs
judged_pairs = []
for p in pairs_data:
    c1, c2 = p["country1"], p["country2"]
    j = judge_cache.get(f"{c1}|{c2}") or judge_cache.get(f"{c2}|{c1}")
    if j is None:
        continue
    judge_score = j.get("structural_convergence", 0.5)
    judged_pairs.append({
        "c1": c1, "c2": c2,
        "judge": judge_score,
        "mdcs": p["mdcs_result"]["mdcs"],
        "mdcs_raw": p["mdcs_result"].get("mdcs_raw", p["mdcs_result"]["mdcs"]),
        "labse": p["mdcs_result"].get("wang_cosine", 0),
        "mismatch": KNOWN_MECHANISMS.get(c1,"?") != KNOWN_MECHANISMS.get(c2,"?"),
        "judge_admin": j.get("admin_mechanism", 0.5),
        "judge_3el": j.get("three_element_test", 0.5),
    })

print(f"\n  Judged pairs: {len(judged_pairs)}")
print(f"  Same-mechanism: {sum(1 for p in judged_pairs if not p['mismatch'])}")
print(f"  Cross-mechanism: {sum(1 for p in judged_pairs if p['mismatch'])}")

# Spearman correlation with judge
print(f"\n  Spearman ρ with LLM Judge scores:")
for label, key in [("LaBSE cosine","labse"),("MDCS_raw","mdcs_raw"),("MALDCA","mdcs")]:
    xs = [p[key] for p in judged_pairs]
    ys = [p["judge"] for p in judged_pairs]
    rho, pval = stats.spearmanr(xs, ys)
    pearson_r, _ = stats.pearsonr(xs, ys)
    print(f"    {label:<20}: Spearman ρ={rho:.3f} (p={pval:.3f}),  Pearson r={pearson_r:.3f}")

# Agreement at mismatch detection (judge < 0.40 = predicts mismatch)
print(f"\n  Cross-mechanism Detection Agreement (judge threshold 0.40):")
from sklearn.metrics import cohen_kappa_score
judge_pred = [1 if p["judge"] < 0.40 else 0 for p in judged_pairs]
true_labels = [1 if p["mismatch"] else 0 for p in judged_pairs]
mdcs_pred   = [1 if p["mdcs"] < 0.50 else 0 for p in judged_pairs]
labse_pred  = [1 if p["labse"] < 0.50 else 0 for p in judged_pairs]

print(f"    Judge vs ground-truth κ: {cohen_kappa_score(true_labels, judge_pred):.3f}")
print(f"    MALDCA vs judge κ:       {cohen_kappa_score(judge_pred, mdcs_pred):.3f}")
print(f"    LaBSE vs judge κ:        {cohen_kappa_score(judge_pred, labse_pred):.3f}")

# Per-pair table
print(f"\n  Sample judged pairs (judge vs MDCS vs LaBSE):")
print(f"  {'Pair':<35} {'judge':>6} {'MDCS':>6} {'LaBSE':>6} {'mech':>10}")
print("  " + "-"*70)
for p in sorted(judged_pairs, key=lambda x: x["judge"])[:30]:
    mech = ("ADM×ADM" if not p["mismatch"] else
            "ADM×JUD" if KNOWN_MECHANISMS.get(p["c1"])=="administrative" else "JUD×ADM")
    print(f"  {p['c1']+'×'+p['c2']:<35} {p['judge']:>6.3f} {p['mdcs']:>6.3f} "
          f"{p['labse']:>6.3f} {mech:>10}")

# ── Plot ──────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# 1: Scatter MALDCA vs Judge
colors_j = ["#FF5722" if p["mismatch"] else "#2196F3" for p in judged_pairs]
axes[0].scatter([p["mdcs"] for p in judged_pairs],
                [p["judge"] for p in judged_pairs],
                c=colors_j, alpha=0.7, s=60, edgecolors="white", linewidths=0.5)
rho_m, _ = stats.spearmanr([p["mdcs"] for p in judged_pairs],
                             [p["judge"] for p in judged_pairs])
axes[0].set_xlabel("MALDCA MDCS", fontsize=10)
axes[0].set_ylabel("LLM Judge Score", fontsize=10)
axes[0].set_title(f"MALDCA vs LLM Judge\n(Spearman ρ={rho_m:.3f})", fontsize=11)
axes[0].scatter([],[],c="#FF5722",label="Cross-mechanism",s=40)
axes[0].scatter([],[],c="#2196F3",label="Same-mechanism",s=40)
axes[0].legend(fontsize=8)

# 2: Scatter LaBSE vs Judge
rho_l, _ = stats.spearmanr([p["labse"] for p in judged_pairs],
                             [p["judge"] for p in judged_pairs])
axes[1].scatter([p["labse"] for p in judged_pairs],
                [p["judge"] for p in judged_pairs],
                c=colors_j, alpha=0.7, s=60, edgecolors="white", linewidths=0.5)
axes[1].set_xlabel("LaBSE Cosine", fontsize=10)
axes[1].set_ylabel("LLM Judge Score", fontsize=10)
axes[1].set_title(f"LaBSE vs LLM Judge\n(Spearman ρ={rho_l:.3f})", fontsize=11)

# 3: Judge score distribution by mechanism type
same_j  = [p["judge"] for p in judged_pairs if not p["mismatch"]]
cross_j = [p["judge"] for p in judged_pairs if p["mismatch"]]
bp = axes[2].boxplot([same_j, cross_j],
                     tick_labels=["Same-mechanism\n(n=%d)"%len(same_j),
                                   "Cross-mechanism\n(n=%d)"%len(cross_j)],
                     patch_artist=True,
                     medianprops=dict(color="black", linewidth=2))
bp["boxes"][0].set_facecolor("#2196F3"); bp["boxes"][0].set_alpha(0.7)
bp["boxes"][1].set_facecolor("#FF5722"); bp["boxes"][1].set_alpha(0.7)
axes[2].scatter([1]*len(same_j), same_j, alpha=0.5, color="black", s=20, zorder=3)
axes[2].scatter([2]*len(cross_j), cross_j, alpha=0.5, color="black", s=20, zorder=3)
U_j, p_j = stats.mannwhitneyu(same_j, cross_j, alternative="two-sided")
axes[2].set_ylabel("LLM Judge Score")
axes[2].set_title(f"LLM Judge by Mechanism Type\n(Mann-Whitney p={p_j:.2e})", fontsize=11)
axes[2].set_ylim(-0.05, 1.1)

plt.suptitle(f"LLM-as-Judge Validation (n={len(judged_pairs)} pairs, Claude Haiku)",
             fontsize=13, fontweight="bold")
plt.tight_layout()
out_path = OUT / "llm_judge_validation.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nSaved: {out_path}")
plt.close()

"""
Paper 2 — BERTScore baseline + Error Analysis Table
Adds the missing NLP-standard baseline and the 10-pair error table.
"""
import json, sys, subprocess
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, f1_score
from scipy import stats

DATA   = Path("/tmp/v28_final_results.json")
CORPUS = Path("/Users/sreekantamsaivenkat/Desktop/udrp-ndrp-analysis/maldca/data/wang_10_countries")
OUT    = Path("/Users/sreekantamsaivenkat/Desktop/udrp-ndrp-analysis/analysis")
sys.path.insert(0, "/Users/sreekantamsaivenkat/Desktop/udrp-ndrp-analysis/maldca")
from config import KNOWN_MECHANISMS
from batch_run import PDF_COUNTRY_MAP

with open(DATA) as f:
    pairs = json.load(f)

# ── Load corpus texts ──────────────────────────────────────────────────────
def read_doc(fp, max_chars=4000):
    fp = Path(fp)
    if not fp.exists(): return ""
    if fp.suffix == ".txt": return fp.read_text(errors="ignore")[:max_chars]
    try:
        r = subprocess.run(["pdftotext", str(fp), "-"],
                           capture_output=True, text=True, timeout=30)
        return r.stdout[:max_chars]
    except: return ""

country_text = {}
for fname, country in PDF_COUNTRY_MAP.items():
    path = CORPUS / fname
    t = read_doc(path)
    if t.strip():
        country_text[country] = t

print(f"Loaded texts for {len(country_text)} countries")
available = set(country_text.keys())

# Filter to pairs where both countries have text
valid_pairs = [p for p in pairs
               if p["country1"] in available and p["country2"] in available]
print(f"Valid pairs for BERTScore: {len(valid_pairs)}")

# ── BERTScore ──────────────────────────────────────────────────────────────
from bert_score import score as bert_score

print("\nComputing BERTScore (this takes ~5-10 minutes)...")
refs  = [country_text[p["country1"]] for p in valid_pairs]
cands = [country_text[p["country2"]] for p in valid_pairs]

# Use multilingual model for cross-lingual pairs
P, R, F1 = bert_score(cands, refs,
                       model_type="bert-base-multilingual-cased",
                       lang=None, verbose=True,
                       batch_size=16, num_layers=9)
bert_f1 = F1.numpy().tolist()
print(f"Done. BERTScore F1: mean={np.mean(bert_f1):.3f}, "
      f"min={min(bert_f1):.3f}, max={max(bert_f1):.3f}")

# ── Compare with other systems ─────────────────────────────────────────────
y_same  = [1 if KNOWN_MECHANISMS.get(p["country1"]) == KNOWN_MECHANISMS.get(p["country2"])
           else 0 for p in valid_pairs]
mdcs_sc = [p["mdcs_result"]["mdcs"]                      for p in valid_pairs]
labse_sc = [p["mdcs_result"].get("wang_cosine", 0)       for p in valid_pairs]
mdcs_raw = [p["mdcs_result"].get("mdcs_raw", p["mdcs_result"]["mdcs"]) for p in valid_pairs]

print("\n" + "="*75)
print("BERTScore vs Baselines (same-mechanism detection, positive=same-mech)")
print("="*75)
print(f"\n  {'System':<25} {'AUC':>7} {'F1@0.5':>8} {'Δsep':>8} {'ρ/judge':>9}")
print("  " + "-"*60)

# Load expert judge
FEATURES = {
    "UDRP":[1,1,1,1,1],"Australia":[1,1,1,1,1],"Canada":[1,1,1,1,1],
    "Estonia":[1,1,1,1,1],"HongKong":[1,1,1,1,1],"Iceland":[1,1,1,1,1],
    "India":[1,1,1,1,1],"Ireland":[1,1,1,1,1],"IsleOfMan":[1,1,1,1,1],
    "Italy":[1,1,1,1,1],"Malaysia":[1,1,1,1,1],"Netherlands":[1,1,1,1,1],
    "SaudiArabia":[1,1,1,1,1],"Serbia":[1,1,1,1,1],"Slovenia":[1,1,1,1,1],
    "SouthAfrica":[1,1,1,1,1],"Switzerland":[1,1,1,1,1],"Taiwan":[1,1,1,1,1],
    "Turkey":[1,1,1,1,1],"UAE":[1,1,1,1,1],"UK":[1,1,1,1,1],"USA":[1,1,1,1,1],
    "Poland":[0,1,1,1,1],"Dominica":[0,0,0,0,0],"Kazakhstan":[0,0,0,0,0],
    "Kuwait":[0,0,0,0,0],"Vietnam":[0,0,0,0,0],
}
W = [0.40,0.25,0.15,0.12,0.08]
def sc_judge(c1,c2):
    f1,f2 = FEATURES.get(c1,[]),FEATURES.get(c2,[])
    if not f1 or not f2: return float("nan")
    return sum(w*min(a,b) for w,a,b in zip(W,f1,f2))

judge_sc = [sc_judge(p["country1"], p["country2"]) for p in valid_pairs]
judge_sc_clean = [(j,m,l,b,ys) for j,m,l,b,ys in
                  zip(judge_sc, mdcs_sc, labse_sc, bert_f1, y_same)
                  if j==j]  # filter nan

systems = [
    ("BERTScore (mDeBERTa)", bert_f1, judge_sc),
    ("LaBSE cosine",          labse_sc, judge_sc),
    ("MDCS_raw (ablation)",   mdcs_raw, judge_sc),
    ("MALDCA (ours)",         mdcs_sc,  judge_sc),
]

for name, sc, jsc in systems:
    auc = roc_auc_score(y_same, sc)
    preds = [1 if s >= 0.5 else 0 for s in sc]
    f1 = f1_score(y_same, preds, zero_division=0)
    sep = (np.mean([s for s,yi in zip(sc,y_same) if yi==1]) -
           np.mean([s for s,yi in zip(sc,y_same) if yi==0]))
    rho, _ = stats.spearmanr(sc, jsc)
    print(f"  {name:<25} {auc:>7.3f} {f1:>8.3f} {sep:>8.3f} {rho:>9.3f}")

# ── Error Analysis Table ───────────────────────────────────────────────────
print(f"\n{'='*75}")
print("Error Analysis: 12 Most Instructive MALDCA Prediction Errors")
print("="*75)

errors = []
for p, b in zip(valid_pairs, bert_f1):
    c1, c2 = p["country1"], p["country2"]
    mdcs = p["mdcs_result"]["mdcs"]
    labse = p["mdcs_result"].get("wang_cosine", 0)
    expert = sc_judge(c1, c2)
    if expert != expert: continue  # nan
    mismatch = KNOWN_MECHANISMS.get(c1) != KNOWN_MECHANISMS.get(c2)
    m1 = KNOWN_MECHANISMS.get(c1,"?")[:3]
    m2 = KNOWN_MECHANISMS.get(c2,"?")[:3]
    err_type = None
    if not mismatch and mdcs < 0.5 and expert > 0.8:
        err_type = "Under-estimate (cross-lang)"
    elif not mismatch and mdcs > 0.55 and expert < 0.2:
        err_type = "Over-estimate (JUD×JUD)"
    elif mismatch and mdcs > 0.55:
        err_type = "False convergence (cross-mech)"
    if err_type:
        errors.append((c1,c2,expert,mdcs,labse,b,mismatch,m1,m2,err_type))

errors.sort(key=lambda x: abs(x[2]-x[3]), reverse=True)

print(f"\n  {'Pair':<32} {'Expert':>7} {'MALDCA':>7} {'LaBSE':>7} {'BERT':>6} {'Error type'}")
print("  " + "-"*90)
for c1,c2,exp,mdc,lab,bs,mm,m1,m2,et in errors[:12]:
    print(f"  {c1+'×'+c2:<32} {exp:>7.3f} {mdc:>7.3f} {lab:>7.3f} {bs:>6.3f}  {et}")

# Save BERTScore results
out_data = {
    "bertscore_auc":  roc_auc_score(y_same, bert_f1),
    "bertscore_mean": float(np.mean(bert_f1)),
    "bertscore_spearman_judge": float(stats.spearmanr(bert_f1, judge_sc)[0]),
    "n_valid_pairs": len(valid_pairs),
}
with open(OUT / "bertscore_results.json", "w") as f:
    json.dump(out_data, f, indent=2)
print(f"\nSaved: {OUT/'bertscore_results.json'}")

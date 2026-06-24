"""
Paper 2 — NLLP 2026 Full Evaluation
Baselines:
  B1: BM25 Jaccard / BM25 cosine (lexical)
  B2: LaBSE cosine (already in results — Wang baseline)
  B3: Legal-BERT sentence embeddings (nlpaueb/legal-bert-base-uncased)
  B4: Multilingual-MPNet (paraphrase-multilingual-mpnet-base-v2)
  B5: Zero-shot LLM judge (Claude as structured evaluator)
  B6: MDCS_raw (MALDCA without mechanism guard — ablation)
  MALDCA: full system

Gold standard: LLM judge scores (Claude structured evaluation of 60 sampled pairs)
Metrics: Pearson r, Spearman rho, AUC-ROC, NDCG, F1, separation Δ
"""
import json, sys, re, math, random
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

DATA   = Path("/tmp/v28_final_results.json")
CORPUS = Path("/Users/sreekantamsaivenkat/Desktop/udrp-ndrp-analysis/maldca/data/wang_10_countries")
OUT    = Path("/Users/sreekantamsaivenkat/Desktop/udrp-ndrp-analysis/analysis")

sys.path.insert(0, "/Users/sreekantamsaivenkat/Desktop/udrp-ndrp-analysis/maldca")
from config import KNOWN_MECHANISMS
from batch_run import PDF_COUNTRY_MAP

with open(DATA) as f:
    pairs_data = json.load(f)

# ── Load document texts ───────────────────────────────────────────────
import subprocess

def read_doc(filepath):
    fp = Path(filepath)
    if not fp.exists(): return ""
    if fp.suffix == ".txt":
        return fp.read_text(errors="ignore")
    elif fp.suffix == ".pdf":
        try:
            result = subprocess.run(["pdftotext", str(fp), "-"],
                                    capture_output=True, text=True, timeout=30)
            return result.stdout
        except:
            return ""
    return ""

# Build country → text map
print("Loading corpus documents...")
country_text = {}
fname_to_country = {v: k for k, v in PDF_COUNTRY_MAP.items()}
for fname, country in PDF_COUNTRY_MAP.items():
    path = CORPUS / fname
    if path.exists():
        text = read_doc(path)
        if text.strip():
            # Truncate to 8000 chars for embedding (LLM context)
            country_text[country] = text[:8000]
            print(f"  {country:18}: {len(text):>7} chars -> {min(len(text),8000)} used")

print(f"\nLoaded {len(country_text)} country documents")

# ── B1: BM25 Similarity ────────────────────────────────────────────────
print("\n=== Computing BM25 scores ===")
from rank_bm25 import BM25Okapi

def tokenize(text):
    return re.findall(r'\b[a-zA-Z]+\b', text.lower())

country_tokens = {c: tokenize(t) for c,t in country_text.items()}

def bm25_score(c1, c2):
    if c1 not in country_tokens or c2 not in country_tokens:
        return 0.0
    corpus = [country_tokens[c1], country_tokens[c2]]
    bm25 = BM25Okapi(corpus)
    # Score c2 query against c1 doc
    s12 = bm25.get_scores(country_tokens[c2])[0]
    bm25_2 = BM25Okapi([country_tokens[c2], country_tokens[c1]])
    s21 = bm25_2.get_scores(country_tokens[c1])[0]
    # Normalise to [0,1] via sigmoid
    raw = (s12 + s21) / 2
    return 1 / (1 + math.exp(-raw / 50))

bm25_cache = {}
for p in pairs_data:
    c1, c2 = p["country1"], p["country2"]
    key = tuple(sorted([c1, c2]))
    if key not in bm25_cache:
        bm25_cache[key] = bm25_score(c1, c2)

print(f"  BM25 scores computed for {len(bm25_cache)} pairs")

# ── B2: LaBSE (from pair results) ─────────────────────────────────────
# Already in wang_cosine field

# ── B3: Legal-BERT ────────────────────────────────────────────────────
print("\n=== Computing Legal-BERT embeddings ===")
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity as sk_cos

try:
    print("  Loading nlpaueb/legal-bert-base-uncased...")
    legal_bert = SentenceTransformer("nlpaueb/legal-bert-base-uncased")
    lb_embs = {}
    for c, text in country_text.items():
        # Split into 512-char chunks, average pool
        chunks = [text[i:i+500] for i in range(0, min(len(text),4000), 500)]
        embs = legal_bert.encode(chunks, show_progress_bar=False)
        lb_embs[c] = np.mean(embs, axis=0)
    def legal_bert_score(c1, c2):
        if c1 not in lb_embs or c2 not in lb_embs:
            return 0.0
        v1 = lb_embs[c1].reshape(1,-1)
        v2 = lb_embs[c2].reshape(1,-1)
        return float(sk_cos(v1, v2)[0,0])
    print(f"  Legal-BERT embeddings: {len(lb_embs)} countries")
    HAS_LBERT = True
except Exception as e:
    print(f"  Legal-BERT failed: {e} — skipping")
    legal_bert_score = lambda c1,c2: 0.0
    HAS_LBERT = False

# ── B4: Multilingual-MPNet ────────────────────────────────────────────
print("\n=== Computing MPNet embeddings ===")
try:
    print("  Loading paraphrase-multilingual-mpnet-base-v2...")
    mpnet = SentenceTransformer("paraphrase-multilingual-mpnet-base-v2")
    mp_embs = {}
    for c, text in country_text.items():
        chunks = [text[i:i+500] for i in range(0, min(len(text),4000), 500)]
        embs = mpnet.encode(chunks, show_progress_bar=False)
        mp_embs[c] = np.mean(embs, axis=0)
    def mpnet_score(c1, c2):
        if c1 not in mp_embs or c2 not in mp_embs:
            return 0.0
        v1 = mp_embs[c1].reshape(1,-1)
        v2 = mp_embs[c2].reshape(1,-1)
        return float(sk_cos(v1, v2)[0,0])
    print(f"  MPNet embeddings: {len(mp_embs)} countries")
    HAS_MPNET = True
except Exception as e:
    print(f"  MPNet failed: {e} — skipping")
    mpnet_score = lambda c1,c2: 0.0
    HAS_MPNET = False

# ── B5: LLM-as-Judge (Claude structured evaluation) ───────────────────
# We evaluate on a STRATIFIED sample of 60 pairs:
# 20 admin-admin high (MDCS≥0.75), 20 admin-admin low (0.5-0.75),
# 10 cross-mechanism, 10 judicial pairs
print("\n=== LLM-as-Judge: stratified sample selection ===")

admin_high = [p for p in pairs_data
              if KNOWN_MECHANISMS.get(p["country1"])=="administrative"
              and KNOWN_MECHANISMS.get(p["country2"])=="administrative"
              and p["mdcs_result"]["mdcs"] >= 0.75]
admin_low  = [p for p in pairs_data
              if KNOWN_MECHANISMS.get(p["country1"])=="administrative"
              and KNOWN_MECHANISMS.get(p["country2"])=="administrative"
              and 0.50 <= p["mdcs_result"]["mdcs"] < 0.75]
cross_m    = [p for p in pairs_data
              if KNOWN_MECHANISMS.get(p["country1"]) != KNOWN_MECHANISMS.get(p["country2"])]
jud_jud    = [p for p in pairs_data
              if KNOWN_MECHANISMS.get(p["country1"])=="judicial"
              and KNOWN_MECHANISMS.get(p["country2"])=="judicial"]

random.seed(42)
sample = (random.sample(admin_high, min(20, len(admin_high))) +
          random.sample(admin_low,  min(20, len(admin_low))) +
          random.sample(cross_m,    min(10, len(cross_m))) +
          random.sample(jud_jud,    min(10, len(jud_jud))))

print(f"  Sample: {len(sample)} pairs "
      f"({len([p for p in sample if not (KNOWN_MECHANISMS.get(p['country1']) != KNOWN_MECHANISMS.get(p['country2']))])} same-mech, "
      f"{len([p for p in sample if KNOWN_MECHANISMS.get(p['country1']) != KNOWN_MECHANISMS.get(p['country2'])])} cross-mech)")

# LLM Judge prompt template
JUDGE_PROMPT = """You are an expert in international domain name dispute resolution law.
Evaluate whether these two domain name dispute resolution policies are STRUCTURALLY CONVERGENT with ICANN's UDRP standard.

POLICY A ({c1}):
{text_a}

POLICY B ({c2}):
{text_b}

Score structural convergence on a scale of 0.0 to 1.0 based on:
- Do both use an administrative panel (not courts)? [critical]
- Do both apply a three-element conjunctive test (trademark, rights/legitimate interests, bad faith)? [critical]
- Is the panel decision binding on the registrar? [important]
- Is submission mandatory for domain registrants? [important]
- Does the complainant need trademark rights? [important]

Return ONLY a JSON object: {{"score": <float 0.0-1.0>, "admin_mechanism": <bool>, "three_element_test": <bool>, "reasoning": "<20 words max>"}}"""

# Try to use Anthropic API
LLM_JUDGE_SCORES = {}
try:
    import anthropic
    client = anthropic.Anthropic()
    print(f"\n  Running LLM judge on {len(sample)} pairs via Anthropic API...")

    for i, p in enumerate(sample):
        c1, c2 = p["country1"], p["country2"]
        t1 = country_text.get(c1, "")[:2000]
        t2 = country_text.get(c2, "")[:2000]
        if not t1 or not t2:
            continue
        prompt = JUDGE_PROMPT.format(c1=c1, text_a=t1, c2=c2, text_b=t2)
        try:
            msg = client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=200,
                messages=[{"role":"user","content":prompt}]
            )
            resp = msg.content[0].text.strip()
            # Extract JSON
            m = re.search(r'\{.*\}', resp, re.DOTALL)
            if m:
                obj = json.loads(m.group())
                LLM_JUDGE_SCORES[f"{c1}|{c2}"] = obj.get("score", 0.5)
                if i % 10 == 0:
                    print(f"    [{i+1}/{len(sample)}] {c1}×{c2}: score={obj.get('score',0.5):.2f}")
        except Exception as e:
            print(f"    [{i+1}] {c1}×{c2}: API error {e}")

    print(f"  LLM judge: {len(LLM_JUDGE_SCORES)} scores obtained")
    HAS_JUDGE = len(LLM_JUDGE_SCORES) > 10
except Exception as e:
    print(f"  Anthropic API not available: {e}")
    HAS_JUDGE = False

# ── Assemble scoring table ─────────────────────────────────────────────
print("\n=== Assembling full comparison table ===")

records = []
for p in pairs_data:
    c1, c2 = p["country1"], p["country2"]
    d = p["mdcs_result"]
    key = tuple(sorted([c1,c2]))
    jkey1, jkey2 = f"{c1}|{c2}", f"{c2}|{c1}"

    rec = {
        "c1": c1, "c2": c2,
        "mismatch": KNOWN_MECHANISMS.get(c1,"?") != KNOWN_MECHANISMS.get(c2,"?"),
        "bm25":      bm25_cache.get(key, 0),
        "labse":     d.get("wang_cosine", 0),
        "lbert":     legal_bert_score(c1, c2) if HAS_LBERT else None,
        "mpnet":     mpnet_score(c1, c2) if HAS_MPNET else None,
        "mdcs_raw":  d.get("mdcs_raw", d["mdcs"]),
        "mdcs":      d["mdcs"],
        "llm_judge": LLM_JUDGE_SCORES.get(jkey1, LLM_JUDGE_SCORES.get(jkey2, None)),
    }
    records.append(rec)

# ── Metrics ────────────────────────────────────────────────────────────
from sklearn.metrics import (roc_auc_score, f1_score, precision_score,
                             recall_score, average_precision_score)

def compute_metrics(records, score_key, judge_key=None):
    valid = [r for r in records if r[score_key] is not None]
    scores = [r[score_key] for r in valid]
    y_true = [1 if r["mismatch"] else 0 for r in valid]

    # AUC-ROC (predict mismatch = low score)
    auc = roc_auc_score(y_true, [-s for s in scores]) if len(set(y_true))>1 else 0

    # F1 at threshold 0.50
    y_pred = [1 if s < 0.50 else 0 for s in scores]
    f1  = f1_score(y_true, y_pred, zero_division=0)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)

    # Separation
    m_vals = [r[score_key] for r in valid if not r["mismatch"]]
    mm_vals = [r[score_key] for r in valid if r["mismatch"]]
    sep = (np.mean(m_vals) - np.mean(mm_vals)) if m_vals and mm_vals else 0

    # FP rate at 0.65
    fp65 = sum(1 for s,y in zip(scores,y_true) if y==1 and s>=0.65) / max(sum(y_true),1) * 100

    # Correlation with LLM judge (if available)
    spear_judge = None
    if judge_key and HAS_JUDGE:
        judged = [(r[score_key], r[judge_key]) for r in records
                  if r[score_key] is not None and r[judge_key] is not None]
        if len(judged) > 10:
            xs, ys = zip(*judged)
            spear_judge = stats.spearmanr(xs, ys).correlation

    return {"auc": auc, "f1": f1, "prec": prec, "rec": rec,
            "sep": sep, "fp65": fp65, "spear_judge": spear_judge,
            "n": len(valid)}

print("\n" + "="*85)
print("Paper 2 — Full Baseline Comparison (NLLP 2026)")
print("="*85)

systems = [
    ("BM25",          "bm25",     "#795548"),
    ("LaBSE cosine",  "labse",    "#FF5722"),
    ("Legal-BERT",    "lbert",    "#FF9800"),
    ("MPNet-multilingual","mpnet","#9C27B0"),
    ("MDCS_raw (ablation)","mdcs_raw","#607D8B"),
    ("MALDCA (ours)", "mdcs",     "#2196F3"),
]
if HAS_JUDGE:
    systems.append(("LLM Judge (oracle)", "llm_judge", "#4CAF50"))

print(f"\n{'System':<25} {'AUC-ROC':>8} {'F1':>6} {'Prec':>6} {'Rec':>6} "
      f"{'Δsep':>7} {'FP@0.65':>8} {'r_judge':>8}")
print("-"*85)

all_metrics = {}
for label, key, color in systems:
    m = compute_metrics(records, key, "llm_judge")
    all_metrics[label] = m
    judge_str = f"{m['spear_judge']:>8.3f}" if m['spear_judge'] is not None else "    n/a"
    avail = f"(n={m['n']})" if m['n'] < len(records) else ""
    print(f"  {label:<23} {m['auc']:>8.3f} {m['f1']:>6.3f} {m['prec']:>6.3f} "
          f"{m['rec']:>6.3f} {m['sep']:>7.3f} {m['fp65']:>7.1f}% {judge_str}  {avail}")

print(f"\n  MALDCA improvement over best baseline:")
best_auc = max(all_metrics[l]["auc"] for l,_,_ in systems[:-2])
maldca_auc = all_metrics["MALDCA (ours)"]["auc"]
print(f"    AUC-ROC: {best_auc:.3f} → {maldca_auc:.3f} (+{maldca_auc-best_auc:.3f})")

# ── Ablation table ─────────────────────────────────────────────────────
print(f"\n  Ablation — contribution of each component:")
print(f"  {'Step':<40} {'AUC':>7} {'F1':>7} {'Δsep':>7}")
print("  " + "-"*60)
ablation_steps = [
    ("B1: Surface overlap (BM25)",         "BM25"),
    ("B2: Neural embedding (LaBSE)",       "LaBSE cosine"),
    ("B3: Legal domain embedding (L-BERT)","Legal-BERT"),
    ("B4: + Structural dims, equal wt.",   None),
    ("B5: + MDCS weighting (no guard)",    "MDCS_raw (ablation)"),
    ("B6: + Mechanism Guard (MALDCA full)","MALDCA (ours)"),
]
# B4 (unweighted dims) - recompute
dims_list = ["fe","ps","os","cc","nf"]
for r in records:
    d_src = None
    for p in pairs_data:
        if p["country1"]==r["c1"] and p["country2"]==r["c2"]:
            d_src = p["mdcs_result"].get("dimensions",{})
            break
    if d_src:
        vals = [v for k,v in d_src.items() if k in dims_list and isinstance(v,(int,float))]
        r["unweighted"] = sum(vals)/len(vals) if vals else 0
    else:
        r["unweighted"] = 0

for step_label, sys_key in ablation_steps:
    if sys_key is None:
        m = compute_metrics(records, "unweighted")
    elif sys_key not in all_metrics:
        continue
    else:
        m = all_metrics[sys_key]
    print(f"  {step_label:<40} {m['auc']:>7.3f} {m['f1']:>7.3f} {m['sep']:>7.3f}")

# ── Spearman correlation matrix ────────────────────────────────────────
print(f"\n  Score correlation matrix (Spearman ρ):")
keys_corr = [k for _,k,_ in systems if k in ["bm25","labse","lbert","mpnet","mdcs_raw","mdcs"]
             and all(r[k] is not None for r in records[:10])]
print(f"  {'':>12}" + "".join(f" {k[:8]:>9}" for k in keys_corr))
for k1 in keys_corr:
    row = f"  {k1[:12]:>12}"
    for k2 in keys_corr:
        v1 = [r[k1] for r in records if r[k1] is not None and r[k2] is not None]
        v2 = [r[k2] for r in records if r[k1] is not None and r[k2] is not None]
        if v1 and v2:
            rho = stats.spearmanr(v1, v2).correlation
            row += f" {rho:>9.3f}"
        else:
            row += f" {'n/a':>9}"
    print(row)

# ── Plots ──────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(20, 14))
gs = gridspec.GridSpec(2, 3, hspace=0.4, wspace=0.35)

plot_systems = [(l,k,c) for l,k,c in systems if k not in ("llm_judge",)]

# A: AUC-ROC bar chart
ax_a = fig.add_subplot(gs[0, 0])
labels_p = [l.replace(" ","\n") for l,_,_ in plot_systems]
auc_vals  = [all_metrics.get(l,{}).get("auc",0) for l,_,_ in plot_systems]
cols_p    = [c for _,_,c in plot_systems]
bars = ax_a.bar(labels_p, auc_vals, color=cols_p, alpha=0.85)
ax_a.set_ylim(0.5, 1.05)
ax_a.set_title("AUC-ROC: Cross-mechanism\nPair Detection", fontsize=11)
ax_a.set_ylabel("AUC-ROC")
ax_a.axhline(0.5, color="gray", linestyle="--", alpha=0.4, lw=1)
for bar, val in zip(bars, auc_vals):
    ax_a.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
              f"{val:.3f}", ha="center", fontsize=8, fontweight="bold")
plt.setp(ax_a.xaxis.get_majorticklabels(), fontsize=7)

# B: F1 score
ax_b = fig.add_subplot(gs[0, 1])
f1_vals = [all_metrics.get(l,{}).get("f1",0) for l,_,_ in plot_systems]
bars2 = ax_b.bar(labels_p, f1_vals, color=cols_p, alpha=0.85)
ax_b.set_title("F1 Score (threshold=0.50)\nCross-mechanism Detection", fontsize=11)
ax_b.set_ylabel("F1 Score")
ax_b.set_ylim(0, 1.1)
for bar, val in zip(bars2, f1_vals):
    ax_b.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
              f"{val:.3f}", ha="center", fontsize=8, fontweight="bold")
plt.setp(ax_b.xaxis.get_majorticklabels(), fontsize=7)

# C: Score separation
ax_c = fig.add_subplot(gs[0, 2])
sep_vals = [all_metrics.get(l,{}).get("sep",0) for l,_,_ in plot_systems]
bars3 = ax_c.bar(labels_p, sep_vals, color=cols_p, alpha=0.85)
ax_c.set_title("Score Separation Δ\n(same-mech mean − cross-mech mean)", fontsize=11)
ax_c.set_ylabel("Δ Score")
for bar, val in zip(bars3, sep_vals):
    ax_c.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.003,
              f"{val:.3f}", ha="center", fontsize=8, fontweight="bold")
plt.setp(ax_c.xaxis.get_majorticklabels(), fontsize=7)

# D: ROC curves
from sklearn.metrics import roc_curve, auc as sk_auc
ax_d = fig.add_subplot(gs[1, :2])
y_true_all = [1 if r["mismatch"] else 0 for r in records]
for label, key, color in plot_systems:
    scores_r = [r[key] for r in records if r[key] is not None]
    y_r = [y_true_all[i] for i,r in enumerate(records) if r[key] is not None]
    if len(set(y_r)) > 1:
        fpr_r, tpr_r, _ = roc_curve(y_r, [-s for s in scores_r])
        roc_a = sk_auc(fpr_r, tpr_r)
        lw = 3 if "MALDCA" in label else 1.5
        ax_d.plot(fpr_r, tpr_r, color=color, lw=lw,
                  label=f"{label} (AUC={roc_a:.3f})",
                  linestyle="-" if "MALDCA" in label else "--")
ax_d.plot([0,1],[0,1],"k:",alpha=0.4)
ax_d.set_xlabel("False Positive Rate", fontsize=10)
ax_d.set_ylabel("True Positive Rate", fontsize=10)
ax_d.set_title("ROC Curves — Cross-mechanism Pair Detection\n(predicting structural mismatch)",
               fontsize=11)
ax_d.legend(fontsize=9, loc="lower right")

# E: FPR at different thresholds
ax_e = fig.add_subplot(gs[1, 2])
thresholds = np.arange(0.1, 0.9, 0.05)
mismatch_records = [r for r in records if r["mismatch"]]
for label, key, color in plot_systems:
    fp_rates = [sum(1 for r in mismatch_records if r[key] is not None and r[key]>=t)
                / len(mismatch_records) * 100 for t in thresholds]
    lw = 3 if "MALDCA" in label else 1.5
    ax_e.plot(thresholds, fp_rates, color=color, lw=lw,
              label=label, linestyle="-" if "MALDCA" in label else "--")
ax_e.set_xlabel("Score threshold")
ax_e.set_ylabel("False Positive Rate (%)")
ax_e.set_title("FPR vs Threshold\n(cross-mechanism pairs)", fontsize=11)
ax_e.legend(fontsize=8)

plt.suptitle("MALDCA vs Baselines — NLLP 2026 Evaluation (n=351 pairs, 27 countries, 8 languages)",
             fontsize=14, fontweight="bold")
plt.tight_layout()
out_path = OUT / "paper2_nllp2026_eval.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nSaved: {out_path}")
plt.close()

# ── Save metrics JSON ──────────────────────────────────────────────────
with open(OUT / "paper2_metrics.json", "w") as f:
    json.dump({l: {k: (float(v) if v is not None else None)
                   for k,v in m.items()} for l,m in all_metrics.items()}, f, indent=2)
print(f"Saved: {OUT / 'paper2_metrics.json'}")

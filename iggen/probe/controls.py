#!/usr/bin/env python3
# iggen/probe/controls.py — the controls that decide whether the claim survives.
#
# Two objections can kill the "LaBSE contains a deontic direction" result, and
# both are cheap to test. They are run here BEFORE any further interpretation.
#
# CONTROL 1 — THE LEXICAL BASELINE.
#   The labels are defined by which modal appears: {shall, must} -> obligation,
#   {may} -> permission. So a classifier that merely reads the modal token
#   scores 1.0 BY CONSTRUCTION. That is not a competing hypothesis, it is the
#   ceiling. The real question is therefore not "is LaBSE above chance" but
#   "how much of a perfectly available surface signal survives pooling".
#   Reporting probe AUC without this ceiling would badly overstate the result.
#
# CONTROL 2 — HELD-OUT LEXICAL OPERATORS.
#   A probe trained on shall->may can succeed by learning the lexical direction
#   emb("shall") - emb("may") rather than any abstract notion of deontic force.
#   The test: train on one operator family, evaluate on operator pairs never
#   seen in training. If AUC collapses, the direction is lexical. If it holds,
#   it is abstract.
#
# CONTROL 3 — WHERE THE INFORMATION LIVES.
#   The modal token's own contextual hidden state vs the pooled sentence vector.
#   If the token state is near-ceiling and the pooled state is not, the loss is
#   localised precisely at pooling.

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from iggen.probe.ssr import load_provisions

logger = logging.getLogger(__name__)

# Operator families. Each maps a surface operator to a deontic force label,
# 1 = obligation, 0 = permission. Families are disjoint in surface form so a
# probe trained on one cannot have memorised the other's tokens.
OPERATOR_FAMILIES = {
    "A_shall_may":       [("shall", 1), ("may", 0)],
    "B_must_may":        [("must", 1), ("may", 0)],
    "C_periphrastic":    [("is required to", 1), ("is permitted to", 0)],
    "D_obliged_entitled": [("is obliged to", 1), ("is entitled to", 0)],
}

_WORD = r"(?<![\w-])%s(?![\w-])"


def build_family_dataset(provisions, family: str):
    """
    For each provision containing a base operator, emit both realisations.

    The two class members differ only in the operator, so topic, length and
    vocabulary are matched and cannot carry the label.
    """
    ops = OPERATOR_FAMILIES[family]
    texts, labels, groups, modals = [], [], [], []
    for pid, text in provisions:
        t = " ".join(text.split())
        if len(t) < 40:
            continue
        # Anchor on any operator we know how to rewrite.
        anchor = None
        for src in ("shall", "must", "may"):
            if re.search(_WORD % src, t, re.I):
                anchor = src
                break
        if anchor is None:
            continue
        for op, lab in ops:
            m = re.search(_WORD % re.escape(anchor), t, re.I)
            if not m:
                continue
            variant = t[:m.start()] + op + t[m.end():]
            texts.append(variant)
            labels.append(lab)
            groups.append(pid)
            modals.append(op)
    return texts, np.array(labels), groups, modals


# ── control 1: lexical ceilings ──────────────────────────────────────────────

def lexical_baselines(texts, y, groups) -> dict:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.metrics import roc_auc_score

    out = {}
    gss = GroupShuffleSplit(n_splits=5, test_size=0.3, random_state=0)

    # (a) the modal token alone — the ceiling, since labels are defined by it
    modal_feat = np.array([
        [1.0 if re.search(_WORD % op, t, re.I) else 0.0
         for op in ("shall", "must", "may", "is required to",
                    "is permitted to", "is obliged to", "is entitled to")]
        for t in texts
    ])
    aucs = []
    for tr, te in gss.split(modal_feat, y, groups):
        clf = LogisticRegression(max_iter=1000).fit(modal_feat[tr], y[tr])
        aucs.append(roc_auc_score(y[te], clf.predict_proba(modal_feat[te])[:, 1]))
    out["modal_token_only"] = round(float(np.mean(aucs)), 4)

    # (b) tf-idf over the whole provision
    aucs = []
    for tr, te in gss.split(texts, y, groups):
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000)
        Xtr = vec.fit_transform([texts[i] for i in tr])
        Xte = vec.transform([texts[i] for i in te])
        clf = LogisticRegression(max_iter=2000).fit(Xtr, y[tr])
        aucs.append(roc_auc_score(y[te], clf.predict_proba(Xte)[:, 1]))
    out["tfidf"] = round(float(np.mean(aucs)), 4)
    return out


# ── control 3: token state vs pooled ─────────────────────────────────────────

def encode_pooled(texts, model_name):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(model_name)
    return np.asarray(m.encode(list(texts), normalize_embeddings=True,
                               show_progress_bar=False, batch_size=32),
                      dtype=np.float32)


def encode_modal_token(texts, modals, model_name):
    """
    Contextual hidden state at the operator's own token position.

    If this is near the lexical ceiling while the pooled vector is well below
    it, the information is present in the token representation and is lost at
    the pooling step -- which localises the failure precisely.
    """
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModel.from_pretrained(model_name)
    mdl.eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mdl.to(dev)

    vecs = []
    with torch.no_grad():
        for i in range(0, len(texts), 16):
            bt = texts[i:i + 16]
            bm = modals[i:i + 16]
            enc = tok(list(bt), return_tensors="pt", padding=True,
                      truncation=True, max_length=256, return_offsets_mapping=True)
            offsets = enc.pop("offset_mapping")
            enc = {k: v.to(dev) for k, v in enc.items()}
            hs = mdl(**enc).last_hidden_state.cpu().numpy()
            for j, (text, modal) in enumerate(zip(bt, bm)):
                m = re.search(_WORD % re.escape(modal), text, re.I)
                if not m:
                    vecs.append(hs[j].mean(axis=0))
                    continue
                lo, hi = m.start(), m.end()
                idx = [k for k, (s, e) in enumerate(offsets[j].tolist())
                       if e > lo and s < hi and e > s]
                vecs.append(hs[j][idx].mean(axis=0) if idx else hs[j].mean(axis=0))
    v = np.vstack(vecs).astype(np.float32)
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)


def probe(X, y, groups, seed=0) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.metrics import roc_auc_score

    gss = GroupShuffleSplit(n_splits=5, test_size=0.3, random_state=seed)
    aucs = []
    for tr, te in gss.split(X, y, groups):
        clf = LogisticRegression(max_iter=2000).fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))
    return {"auc": round(float(np.mean(aucs)), 4),
            "auc_std": round(float(np.std(aucs)), 4)}


# ── control 2: held-out operators ────────────────────────────────────────────

def heldout_operators(provisions, model_name) -> dict:
    """Train on family A, evaluate on families never seen in training."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    train_texts, ytr, gtr, _ = build_family_dataset(provisions, "A_shall_may")
    if len(train_texts) < 60:
        return {"error": "too few training items"}
    Xtr = encode_pooled(train_texts, model_name)
    clf = LogisticRegression(max_iter=2000).fit(Xtr, ytr)
    w = clf.coef_[0] / (np.linalg.norm(clf.coef_[0]) + 1e-9)

    out = {"trained_on": "A_shall_may", "n_train": len(train_texts), "evaluated": {}}
    for fam in ("A_shall_may", "B_must_may", "C_periphrastic", "D_obliged_entitled"):
        te, yte, gte, _ = build_family_dataset(provisions, fam)
        if len(te) < 40:
            out["evaluated"][fam] = {"error": f"only {len(te)} items"}
            continue
        Xte = encode_pooled(te, model_name)
        auc = roc_auc_score(yte, clf.decision_function(Xte))
        out["evaluated"][fam] = {
            "n": len(te),
            "auc": round(float(auc), 4),
            "held_out": fam != "A_shall_may",
        }
    out["direction"] = w.tolist()[:0]      # not serialised; kept for shape clarity
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Controls for the deontic-direction claim.")
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--model", default="sentence-transformers/LaBSE")
    p.add_argument("--max-docs", type=int, default=None)
    p.add_argument("--skip", nargs="*", default=[])
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)-7s %(message)s")
    provisions = load_provisions(args.corpus, args.skip, args.max_docs)
    print(f"{len(provisions)} provisions\n")

    texts, y, groups, modals = build_family_dataset(provisions, "A_shall_may")
    print(f"family A (shall/may): {len(texts)} items, "
          f"{int(y.sum())} obligation / {int((1 - y).sum())} permission")

    print("\n── CONTROL 1: lexical ceilings "
          "(labels are defined by the modal, so these are the ceiling) ──")
    lex = lexical_baselines(texts, y, groups)
    for k, v in lex.items():
        print(f"   {k:<22} AUC {v:.4f}")

    Xp = encode_pooled(texts, args.model)
    pooled = probe(Xp, y, groups)
    print(f"   {'LaBSE pooled':<22} AUC {pooled['auc']:.4f} ± {pooled['auc_std']:.4f}")

    print("\n── CONTROL 3: where the information lives ──")
    try:
        Xt = encode_modal_token(texts, modals, args.model)
        tokres = probe(Xt, y, groups)
        print(f"   {'modal-token state':<22} AUC {tokres['auc']:.4f} ± {tokres['auc_std']:.4f}")
    except Exception as e:  # noqa: BLE001
        tokres = {"error": str(e)}
        print("   modal-token state failed:", e)

    print("\n── CONTROL 2: held-out lexical operators ──")
    ho = heldout_operators(provisions, args.model)
    if "error" in ho:
        print("   ", ho["error"])
    else:
        for fam, r in ho["evaluated"].items():
            if "error" in r:
                print(f"   {fam:<22} {r['error']}")
            else:
                tag = "HELD OUT" if r["held_out"] else "in-train"
                print(f"   {fam:<22} {tag:<9} AUC {r['auc']:.4f}  (n={r['n']})")

    result = {"model": args.model, "n_items": len(texts),
              "lexical_ceilings": lex, "pooled_probe": pooled,
              "modal_token_probe": tokres, "heldout_operators": ho}
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2))
        print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

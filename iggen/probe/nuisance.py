#!/usr/bin/env python3
# iggen/probe/nuisance.py — (E) remove the directions that swamp the signal.
#
# THE MEASUREMENT THIS ATTACKS. Inserting "For the avoidance of doubt," moves a
# LaBSE embedding 0.0557; turning an obligation into a permission moves it
# 0.0091. Legally inert surface variation dominates legally decisive variation
# by 6x. The readout experiments attacked this by AMPLIFYING the structural
# direction. This attacks it from the other side, by SUPPRESSING the nuisance
# directions -- and requires no training signal about legal structure at all.
#
# Two methods, both fitting rather than training:
#
#   ALL-BUT-THE-TOP   remove the top-k principal components of the embedding
#                     cloud (Mu & Viswanath). Cheap, unsupervised, and known to
#                     counter the anisotropy of contrastively-trained encoders.
#
#   INLP              iteratively fit a linear classifier for a NUISANCE
#                     property, project onto the nullspace of its weight vector,
#                     repeat until the property is no longer linearly
#                     predictable. Removes exactly the subspace that carries it.
#
# The nuisance labels need no annotation:
#   filler presence   constructed by inserting a legally inert preamble
#   document identity which document a provision came from -- drafting style,
#                     not institutional content
#   length bucket     a pure surface property
#
# The honest risk: nuisance directions may be correlated with structural ones,
# so suppression can remove signal along with noise. That is why the deontic
# probe is re-measured after every removal, not assumed to survive.

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from iggen.probe.controls import build_family_dataset, encode_pooled
from iggen.probe.minimal_pairs import build_corpus_pairs
from iggen.probe.ssr import load_provisions

logger = logging.getLogger(__name__)

FILLER = "For the avoidance of doubt, "


# ── projections ──────────────────────────────────────────────────────────────

def all_but_the_top(X: np.ndarray, k: int = 3) -> np.ndarray:
    """Remove the mean and the top-k principal components."""
    mu = X.mean(axis=0, keepdims=True)
    Xc = X - mu
    _u, _s, vt = np.linalg.svd(Xc, full_matrices=False)
    D = vt[:k]                                  # (k, d)
    P = np.eye(X.shape[1]) - D.T @ D
    return P


def inlp(X: np.ndarray, y: np.ndarray, n_iter: int = 8,
         seed: int = 0) -> tuple[np.ndarray, list[float]]:
    """
    Iterative nullspace projection.

    Fit a linear classifier for the nuisance, project onto the nullspace of its
    weight vector, refit. Returns the cumulative projection and the accuracy
    trace, which should fall toward chance if the property has been removed.
    """
    from sklearn.linear_model import SGDClassifier
    from sklearn.metrics import accuracy_score

    d = X.shape[1]
    P = np.eye(d)
    trace = []
    Xw = X.copy()
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    tr, te = idx[: int(0.7 * len(X))], idx[int(0.7 * len(X)):]

    for _ in range(n_iter):
        clf = SGDClassifier(loss="log_loss", max_iter=800, tol=1e-4,
                            random_state=seed)
        clf.fit(Xw[tr], y[tr])
        trace.append(float(accuracy_score(y[te], clf.predict(Xw[te]))))

        W = np.atleast_2d(clf.coef_)
        # Orthonormal basis of the rowspace, then project it out.
        q, _r = np.linalg.qr(W.T)
        Pi = np.eye(d) - q @ q.T
        P = Pi @ P
        Xw = X @ P.T
    return P, trace


# ── nuisance datasets (no annotation needed) ─────────────────────────────────

def filler_dataset(provisions, model: str, limit: int = 2000):
    texts, y = [], []
    for _pid, t in provisions[:limit]:
        s = " ".join(t.split())
        if len(s) < 60:
            continue
        texts += [s, FILLER + s[0].lower() + s[1:]]
        y += [0, 1]
    return encode_pooled(texts, model), np.array(y)


def document_dataset(provisions, model: str, limit: int = 3000):
    texts, docs = [], []
    for pid, t in provisions[:limit]:
        s = " ".join(t.split())
        if len(s) < 60:
            continue
        texts.append(s)
        docs.append(pid.split("::")[0])
    uniq = {d: i for i, d in enumerate(sorted(set(docs)))}
    return encode_pooled(texts, model), np.array([uniq[d] for d in docs])


# ── evaluation ───────────────────────────────────────────────────────────────

def deontic_auc(provisions, model: str, P: Optional[np.ndarray]) -> float:
    """Is deontic force still linearly readable after the projection?"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.metrics import roc_auc_score

    texts, y, groups, _m = build_family_dataset(provisions, "A_shall_may")
    X = encode_pooled(texts, model)
    if P is not None:
        X = X @ P.T
    gss = GroupShuffleSplit(n_splits=3, test_size=0.3, random_state=0)
    aucs = []
    for tr, te in gss.split(X, y, groups):
        clf = LogisticRegression(max_iter=2000).fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))
    return float(np.mean(aucs))


def ssr_after(provisions, model: str, P: Optional[np.ndarray]) -> dict:
    """SSR and per-edit distances in the projected space."""
    pairs = build_corpus_pairs(provisions, None)
    pairs = [p for p in pairs if p.edit_type in
             ("deontic_inverting", "deontic_preserving", "filler_insert",
              "negation", "actor_swap")]
    A = encode_pooled([p.original for p in pairs], model)
    B = encode_pooled([p.edited for p in pairs], model)
    if P is not None:
        A, B = A @ P.T, B @ P.T
    A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
    B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-9)
    d = 1 - np.sum(A * B, axis=1)

    out = {et: round(float(np.mean([x for x, p in zip(d, pairs) if p.edit_type == et])), 5)
           for et in sorted({p.edit_type for p in pairs})}
    inv = np.array([x for x, p in zip(d, pairs) if p.family == "inverting"])
    pre = np.array([x for x, p in zip(d, pairs) if p.family == "preserving"])
    out["SSR"] = round(float(inv.mean() / pre.mean()), 4) if pre.mean() > 1e-12 else None
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="(E) nuisance-direction removal.")
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--model", default="sentence-transformers/LaBSE")
    p.add_argument("--skip", nargs="*", default=[])
    p.add_argument("--abtt-k", type=int, nargs="+", default=[1, 3, 8, 16])
    p.add_argument("--inlp-iters", type=int, default=6)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)-7s %(message)s")
    provisions = load_provisions(args.corpus, args.skip, None)
    print(f"{len(provisions)} provisions\n")

    base_ssr = ssr_after(provisions, args.model, None)
    base_auc = deontic_auc(provisions, args.model, None)
    print("baseline")
    print(f"   deontic AUC {base_auc:.4f}   SSR {base_ssr['SSR']}   "
          f"deontic_inv {base_ssr['deontic_inverting']}  "
          f"filler {base_ssr['filler_insert']}")

    results = {"baseline": {"deontic_auc": round(base_auc, 4), **base_ssr}}

    print("\n── all-but-the-top ──")
    Xall, _ = document_dataset(provisions, args.model)
    for k in args.abtt_k:
        P = all_but_the_top(Xall, k)
        s = ssr_after(provisions, args.model, P)
        a = deontic_auc(provisions, args.model, P)
        results[f"abtt_k{k}"] = {"deontic_auc": round(a, 4), **s}
        print(f"   k={k:<3} deontic AUC {a:.4f}   SSR {s['SSR']}   "
              f"deontic_inv {s['deontic_inverting']}  filler {s['filler_insert']}")

    print("\n── INLP: remove the FILLER direction ──")
    Xf, yf = filler_dataset(provisions, args.model)
    Pf, trace = inlp(Xf, yf, args.inlp_iters)
    print(f"   filler predictability across iterations: "
          f"{[round(t, 3) for t in trace]}  (0.5 = removed)")
    s = ssr_after(provisions, args.model, Pf)
    a = deontic_auc(provisions, args.model, Pf)
    results["inlp_filler"] = {"deontic_auc": round(a, 4), "trace": trace, **s}
    print(f"   deontic AUC {a:.4f}   SSR {s['SSR']}   "
          f"deontic_inv {s['deontic_inverting']}  filler {s['filler_insert']}")

    print("\n── INLP: remove the DOCUMENT-IDENTITY direction ──")
    Xd, yd = document_dataset(provisions, args.model)
    Pd, traced = inlp(Xd, yd, args.inlp_iters)
    print(f"   document predictability: {[round(t, 3) for t in traced]}")
    s = ssr_after(provisions, args.model, Pd)
    a = deontic_auc(provisions, args.model, Pd)
    results["inlp_document"] = {"deontic_auc": round(a, 4), "trace": traced, **s}
    print(f"   deontic AUC {a:.4f}   SSR {s['SSR']}   "
          f"deontic_inv {s['deontic_inverting']}  filler {s['filler_insert']}")

    print("\n── INLP: filler THEN document ──")
    Pc = Pd @ Pf
    s = ssr_after(provisions, args.model, Pc)
    a = deontic_auc(provisions, args.model, Pc)
    results["inlp_combined"] = {"deontic_auc": round(a, 4), **s}
    print(f"   deontic AUC {a:.4f}   SSR {s['SSR']}   "
          f"deontic_inv {s['deontic_inverting']}  filler {s['filler_insert']}")

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))
        print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

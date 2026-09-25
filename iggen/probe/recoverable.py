#!/usr/bin/env python3
# iggen/probe/recoverable.py — is the swamped signal still recoverable?
#
# WHAT THE SSR PROBE ESTABLISHED. LaBSE is not blind to deontic force: it moves
# 1.58x further for shall->may (obligation becomes permission) than for
# shall->must (force unchanged), CI [1.41, 1.78]. But the absolute magnitudes
# are tiny against surface noise:
#
#     insert "For the avoidance of doubt,"  (no legal effect)   0.0557
#     shall -> may   (obligation -> permission)                 0.0091
#     complainant <-> respondent  (duty reassigned)             0.0018
#
# So a legally inert preamble moves the embedding 6x further than inverting an
# obligation, and 31x further than swapping which party is bound. The signal is
# present but SWAMPED, not absent.
#
# THE QUESTION THIS ANSWERS. Swamped-in-cosine does not imply lost. Cosine
# weights every dimension equally; the deontic distinction may occupy a small
# number of dimensions that a linear readout could isolate. So:
#
#   1. Can a LINEAR probe on the frozen pooled embedding classify deontic
#      force? If yes, the information survives pooling and the failure is the
#      READOUT, not the encoder -- and a single learned layer fixes it.
#   2. Does a learned projection restore the contrast that raw cosine loses?
#      Measured as SSR in the projected space.
#
# Both are trained on held-out provisions and evaluated on unseen ones, so a
# high score cannot come from memorising the corpus.

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from iggen.probe.minimal_pairs import build_corpus_pairs
from iggen.probe.ssr import load_provisions

logger = logging.getLogger(__name__)


def build_deontic_dataset(provisions, max_items: Optional[int] = None):
    """
    (text, label) where label is the deontic force of the provision.

    Built from the minimal pairs so the two classes are matched at the
    character level: the same provision appears once as an obligation and once
    as a permission, differing by a single word. A probe cannot succeed here by
    latching onto topic, length or vocabulary -- only onto the operator.
    """
    pairs = build_corpus_pairs(provisions, None)
    by_prov: dict[str, dict] = {}
    for p in pairs:
        if p.edit_type not in ("deontic_preserving", "deontic_inverting"):
            continue
        slot = by_prov.setdefault(p.provision_id, {"orig": p.original})
        slot[p.edit_type] = p.edited

    texts, labels, groups = [], [], []
    for pid, d in by_prov.items():
        if "deontic_inverting" not in d or "deontic_preserving" not in d:
            continue
        # original + force-preserving variant = obligation (1)
        # force-inverting variant                = permission (0)
        texts += [d["orig"], d["deontic_preserving"], d["deontic_inverting"]]
        labels += [1, 1, 0]
        groups += [pid, pid, pid]
        if max_items and len(texts) >= max_items:
            break
    return texts, np.array(labels), groups


def encode(texts: Sequence[str], model_name: str) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)
    v = model.encode(list(texts), normalize_embeddings=True,
                     show_progress_bar=False, batch_size=32)
    return np.asarray(v, dtype=np.float32)


def probe_linear(X, y, groups, seed: int = 0) -> dict:
    """
    Grouped train/test split so the two variants of a provision never straddle
    the split -- otherwise the probe sees a near-identical sentence at training
    time and the score is meaningless.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.metrics import accuracy_score, roc_auc_score

    gss = GroupShuffleSplit(n_splits=5, test_size=0.3, random_state=seed)
    accs, aucs = [], []
    for tr, te in gss.split(X, y, groups):
        clf = LogisticRegression(max_iter=2000, C=1.0)
        clf.fit(X[tr], y[tr])
        p = clf.predict_proba(X[te])[:, 1]
        accs.append(accuracy_score(y[te], (p > 0.5).astype(int)))
        aucs.append(roc_auc_score(y[te], p))
    return {
        "accuracy": round(float(np.mean(accs)), 4),
        "accuracy_std": round(float(np.std(accs)), 4),
        "auc": round(float(np.mean(aucs)), 4),
        "auc_std": round(float(np.std(aucs)), 4),
        "majority_baseline": round(float(max(y.mean(), 1 - y.mean())), 4),
    }


def learned_projection_ssr(provisions, model_name: str, seed: int = 0) -> dict:
    """
    Fit a linear projection that separates deontic force, then re-measure SSR
    in the projected space.

    The projection is fitted on one set of provisions and SSR is measured on a
    disjoint set, so any gain reflects a transferable direction in embedding
    space rather than memorised pairs.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupShuffleSplit

    texts, y, groups = build_deontic_dataset(provisions)
    if len(texts) < 60:
        return {"error": f"only {len(texts)} items"}
    X = encode(texts, model_name)

    gss = GroupShuffleSplit(n_splits=1, test_size=0.4, random_state=seed)
    tr, te = next(gss.split(X, y, groups))
    clf = LogisticRegression(max_iter=2000).fit(X[tr], y[tr])
    w = clf.coef_[0]
    w = w / (np.linalg.norm(w) + 1e-9)

    # Evaluate on held-out provisions only.
    test_pids = {groups[i] for i in te}
    pairs = [p for p in build_corpus_pairs(provisions, None)
             if p.provision_id in test_pids]
    if not pairs:
        return {"error": "no held-out pairs"}

    A = encode([p.original for p in pairs], model_name)
    B = encode([p.edited for p in pairs], model_name)

    def ssr_of(fa, fb):
        d = np.abs(fa - fb) if fa.ndim == 1 else 1 - np.sum(fa * fb, axis=1)
        inv = np.array([x for x, p in zip(d, pairs) if p.family == "inverting"])
        pre = np.array([x for x, p in zip(d, pairs) if p.family == "preserving"])
        if not len(inv) or pre.mean() < 1e-12:
            return float("nan"), {}
        by = {}
        for et in sorted({p.edit_type for p in pairs}):
            vals = [x for x, p in zip(d, pairs) if p.edit_type == et]
            by[et] = round(float(np.mean(vals)), 6)
        return float(inv.mean() / pre.mean()), by

    raw_ssr, raw_by = ssr_of(A, B)
    proj_ssr, proj_by = ssr_of(A @ w, B @ w)
    return {
        "n_heldout_pairs": len(pairs),
        "ssr_raw_cosine": round(raw_ssr, 4),
        "ssr_projected": round(proj_ssr, 4),
        "by_type_raw": raw_by,
        "by_type_projected": proj_by,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description="Is the swamped deontic signal linearly recoverable?")
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--model", default="sentence-transformers/LaBSE")
    p.add_argument("--max-docs", type=int, default=None)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)-7s %(message)s")

    provisions = load_provisions(args.corpus, (), args.max_docs)
    texts, y, groups = build_deontic_dataset(provisions)
    print(f"{len(provisions)} provisions -> {len(texts)} matched items "
          f"({len(set(groups))} provisions, {int(y.sum())} obligation / "
          f"{int((1 - y).sum())} permission)")
    if len(texts) < 60:
        print("too few items")
        return 2

    X = encode(texts, args.model)
    print(f"encoded {X.shape}")

    probe = probe_linear(X, y, groups)
    print("\n1. LINEAR PROBE on the frozen pooled embedding "
          "(grouped split — variants never straddle it)")
    print(f"   accuracy {probe['accuracy']:.3f} ± {probe['accuracy_std']:.3f}   "
          f"AUC {probe['auc']:.3f} ± {probe['auc_std']:.3f}   "
          f"(majority baseline {probe['majority_baseline']:.3f})")

    proj = learned_projection_ssr(provisions, args.model)
    print("\n2. LEARNED PROJECTION — SSR before vs after, on held-out provisions")
    if "error" in proj:
        print("   ", proj["error"])
    else:
        print(f"   raw cosine SSR    {proj['ssr_raw_cosine']:.3f}")
        print(f"   projected SSR     {proj['ssr_projected']:.3f}")
        print(f"   by type (raw)       {proj['by_type_raw']}")
        print(f"   by type (projected) {proj['by_type_projected']}")

    result = {"model": args.model, "n_items": len(texts),
              "linear_probe": probe, "projection": proj}
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2))
        print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

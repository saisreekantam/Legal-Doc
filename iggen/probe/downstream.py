#!/usr/bin/env python3
# iggen/probe/downstream.py — does the structural readout help on the real task?
#
# THE POINT. Everything so far is a probe: a learned direction recovers a
# minimal-pair contrast that raw cosine loses. That is a diagnostic finding, not
# a method. It becomes a method only if comparing documents in the projected
# space beats comparing them with raw cosine ON THE ACTUAL TASK, against real
# ground truth.
#
# So this compares document-level similarity under:
#
#   baseline   cos(h_A, h_B)              mean-pooled LaBSE, raw cosine
#   readout    S(W h_A, W h_B)            property-specific structural profile
#
# evaluated against external labels — dispute mechanism for the NDRP corpus,
# EU adequacy decisions for the data-protection corpus.
#
# THE STRUCTURAL PROFILE. A single direction gives each provision one scalar, so
# a document becomes a DISTRIBUTION of that property across its provisions, not
# a point. Two documents are structurally alike when those distributions match.
# With k properties the descriptor is k distributions, which is the
# property-specific readout W = [w_1 ... w_k] evaluated end to end.
#
# Directions are fitted on ONE corpus and evaluated on the OTHER wherever
# possible, so a gain cannot come from fitting to the evaluation data.

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from itertools import combinations
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from iggen.probe.controls import OPERATOR_FAMILIES, build_family_dataset, encode_pooled
from iggen.probe.ssr import load_provisions

logger = logging.getLogger(__name__)

_WORD = r"(?<![\w-])%s(?![\w-])"

# Quantiles summarising a document's distribution over one property.
QUANTILES = [0.1, 0.25, 0.5, 0.75, 0.9]


# ── fitting property directions ──────────────────────────────────────────────

def fit_deontic_direction(provisions, model: str) -> Optional[np.ndarray]:
    """Obligation vs permission."""
    texts, y, _g, _m = build_family_dataset(provisions, "A_shall_may")
    if len(texts) < 60:
        return None
    from sklearn.linear_model import LogisticRegression
    X = encode_pooled(texts, model)
    w = LogisticRegression(max_iter=2000).fit(X, y).coef_[0]
    return w / (np.linalg.norm(w) + 1e-9)


def fit_polarity_direction(provisions, model: str) -> Optional[np.ndarray]:
    """
    Positive vs negative polarity: 'shall' against 'shall not'.

    A distinct institutional property from force -- a prohibition is not a weak
    obligation -- so it should require its own direction.
    """
    texts, y = [], []
    for _pid, text in provisions:
        t = " ".join(text.split())
        if len(t) < 40:
            continue
        for base in ("shall", "must", "may"):
            m = re.search(_WORD % base, t, re.I)
            if not m:
                continue
            texts.append(t)
            y.append(1)
            texts.append(t[:m.start()] + base + " not" + t[m.end():])
            y.append(0)
            break
    if len(texts) < 60:
        return None
    from sklearn.linear_model import LogisticRegression
    X = encode_pooled(texts, model)
    w = LogisticRegression(max_iter=2000).fit(X, np.array(y)).coef_[0]
    return w / (np.linalg.norm(w) + 1e-9)


# ── document representations ─────────────────────────────────────────────────

def document_vectors(provisions_by_doc, model: str) -> dict[str, np.ndarray]:
    """Provision-level embeddings per document, encoded once."""
    flat, index = [], []
    for doc, provs in provisions_by_doc.items():
        for t in provs:
            flat.append(t)
            index.append(doc)
    X = encode_pooled(flat, model)
    out: dict[str, list] = {}
    for doc, v in zip(index, X):
        out.setdefault(doc, []).append(v)
    return {d: np.vstack(v) for d, v in out.items()}


def baseline_profile(V: np.ndarray) -> np.ndarray:
    """Mean-pooled document embedding — the standard baseline."""
    m = V.mean(axis=0)
    return m / (np.linalg.norm(m) + 1e-9)


def structural_profile(V: np.ndarray, W: np.ndarray) -> np.ndarray:
    """
    Distribution of each property across the document's provisions.

    A property direction gives one scalar per provision, so a document is a
    distribution rather than a point; the descriptor is that distribution's
    mean, spread and quantiles, per property.
    """
    scores = V @ W.T                       # (n_provisions, k)
    parts = []
    for j in range(scores.shape[1]):
        s = scores[:, j]
        parts.append([s.mean(), s.std()] + list(np.quantile(s, QUANTILES)))
    return np.concatenate(parts)


def profile_similarity(a: np.ndarray, b: np.ndarray, scale: np.ndarray) -> float:
    """Scale-normalised negative L2, mapped to (0, 1]."""
    d = np.linalg.norm((a - b) / scale)
    return float(1.0 / (1.0 + d))


# ── evaluation ───────────────────────────────────────────────────────────────

def evaluate(sims: dict[tuple[str, str], float], labels: dict[str, Optional[int]]) -> dict:
    from sklearn.metrics import roc_auc_score

    s, y = [], []
    for (a, b), v in sims.items():
        la, lb = labels.get(a), labels.get(b)
        if la is None or lb is None:
            continue
        s.append(v)
        y.append(int(la == lb))
    if len(set(y)) < 2:
        return {"auc": None, "n_pairs": len(s)}
    mean = lambda xs: sum(xs) / len(xs) if xs else 0.0  # noqa: E731
    same = [v for v, l in zip(s, y) if l == 1]
    diff = [v for v, l in zip(s, y) if l == 0]
    return {
        "auc": round(float(roc_auc_score(y, s)), 4),
        "n_pairs": len(s),
        "mean_same": round(mean(same), 4),
        "mean_diff": round(mean(diff), 4),
        "separation": round(mean(same) - mean(diff), 4),
    }


def run_corpus(name, provisions, labels, W, model) -> dict:
    by_doc: dict[str, list[str]] = {}
    for pid, text in provisions:
        by_doc.setdefault(pid.split("::")[0], []).append(text)
    by_doc = {d: v for d, v in by_doc.items() if len(v) >= 3}

    V = document_vectors(by_doc, model)
    docs = sorted(V)

    base = {d: baseline_profile(V[d]) for d in docs}
    base_sims = {(a, b): float(base[a] @ base[b]) for a, b in combinations(docs, 2)}

    struct = {d: structural_profile(V[d], W) for d in docs}
    M = np.vstack([struct[d] for d in docs])
    scale = M.std(axis=0) + 1e-9
    struct_sims = {(a, b): profile_similarity(struct[a], struct[b], scale)
                   for a, b in combinations(docs, 2)}

    return {
        "corpus": name,
        "n_documents": len(docs),
        "baseline_pooled_cosine": evaluate(base_sims, labels),
        "structural_readout": evaluate(struct_sims, labels),
        "readout_dims": int(W.shape[0]),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Downstream test of the structural readout.")
    p.add_argument("--ndrp-corpus", type=Path, required=True)
    p.add_argument("--dp-corpus", type=Path, required=True)
    p.add_argument("--dp-manifest", type=Path, required=True)
    p.add_argument("--model", default="sentence-transformers/LaBSE")
    p.add_argument("--fit-on", choices=["ndrp", "dp"], default="ndrp")
    p.add_argument("--skip", nargs="*", default=["kr_pipa", "za_popia"])
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)-7s %(message)s")

    ndrp = load_provisions(args.ndrp_corpus, (), None)
    dp = load_provisions(args.dp_corpus, args.skip, None)
    print(f"NDRP {len(ndrp)} provisions · DP {len(dp)} provisions")

    fit_src = ndrp if args.fit_on == "ndrp" else dp
    print(f"\nfitting property directions on {args.fit_on.upper()} "
          "(evaluated on both, so the other corpus is a clean transfer test)")
    w_d = fit_deontic_direction(fit_src, args.model)
    w_p = fit_polarity_direction(fit_src, args.model)
    dirs, names = [], []
    for w, nm in ((w_d, "deontic"), (w_p, "polarity")):
        if w is not None:
            dirs.append(w)
            names.append(nm)
    if not dirs:
        print("no directions could be fitted")
        return 2
    W = np.vstack(dirs)
    print(f"   directions: {names}")
    if len(dirs) == 2:
        print(f"   cos(deontic, polarity) = {float(dirs[0] @ dirs[1]):.4f}")

    # NDRP labels: administrative-panel mechanism, from the project's coding.
    from iggen.eval.mechanism import mechanism_of
    ndrp_labels = {}
    for pid, _t in ndrp:
        d = pid.split("::")[0]
        if d not in ndrp_labels:
            m = mechanism_of(d)
            ndrp_labels[d] = None if m is None else int(m == "admin")

    # DP labels: EU adequacy decisions — fully external ground truth.
    man = json.loads(args.dp_manifest.read_text())
    dp_labels = {d["id"]: (None if d.get("is_reference") else d.get("adequacy"))
                 for d in man.get("documents", [])}

    results = []
    for nm, provs, labs in (("NDRP (mechanism)", ndrp, ndrp_labels),
                            ("DP (EU adequacy)", dp, dp_labels)):
        r = run_corpus(nm, provs, labs, W, args.model)
        results.append(r)
        b, s = r["baseline_pooled_cosine"], r["structural_readout"]
        transfer = "" if nm.lower().startswith(args.fit_on) else "  [TRANSFER]"
        print(f"\n=== {nm}  ({r['n_documents']} docs){transfer}")
        print(f"   baseline pooled cosine   AUC {b['auc']}   sep {b.get('separation')}")
        print(f"   structural readout ({r['readout_dims']}d) AUC {s['auc']}   "
              f"sep {s.get('separation')}")

    out = {"model": args.model, "fitted_on": args.fit_on,
           "directions": names, "results": results}
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2))
        print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

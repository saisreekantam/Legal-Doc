#!/usr/bin/env python3
# iggen/probe/sae.py — (A) sparse dictionary over provision embeddings.
#
# WHY A SPARSE CODE, SPECIFICALLY. Every measurement in this project points at
# the same requirement and the same failure:
#
#   FE (presence/absence of specific functions)   AUC 0.990
#   NF (aggregate modal profile)                  AUC 0.562
#   aggregate property readout, downstream        AUC 0.539 (lost to 0.647)
#   crediting shared absence                      AUC 0.332 (below chance)
#
# The task needs to know WHICH institutional functions a document instantiates,
# and it needs shared absence excluded. A sparse code gives both natively: each
# provision activates a handful of dictionary atoms, and a document becomes the
# SET of atoms that fire in it -- presence/absence by construction, with no
# aggregation step to average the structure away.
#
# It also replaces agglomerative clustering, which we measured as only 0.71
# functionally coherent with mean separation -0.011 at the default setting.
#
# Trained unsupervised on provision embeddings, so the no-domain-schema claim
# survives. Top-k sparsity rather than an L1 penalty: k is interpretable as
# "how many functions can one provision perform", and top-k avoids the shrinkage
# and dead-latent pathologies of L1.

from __future__ import annotations

import argparse
import json
import logging
import sys
from itertools import combinations
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from iggen.probe.controls import encode_pooled
from iggen.probe.ssr import load_provisions

logger = logging.getLogger(__name__)


# ── model ────────────────────────────────────────────────────────────────────

def train_sae(X: np.ndarray, n_features: int = 1024, k: int = 16,
              epochs: int = 200, lr: float = 1e-3, seed: int = 0,
              device: Optional[str] = None):
    """
    Top-k sparse autoencoder. Returns (encoder_weight, decoder_weight, bias, stats).

    Tied initialisation and unit-norm decoder atoms, so each atom is a direction
    in embedding space and activation magnitudes stay comparable across atoms.
    """
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    Xt = torch.tensor(X, dtype=torch.float32, device=dev)
    d = X.shape[1]

    W_enc = nn.Parameter(torch.randn(n_features, d, device=dev) * (1.0 / np.sqrt(d)))
    b_enc = nn.Parameter(torch.zeros(n_features, device=dev))
    W_dec = nn.Parameter(W_enc.data.clone())
    b_dec = nn.Parameter(Xt.mean(0).clone())

    opt = torch.optim.Adam([W_enc, b_enc, W_dec, b_dec], lr=lr)
    n = len(Xt)
    batch = min(512, n)
    losses = []

    for ep in range(epochs):
        perm = torch.randperm(n, device=dev)
        tot = 0.0
        for i in range(0, n, batch):
            xb = Xt[perm[i:i + batch]]
            pre = (xb - b_dec) @ W_enc.T + b_enc
            # top-k: keep the k largest activations, zero the rest
            topv, topi = torch.topk(pre, k, dim=1)
            z = torch.zeros_like(pre).scatter_(1, topi, torch.relu(topv))
            rec = z @ W_dec + b_dec
            loss = ((rec - xb) ** 2).sum(dim=1).mean()

            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():   # keep dictionary atoms unit-norm
                W_dec.data /= (W_dec.data.norm(dim=1, keepdim=True) + 1e-8)
            tot += float(loss) * len(xb)
        losses.append(tot / n)

    with torch.no_grad():
        pre = (Xt - b_dec) @ W_enc.T + b_enc
        topv, topi = torch.topk(pre, k, dim=1)
        Z = torch.zeros_like(pre).scatter_(1, topi, torch.relu(topv))
        rec = Z @ W_dec + b_dec
        var = ((Xt - Xt.mean(0)) ** 2).sum().item()
        resid = ((Xt - rec) ** 2).sum().item()
        alive = int((Z > 0).any(dim=0).sum().item())

    return (W_enc.detach().cpu().numpy(), W_dec.detach().cpu().numpy(),
            b_enc.detach().cpu().numpy(), b_dec.detach().cpu().numpy(),
            {"final_loss": round(losses[-1], 5),
             "explained_variance": round(1 - resid / var, 4),
             "alive_features": alive, "n_features": n_features, "k": k})


def encode_sparse(X, W_enc, b_enc, b_dec, k) -> np.ndarray:
    pre = (X - b_dec) @ W_enc.T + b_enc
    idx = np.argpartition(-pre, k, axis=1)[:, :k]
    Z = np.zeros_like(pre)
    rows = np.arange(len(X))[:, None]
    Z[rows, idx] = np.maximum(pre[rows, idx], 0.0)
    return Z


# ── documents as sets of fired features ──────────────────────────────────────

def document_features(Z: np.ndarray, doc_ids: Sequence[str],
                      min_provisions: int = 1) -> dict[str, set]:
    """A document is the SET of dictionary atoms that fire anywhere in it."""
    counts: dict[str, dict[int, int]] = {}
    for z, d in zip(Z, doc_ids):
        c = counts.setdefault(d, {})
        for j in np.flatnonzero(z > 0):
            c[int(j)] = c.get(int(j), 0) + 1
    return {d: {j for j, n in c.items() if n >= min_provisions}
            for d, c in counts.items()}


def absence_aware_similarity(a: set, b: set) -> Optional[float]:
    """
    Union-denominator overlap: shared absence earns no credit.

    This is the one scoring property the project measured as essential --
    crediting features absent from both inflates similarity for sparse
    documents and drove AUC below chance (0.332).
    """
    union = a | b
    if not union:
        return None
    return len(a & b) / len(union)


def fixed_slot_similarity(a: set, b: set, n_features: int) -> float:
    """Ablation: credit shared absence, i.e. Hamming-style over all atoms."""
    agree = n_features - len(a ^ b)
    return agree / n_features


def evaluate(sims, labels) -> dict:
    from sklearn.metrics import roc_auc_score
    s, y = [], []
    for (a, b), v in sims.items():
        la, lb = labels.get(a), labels.get(b)
        if la is None or lb is None or v is None:
            continue
        s.append(v)
        y.append(int(la == lb))
    if len(set(y)) < 2:
        return {"auc": None, "n_pairs": len(s)}
    mean = lambda xs: sum(xs) / len(xs) if xs else 0.0  # noqa: E731
    same = [v for v, l in zip(s, y) if l == 1]
    diff = [v for v, l in zip(s, y) if l == 0]
    return {"auc": round(float(roc_auc_score(y, s)), 4), "n_pairs": len(s),
            "mean_same": round(mean(same), 4), "mean_diff": round(mean(diff), 4),
            "separation": round(mean(same) - mean(diff), 4)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="(A) sparse dictionary over provisions.")
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--labels", choices=["mechanism", "manifest"], default="mechanism")
    p.add_argument("--manifest", type=Path, default=None)
    p.add_argument("--model", default="sentence-transformers/LaBSE")
    p.add_argument("--skip", nargs="*", default=[])
    p.add_argument("--n-features", type=int, nargs="+", default=[256, 512, 1024])
    p.add_argument("--k", type=int, nargs="+", default=[8, 16, 32])
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)-7s %(message)s")

    provisions = load_provisions(args.corpus, args.skip, None)
    texts = [" ".join(t.split()) for _pid, t in provisions]
    doc_ids = [pid.split("::")[0] for pid, _t in provisions]
    keep = [i for i, t in enumerate(texts) if len(t) >= 60]
    texts = [texts[i] for i in keep]
    doc_ids = [doc_ids[i] for i in keep]
    print(f"{len(texts)} provisions across {len(set(doc_ids))} documents")

    X = encode_pooled(texts, args.model)
    print(f"encoded {X.shape}\n")

    if args.labels == "mechanism":
        from iggen.eval.mechanism import mechanism_of
        labels = {}
        for d in set(doc_ids):
            m = mechanism_of(d)
            labels[d] = None if m is None else int(m == "admin")
    else:
        man = json.loads(args.manifest.read_text())
        labels = {d["id"]: (None if d.get("is_reference") else d.get("adequacy"))
                  for d in man.get("documents", [])}
    n_lab = sum(1 for v in labels.values() if v is not None)
    print(f"labels: {n_lab} labelled documents "
          f"({sum(1 for v in labels.values() if v == 1)} positive)\n")

    rows = []
    print(f"{'n_feat':>7}{'k':>4}{'alive':>7}{'expl.var':>10}"
          f"{'dims/doc':>10}{'AUC(union)':>12}{'AUC(fixed)':>12}")
    for nf in args.n_features:
        for k in args.k:
            if k >= nf:
                continue
            W_enc, W_dec, b_enc, b_dec, stats = train_sae(
                X, n_features=nf, k=k, epochs=args.epochs)
            Z = encode_sparse(X, W_enc, b_enc, b_dec, k)
            feats = document_features(Z, doc_ids)
            docs = sorted(feats)
            union_sims = {(a, b): absence_aware_similarity(feats[a], feats[b])
                          for a, b in combinations(docs, 2)}
            fixed_sims = {(a, b): fixed_slot_similarity(feats[a], feats[b], nf)
                          for a, b in combinations(docs, 2)}
            ev_u = evaluate(union_sims, labels)
            ev_f = evaluate(fixed_sims, labels)
            mean_dims = float(np.mean([len(feats[d]) for d in docs]))
            rows.append({"n_features": nf, "k": k, **stats,
                         "mean_features_per_doc": round(mean_dims, 1),
                         "union": ev_u, "fixed_slot": ev_f})
            au = ev_u["auc"] if ev_u["auc"] is not None else float("nan")
            af = ev_f["auc"] if ev_f["auc"] is not None else float("nan")
            print(f"{nf:>7}{k:>4}{stats['alive_features']:>7}"
                  f"{stats['explained_variance']:>10.3f}{mean_dims:>10.1f}"
                  f"{au:>12.4f}{af:>12.4f}")

    best = max((r for r in rows if r["union"]["auc"] is not None),
               key=lambda r: r["union"]["auc"], default=None)
    if best:
        print(f"\nbest: n_features={best['n_features']} k={best['k']}  "
              f"AUC(union)={best['union']['auc']}  "
              f"sep={best['union']['separation']}  "
              f"vs AUC(fixed-slot)={best['fixed_slot']['auc']}")

    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=2))
        print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

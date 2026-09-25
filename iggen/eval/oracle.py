# iggen/eval/oracle.py — what are MALDCA's 44 attributes actually buying?
#
# Five representational interventions have now failed to close the gap between
# induced structure (~0.80 held out) and MALDCA (0.994). The hypothesis worth
# testing is that the gap is not representational at all:
#
#   the induced dimensions may already CONTAIN the structural information,
#   and what the hand-authored schema supplies is RELEVANCE -- which of the
#   many institutional functions in a corpus matter for the comparison.
#
# That is a distinction between representation learning and task-defined
# relevance, and it is separable by experiment. Three weightings over the SAME
# induced dimensions, differing only in where the weights come from:
#
#   uniform    every induced dimension counts equally           (current iggen)
#   schema     weight = similarity to the nearest of MALDCA's 44 attribute
#              descriptions. The attribute TEXT supplies relevance; the
#              attributes are never used to build the representation.
#   fitted     weights fitted to the mechanism labels themselves. A pure
#              relevance oracle and therefore an UPPER BOUND on what any
#              relevance signal could buy on this representation.
#
# `fitted` is reported both in-sample (a ceiling, not a result) and under
# leave-one-document-out (weights fitted on 26 documents, applied to the 27th)
# so the honest generalizing number is visible next to the ceiling.
#
# If `fitted` under LODO jumps toward 0.98, the representation was sufficient
# and only relevance was missing. If it stays near 0.85, the hand-coded schema
# is contributing something the induced representation does not contain.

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

from iggen.agents.compare import Comparator
from iggen.agents.induce import DimensionInducer
from iggen.agents.profile import Profiler
from iggen.config import CACHE_PATH
from iggen.core.cache import Cache
from iggen.core.embed import Embedder
from iggen.core.schema import DocumentProfile, InducedDimension, Statement
from iggen.eval.keymatrix import KEYS, rekey
from iggen.eval.mechanism import auc, mechanism_of
from iggen.eval.merge import dimension_centroids, merge_dimensions
from iggen.eval.sweep import load_statements

logger = logging.getLogger(__name__)


# ── weightings ───────────────────────────────────────────────────────────────

def schema_weights(
    dimensions: Sequence[InducedDimension],
    statements: Sequence[Statement],
    embedder: Embedder,
    power: float = 2.0,
) -> dict[str, float]:
    """
    Relevance from MALDCA's 44 attribute descriptions.

    Each induced dimension is weighted by its similarity to the nearest
    hand-written attribute: dimensions the schema cares about count more.
    The attributes contribute ONLY relevance here -- they never touch how the
    dimensions were induced or how documents were profiled.
    """
    from iggen.eval.recovery import attribute_text, dimension_text, load_maldca_attributes

    attrs = load_maldca_attributes()
    attr_vecs = embedder.encode([attribute_text(n, m) for n, m in attrs.items()])
    by_id = {s.statement_id: s for s in statements}
    dim_vecs = embedder.encode([dimension_text(d, by_id) for d in dimensions])

    sims = np.clip(dim_vecs @ attr_vecs.T, -1.0, 1.0).max(axis=1)
    sims = np.maximum(sims, 0.0) ** power
    if sims.max() > 0:
        sims = sims / sims.max()
    return {d.dimension_id: float(w) for d, w in zip(dimensions, sims)}


def fit_weights(
    dimensions: Sequence[InducedDimension],
    profiles: dict[str, DocumentProfile],
    doc_ids: Sequence[str],
    mech: dict[str, Optional[str]],
    train_docs: Optional[Sequence[str]] = None,
) -> dict[str, float]:
    """
    Fit per-dimension relevance to the mechanism labels.

    For each dimension, measure how much its agreement pattern separates
    same-mechanism from cross-mechanism pairs, and use the positive part of
    that separation as its weight. Deliberately a simple, closed-form,
    non-iterative estimator: the point is to bound what relevance can buy on
    this representation, not to fit a strong classifier.
    """
    train_docs = list(train_docs if train_docs is not None else doc_ids)
    weights: dict[str, float] = {}

    for d in dimensions:
        same, cross = [], []
        for a, b in combinations(train_docs, 2):
            if not (mech.get(a) and mech.get(b)):
                continue
            ia = profiles[a].instances.get(d.dimension_id)
            ib = profiles[b].instances.get(d.dimension_id)
            if ia is None or ib is None:
                continue
            if not ia.present and not ib.present:
                continue                       # shared absence excluded, as in scoring
            v = 1.0 if (ia.present and ib.present) else 0.0
            (same if mech[a] == mech[b] else cross).append(v)
        if not same or not cross:
            weights[d.dimension_id] = 0.0
            continue
        weights[d.dimension_id] = max(0.0, float(np.mean(same) - np.mean(cross)))

    hi = max(weights.values()) if weights else 0.0
    if hi > 0:
        weights = {k: v / hi for k, v in weights.items()}
    return weights


# ── scoring ──────────────────────────────────────────────────────────────────

def score(
    dimensions: Sequence[InducedDimension],
    profiles: dict[str, DocumentProfile],
    doc_ids: Sequence[str],
    mech: dict[str, Optional[str]],
    embedder: Embedder,
    weights: Optional[dict[str, float]],
    reference_id: Optional[str],
    eval_pairs: Optional[Sequence[tuple[str, str]]] = None,
) -> dict:
    comparator = Comparator(dimensions, embedder=embedder, weights=weights)
    pairs = eval_pairs if eval_pairs is not None else list(combinations(doc_ids, 2))

    scores, labels = [], []
    for a, b in pairs:
        if not (mech.get(a) and mech.get(b)):
            continue
        labels.append(int(mech[a] == mech[b]))
        scores.append(comparator.score_pair(profiles[a], profiles[b]).convergence)

    conf_auc = None
    if reference_id and reference_id in profiles:
        conf = comparator.score_all_conformity(profiles, reference_id)
        cs = [c.conformity for c in conf if mech.get(c.doc)]
        cl = [int(mech[c.doc] == "admin") for c in conf if mech.get(c.doc)]
        conf_auc = auc(cs, cl)

    mean = lambda xs: (sum(xs) / len(xs)) if xs else 0.0  # noqa: E731
    same = [s for s, l in zip(scores, labels) if l == 1]
    cross = [s for s, l in zip(scores, labels) if l == 0]
    return {
        "n_pairs": len(scores),
        "auc_union": auc(scores, labels),
        "delta_union": round(mean(same) - mean(cross), 4),
        "auc_conformity": conf_auc,
    }


def build(
    statements: Sequence[Statement],
    key: str,
    base_distance: float,
    target: Optional[int],
    embedder: Embedder,
    doc_ids: Sequence[str],
):
    keyed = [s for s in rekey(statements, KEYS[key]) if s.function_phrase.strip()]
    dims = DimensionInducer(
        embedder=embedder, distance_threshold=base_distance
    ).induce(keyed, n_docs=len(doc_ids))
    if target:
        cents = dimension_centroids(dims, keyed, embedder)
        dims = merge_dimensions(dims, cents, target, len(doc_ids))
    profiles = Profiler().build(doc_ids, keyed, dims)
    return keyed, dims, profiles


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Oracle relevance weighting.")
    p.add_argument("--statements", type=Path, required=True)
    p.add_argument("--reference", default="UDRP_Policy_ICANN_2024")
    p.add_argument("--key", default="I+Bdir")
    p.add_argument("--base-distance", type=float, default=0.30)
    p.add_argument("--target", type=int, default=35)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)-7s %(message)s")

    statements = load_statements(args.statements)
    doc_ids = sorted({s.doc_id for s in statements})
    mech = {d: mechanism_of(d) for d in doc_ids}
    embedder = Embedder(cache=Cache(CACHE_PATH))

    keyed, dims, profiles = build(
        statements, args.key, args.base_distance, args.target, embedder, doc_ids
    )
    print(f"{len(dims)} induced dimensions over {len(doc_ids)} documents\n")

    rows = []

    r = score(dims, profiles, doc_ids, mech, embedder, None, args.reference)
    r["weighting"] = "uniform (current iggen)"
    rows.append(r)

    w_schema = schema_weights(dims, keyed, embedder)
    r = score(dims, profiles, doc_ids, mech, embedder, w_schema, args.reference)
    r["weighting"] = "schema oracle (44 attribute texts)"
    rows.append(r)

    w_fit = fit_weights(dims, profiles, doc_ids, mech)
    r = score(dims, profiles, doc_ids, mech, embedder, w_fit, args.reference)
    r["weighting"] = "fitted oracle, IN-SAMPLE (ceiling)"
    rows.append(r)

    # Leave-one-document-out on the WEIGHTS only: the representation is fixed,
    # weights are fitted on 26 documents and applied to pairs involving the 27th.
    lodo_scores, lodo_labels = [], []
    for held in doc_ids:
        train = [d for d in doc_ids if d != held]
        w = fit_weights(dims, profiles, doc_ids, mech, train_docs=train)
        comparator = Comparator(dims, embedder=embedder, weights=w)
        for other in train:
            if not (mech.get(held) and mech.get(other)):
                continue
            lodo_labels.append(int(mech[held] == mech[other]))
            lodo_scores.append(
                comparator.score_pair(profiles[held], profiles[other]).convergence
            )
    rows.append({
        "weighting": "fitted oracle, LODO weights",
        "n_pairs": len(lodo_scores),
        "auc_union": auc(lodo_scores, lodo_labels),
        "delta_union": None,
        "auc_conformity": None,
    })

    lines = [
        "# Oracle relevance — what are the 44 attributes buying?",
        "",
        f"Same {len(dims)} induced dimensions and the same document profiles "
        "throughout. **Only the per-dimension weights change.** The attributes "
        "supply relevance only; they never touch how dimensions were induced or "
        "how documents were profiled.",
        "",
        "| Weighting | pairs | AUC | Δsep | conformity AUC |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        ds = "—" if r["delta_union"] is None else f"{r['delta_union']:+.3f}"
        ca = "—" if r["auc_conformity"] is None else f"{r['auc_conformity']:.3f}"
        lines.append(
            f"| {r['weighting']} | {r['n_pairs']} | **{r['auc_union']:.3f}** | {ds} | {ca} |"
        )
    lines.append("")
    text = "\n".join(lines)
    print(text)

    if args.out:
        Path(args.out).write_text(text)
        Path(args.out).with_suffix(".json").write_text(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

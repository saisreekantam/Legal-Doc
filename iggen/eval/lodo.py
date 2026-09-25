# iggen/eval/lodo.py — leave-one-document-out induction.
#
# THE THREAT THIS ADDRESSES: every number reported so far was produced by
# inducing dimensions on all 27 documents and then scoring pairs among those
# same 27. The two-stage configuration (fine base -> merge) was additionally
# SELECTED on those same 325 pairs. So "AUC 0.853" could be measuring how well
# the induced schema fits the corpus it was induced from.
#
# THE UNIT OF GENERALIZATION IS THE DOCUMENT, NOT THE STATEMENT. A random
# statement-level split would put some of Estonia's provisions in train and
# some in test, leaking that jurisdiction's drafting conventions, vocabulary
# and function distribution across the boundary. The question that matters is
# whether a schema induced from 26 jurisdictions describes a 27th it has never
# seen -- which is exactly the deployment case.
#
# PROTOCOL, per fold d:
#   1. remove document d entirely
#   2. induce fine-grained dimensions on the remaining 26
#   3. merge dimensions to the target -- still without seeing d
#   4. project EVERY document (including d) onto the learned centroids by
#      nearest-centroid assignment
#   5. score only the 26 pairs involving d
#   aggregate: 27 folds x 26 pairs = 351 pair scores, each produced by a
#   schema that never saw one of its two documents
#
# Step 4 projects the training documents too, rather than reading their cluster
# membership directly. That keeps profile construction identical on both sides
# of the split; otherwise the held-out document would be scored by a different
# procedure from its partners and the comparison would be confounded.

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
from iggen.agents.induce import DimensionInducer, discriminativeness
from iggen.agents.profile import Profiler
from iggen.config import CACHE_PATH
from iggen.core.cache import Cache
from iggen.core.embed import Embedder
from iggen.core.schema import InducedDimension, Statement
from iggen.eval.keymatrix import KEYS, rekey
from iggen.eval.mechanism import auc, mechanism_of
from iggen.eval.merge import dimension_centroids, merge_dimensions
from iggen.eval.sweep import load_statements

logger = logging.getLogger(__name__)

# A statement joins a learned dimension only if it is at least this similar to
# the nearest centroid. Below it, the statement is unassigned -- which becomes
# institutional ABSENCE downstream, so the floor must not be so high that a
# genuinely present function is recorded as missing, nor so low that every
# statement lands somewhere.
PROJECT_SIM_FLOOR = 0.55


def project(
    statements: Sequence[Statement],
    dimensions: Sequence[InducedDimension],
    centroids: np.ndarray,
    embedder: Embedder,
    sim_floor: float = PROJECT_SIM_FLOOR,
) -> list[InducedDimension]:
    """
    Assign statements to learned dimensions by nearest centroid.

    Returns fresh InducedDimension objects whose membership is the projection,
    so downstream profiling is identical to the in-sample path.
    """
    usable = [s for s in statements if s.function_phrase.strip()]
    if not usable or centroids.size == 0:
        return [
            InducedDimension(dimension_id=d.dimension_id, label=d.label)
            for d in dimensions
        ]

    vecs = embedder.encode([s.function_phrase for s in usable])
    sims = np.clip(vecs @ centroids.T, -1.0, 1.0)
    best = sims.argmax(axis=1)
    best_sim = sims.max(axis=1)

    members: dict[int, list[Statement]] = {}
    for i, (j, sim) in enumerate(zip(best, best_sim)):
        if sim >= sim_floor:
            members.setdefault(int(j), []).append(usable[i])

    out = []
    for j, d in enumerate(dimensions):
        hits = members.get(j, [])
        docs = sorted({s.doc_id for s in hits})
        out.append(InducedDimension(
            dimension_id=d.dimension_id,
            label=d.label,
            member_statement_ids=[s.statement_id for s in hits],
            doc_ids=docs,
            doc_freq=len(docs),
            discriminativeness=d.discriminativeness,
        ))
    return out


def run_fold(
    statements: Sequence[Statement],
    all_docs: Sequence[str],
    held_out: str,
    key: str,
    base_distance: float,
    target: Optional[int],
    embedder: Embedder,
    reference_id: Optional[str],
    sim_floor: float,
) -> dict:
    train_docs = [d for d in all_docs if d != held_out]
    train_stmts = [s for s in statements if s.doc_id != held_out]

    # ── induce on 26 documents only ──────────────────────────────────────────
    base = DimensionInducer(
        embedder=embedder, distance_threshold=base_distance
    ).induce(train_stmts, n_docs=len(train_docs))
    if not base:
        return {"held_out": held_out, "error": "no dimensions induced"}

    if target:
        cents = dimension_centroids(base, train_stmts, embedder)
        dims = merge_dimensions(base, cents, target, len(train_docs))
    else:
        dims = base

    centroids = dimension_centroids(dims, train_stmts, embedder)
    keep = np.flatnonzero(np.linalg.norm(centroids, axis=1) > 1e-9)
    dims = [dims[i] for i in keep]
    centroids = centroids[keep]
    if not dims:
        return {"held_out": held_out, "error": "no usable centroids"}

    # ── project every document onto the learned schema ───────────────────────
    projected = project(statements, dims, centroids, embedder, sim_floor)
    profiles = Profiler().build(all_docs, statements, projected)
    comparator = Comparator(projected, embedder=embedder)

    mech = {d: mechanism_of(d) for d in all_docs}
    rows = []
    for other in all_docs:
        if other == held_out:
            continue
        if not (mech.get(held_out) and mech.get(other)):
            continue
        rows.append({
            "a": held_out,
            "b": other,
            "same_mechanism": int(mech[held_out] == mech[other]),
            "convergence": comparator.score_pair(
                profiles[held_out], profiles[other]
            ).convergence,
        })

    conf = None
    if reference_id and reference_id != held_out and reference_id in profiles:
        conf = comparator.score_conformity(
            profiles[held_out], profiles[reference_id]
        ).conformity

    return {
        "held_out": held_out,
        "n_dimensions": len(dims),
        "n_dims_present_heldout": len(profiles[held_out].present_dimensions()),
        "mechanism": mech.get(held_out),
        "conformity": conf,
        "pairs": rows,
    }


def run(
    statements: Sequence[Statement],
    key: str,
    base_distance: float,
    target: Optional[int],
    embedder: Embedder,
    reference_id: Optional[str],
    sim_floor: float = PROJECT_SIM_FLOOR,
) -> dict:
    all_docs = sorted({s.doc_id for s in statements})
    keyed = [s for s in rekey(statements, KEYS[key]) if s.function_phrase.strip()]

    folds = []
    for i, held in enumerate(all_docs, start=1):
        fold = run_fold(keyed, all_docs, held, key, base_distance, target,
                        embedder, reference_id, sim_floor)
        folds.append(fold)
        if "error" in fold:
            print(f"  [{i:>2}/{len(all_docs)}] {held[:38]:<40} ERROR {fold['error']}")
            continue
        print(f"  [{i:>2}/{len(all_docs)}] {held[:38]:<40} "
              f"dims={fold['n_dimensions']:>3} "
              f"present={fold['n_dims_present_heldout']:>3} "
              f"pairs={len(fold['pairs']):>3} "
              f"conf={'  -  ' if fold['conformity'] is None else format(fold['conformity'], '.3f')}")

    scores, labels = [], []
    for f in folds:
        for p in f.get("pairs", []):
            scores.append(p["convergence"])
            labels.append(p["same_mechanism"])

    conf_scores, conf_labels = [], []
    for f in folds:
        if f.get("conformity") is not None and f.get("mechanism"):
            conf_scores.append(f["conformity"])
            conf_labels.append(int(f["mechanism"] == "admin"))

    mean = lambda xs: (sum(xs) / len(xs)) if xs else 0.0  # noqa: E731
    same = [s for s, l in zip(scores, labels) if l == 1]
    cross = [s for s, l in zip(scores, labels) if l == 0]

    return {
        "key": key,
        "base_distance": base_distance,
        "target": target,
        "sim_floor": sim_floor,
        "n_folds": len(folds),
        "n_pairs": len(scores),
        "auc_union": auc(scores, labels),
        "same_union": round(mean(same), 4),
        "cross_union": round(mean(cross), 4),
        "delta_union": round(mean(same) - mean(cross), 4),
        "auc_conformity": auc(conf_scores, conf_labels) if conf_scores else None,
        "mean_dimensions": round(mean([f.get("n_dimensions", 0) for f in folds]), 1),
        "folds": [{k: v for k, v in f.items() if k != "pairs"} for f in folds],
    }


def render(results: list[dict]) -> str:
    lines = [
        "# Leave-one-document-out induction",
        "",
        "Every fold removes one jurisdiction, induces and merges dimensions on "
        "the remaining 26, then projects all documents onto that schema and "
        "scores only the pairs involving the held-out document. **The held-out "
        "jurisdiction is never seen during induction or merging.**",
        "",
        "The document, not the statement, is the unit of generalization: a "
        "statement-level split would leak a jurisdiction's drafting conventions "
        "and function distribution across the boundary.",
        "",
        "| Configuration | mean dims | LODO AUC | Δsep | LODO conformity AUC |",
        "|---|---|---|---|---|",
    ]
    for r in results:
        name = (f"`{r['key']}` d={r['base_distance']}"
                + (f" → merge {r['target']}" if r["target"] else " (no merge)"))
        ca = r["auc_conformity"]
        lines.append(
            f"| {name} | {r['mean_dimensions']} | **{r['auc_union']:.3f}** | "
            f"{r['delta_union']:+.3f} | "
            f"{'—' if ca is None else format(ca, '.3f')} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Leave-one-document-out induction.")
    p.add_argument("--statements", type=Path, required=True)
    p.add_argument("--reference", default="UDRP_Policy_ICANN_2024")
    p.add_argument("--key", default="I+Bdir")
    p.add_argument("--configs", nargs="+", default=["0.45:0", "0.30:35", "0.35:45"],
                   help="base_distance:merge_target pairs; target 0 = no merge")
    p.add_argument("--sim-floor", type=float, default=PROJECT_SIM_FLOOR)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)-7s %(message)s")

    statements = load_statements(args.statements)
    embedder = Embedder(cache=Cache(CACHE_PATH))

    results = []
    for cfg in args.configs:
        base_s, target_s = cfg.split(":")
        base, target = float(base_s), int(target_s) or None
        print(f"\n=== base={base} target={target or 'none'} ===")
        results.append(run(statements, args.key, base, target, embedder,
                           args.reference, args.sim_floor))

    text = render(results)
    print("\n" + text)
    if args.out:
        Path(args.out).write_text(text)
        Path(args.out).with_suffix(".json").write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

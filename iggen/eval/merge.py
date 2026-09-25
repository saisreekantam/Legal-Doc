# iggen/eval/merge.py — TIER 2: second-stage merging over induced dimensions.
#
# Tier 1 §3 showed that reaching fewer dimensions by RAISING the clustering
# threshold produces worse clusters, not better ones: mean size 8.2 -> 27.9,
# intra-cluster similarity 0.674 -> 0.462, and 97% of clusters ending up
# closer to another cluster's centroid than to their own members. Parsimony
# bought that way is over-merging.
#
# This tests the other route to parsimony. Instead of loosening the threshold
# over STATEMENTS, induce a fine-grained space first and then merge whole
# DIMENSIONS -- coherent groups joining coherent groups, rather than individual
# statements being swept into ever-larger blobs. The two operations reach the
# same dimension count by different paths and there is no reason to expect the
# same clusters.
#
# THE STOPPING CRITERION IS COHERENCE, NOT COUNT. Tier 1's mistake was treating
# "65 dimensions" as intrinsically better than "162". Here every merge level is
# scored on separation (intra-cluster similarity minus nearest-other-cluster
# similarity) alongside AUC, and the level chosen is the one that maximises
# coherence -- which may be no merging at all. That outcome is a real result,
# not a failure.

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
from iggen.config import CACHE_PATH, MAX_DOC_FREQ_FRAC, MIN_DOC_FREQ_ABS, MIN_DOC_FREQ_FRAC
from iggen.core.cache import Cache
from iggen.core.embed import Embedder
from iggen.core.schema import InducedDimension, Statement
from iggen.eval.coherence import intrinsic
from iggen.eval.keymatrix import KEYS, rekey
from iggen.eval.mechanism import auc, mechanism_of
from iggen.eval.sweep import load_statements

logger = logging.getLogger(__name__)


def dimension_centroids(
    dimensions: Sequence[InducedDimension],
    statements: Sequence[Statement],
    embedder: Embedder,
) -> np.ndarray:
    """One L2-normalized centroid per induced dimension."""
    by_id = {s.statement_id: s for s in statements}
    rows = []
    for d in dimensions:
        phrases = [
            by_id[sid].function_phrase for sid in d.member_statement_ids
            if sid in by_id and by_id[sid].function_phrase.strip()
        ]
        if not phrases:
            rows.append(None)
            continue
        vecs = embedder.encode(phrases)
        c = vecs.mean(axis=0)
        n = np.linalg.norm(c)
        rows.append(c / n if n > 1e-9 else None)
    dim = next((r.shape[0] for r in rows if r is not None), 0)
    return np.vstack([
        r if r is not None else np.zeros(dim, dtype=np.float32) for r in rows
    ]).astype(np.float32)


def merge_dimensions(
    dimensions: Sequence[InducedDimension],
    centroids: np.ndarray,
    n_target: int,
    n_docs: int,
    refilter: bool = True,
) -> list[InducedDimension]:
    """
    Agglomerate induced dimensions down to `n_target` groups.

    After merging, document frequency changes (a merged dimension spans the
    union of its parts' documents), so the discriminativeness filter is
    re-applied: a merge that lands a dimension in every document has destroyed
    its comparative value and must be dropped, exactly as at first induction.
    """
    if n_target >= len(dimensions):
        return list(dimensions)

    from sklearn.cluster import AgglomerativeClustering

    keep = np.flatnonzero(np.linalg.norm(centroids, axis=1) > 1e-9)
    labels_full = np.full(len(dimensions), -1, dtype=int)
    sub = centroids[keep]
    n_target = min(n_target, len(keep))
    labels_full[keep] = AgglomerativeClustering(
        n_clusters=n_target, metric="cosine", linkage="average"
    ).fit_predict(sub)

    merged: list[InducedDimension] = []
    for label in sorted(set(labels_full[labels_full >= 0].tolist())):
        idx = np.flatnonzero(labels_full == label)
        parts = [dimensions[i] for i in idx]
        member_ids: list[str] = []
        doc_ids: set[str] = set()
        for p in parts:
            member_ids.extend(p.member_statement_ids)
            doc_ids.update(p.doc_ids)
        df = len(doc_ids)
        # Label from the largest constituent: the merge's dominant function.
        biggest = max(parts, key=lambda p: len(p.member_statement_ids))
        merged.append(InducedDimension(
            dimension_id=f"M{label:04d}",
            label=biggest.label,
            member_statement_ids=member_ids,
            doc_ids=sorted(doc_ids),
            doc_freq=df,
            discriminativeness=discriminativeness(df, n_docs),
        ))

    if not refilter:
        return merged

    lo = max(MIN_DOC_FREQ_ABS, int(round(MIN_DOC_FREQ_FRAC * n_docs)))
    hi = max(lo, int(MAX_DOC_FREQ_FRAC * n_docs))
    kept = [d for d in merged if lo <= d.doc_freq <= hi]
    if len(kept) < len(merged):
        logger.info(
            "Merge to %d: %d/%d dimensions dropped by discriminativeness refilter",
            n_target, len(merged) - len(kept), len(merged),
        )
    return kept


def evaluate_level(
    dimensions: Sequence[InducedDimension],
    statements: Sequence[Statement],
    doc_ids: Sequence[str],
    mech: dict[str, Optional[str]],
    embedder: Embedder,
    reference_id: Optional[str],
) -> dict:
    profiles = Profiler().build(doc_ids, statements, dimensions)
    comparator = Comparator(dimensions, embedder=embedder)

    scores: list[float] = []
    labels: list[int] = []
    for a, b in combinations(doc_ids, 2):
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
    present = [len(p.present_dimensions()) for p in profiles.values()]

    coh = intrinsic(dimensions, statements, embedder)
    return {
        "n_dimensions": len(dimensions),
        "mean_dims_per_doc": round(mean(present), 2),
        "mean_doc_freq": round(mean([d.doc_freq for d in dimensions]), 2),
        "auc_union": auc(scores, labels),
        "same_union": round(mean(same), 4),
        "cross_union": round(mean(cross), 4),
        "delta_union": round(mean(same) - mean(cross), 4),
        "auc_conformity": conf_auc,
        "mean_intra_similarity": coh.get("mean_intra_similarity"),
        "mean_separation": coh.get("mean_separation"),
        "weighted_separation": coh.get("weighted_separation"),
        "frac_negative_separation": coh.get("frac_clusters_negative_separation"),
        "mean_cluster_size": coh.get("mean_cluster_size"),
    }


def run(
    statements: Sequence[Statement],
    key: str,
    base_distance: float,
    targets: Sequence[int],
    embedder: Embedder,
    reference_id: Optional[str],
) -> list[dict]:
    doc_ids = sorted({s.doc_id for s in statements})
    mech = {d: mechanism_of(d) for d in doc_ids}

    keyed = [s for s in rekey(statements, KEYS[key]) if s.function_phrase.strip()]
    base = DimensionInducer(
        embedder=embedder, distance_threshold=base_distance
    ).induce(keyed, n_docs=len(doc_ids))
    centroids = dimension_centroids(base, keyed, embedder)
    print(f"base: key={key} d={base_distance} -> {len(base)} dimensions\n")

    rows = []
    for target in sorted(set(list(targets) + [len(base)]), reverse=True):
        dims = merge_dimensions(base, centroids, target, len(doc_ids))
        cell = evaluate_level(dims, keyed, doc_ids, mech, embedder, reference_id)
        cell.update({"key": key, "base_distance": base_distance, "target": target})
        rows.append(cell)
        ca = cell["auc_conformity"]
        print(f"  target={target:>4} -> dims={cell['n_dimensions']:>4} "
              f"size={cell['mean_cluster_size']:>6} "
              f"intra={cell['mean_intra_similarity']:.3f} "
              f"sep={cell['mean_separation']:+.3f} "
              f"neg={cell['frac_negative_separation']:.2f} "
              f"AUC={cell['auc_union']:.3f} "
              f"conf={'  -  ' if ca is None else format(ca, '.3f')}")
    return rows


def render(rows: list[dict]) -> str:
    ordered = sorted(rows, key=lambda r: -r["n_dimensions"])
    best_auc = max(ordered, key=lambda r: r["auc_union"] or 0)
    best_sep = max(ordered, key=lambda r: r["mean_separation"] or -9)

    lines = [
        "# Tier 2 — second-stage merging over induced dimensions",
        "",
        "Fine-grained induction first, then whole DIMENSIONS are merged — as "
        "opposed to reaching the same count by loosening the statement-level "
        "threshold, which Tier 1 §3 showed produces larger, looser, worse-"
        "separated clusters.",
        "",
        "**The stopping criterion is coherence, not count.** Tier 1's error was "
        "treating fewer dimensions as intrinsically better.",
        "",
        "| dims | mean size | intra-sim | separation | % sep<0 | dims/doc | mean doc freq | AUC | conf AUC |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in ordered:
        ca = r["auc_conformity"]
        lines.append(
            f"| {r['n_dimensions']} | {r['mean_cluster_size']} | "
            f"{r['mean_intra_similarity']:.3f} | **{r['mean_separation']:+.3f}** | "
            f"{r['frac_negative_separation']:.0%} | {r['mean_dims_per_doc']} | "
            f"{r['mean_doc_freq']} | **{r['auc_union']:.3f}** | "
            f"{'—' if ca is None else format(ca, '.3f')} |"
        )
    lines += [
        "",
        f"**Best AUC** at {best_auc['n_dimensions']} dimensions "
        f"({best_auc['auc_union']:.3f}, separation {best_auc['mean_separation']:+.3f}).",
        f"**Best coherence** at {best_sep['n_dimensions']} dimensions "
        f"(separation {best_sep['mean_separation']:+.3f}, AUC {best_sep['auc_union']:.3f}).",
        "",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Tier 2: hierarchical dimension merging.")
    p.add_argument("--statements", type=Path, required=True)
    p.add_argument("--reference", default="UDRP_Policy_ICANN_2024")
    p.add_argument("--key", default="I+Bdir")
    p.add_argument("--base-distance", type=float, default=0.45)
    p.add_argument("--targets", type=int, nargs="+",
                   default=[130, 110, 90, 75, 65, 50, 40, 30])
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)-7s %(message)s")

    statements = load_statements(args.statements)
    embedder = Embedder(cache=Cache(CACHE_PATH))
    rows = run(statements, args.key, args.base_distance, args.targets,
               embedder, args.reference)
    text = render(rows)
    print("\n" + text)

    if args.out:
        Path(args.out).write_text(text)
        Path(args.out).with_suffix(".json").write_text(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

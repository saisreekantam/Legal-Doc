# iggen/eval/coherence.py — are the induced dimensions semantically real?
#
# Experiment 1 claimed `A+D+Cac+I` is better than the baseline because it
# reaches higher AUC with 65 dimensions instead of 162, at higher mean
# document frequency. That claim needs semantic evidence: fewer clusters is
# only better if each cluster is a genuine, coherent institutional function
# rather than an accidental merge of unrelated statements.
#
# Two kinds of evidence, deliberately separated:
#
#   INTRINSIC   geometry of the clustering itself -- intra-cluster similarity,
#               nearest-other-cluster similarity, separation, silhouette. Cheap
#               and complete, but circular in the same way the recovery
#               experiment was: it scores an embedding-derived clustering with
#               the embedding that produced it. It can detect a clustering that
#               is geometrically incoherent; it cannot certify that a coherent
#               cluster is legally meaningful.
#
#   ADJUDICATED a blind sheet of sampled clusters, each shown as member
#               statements with no cluster label, for a human or an independent
#               model to judge: do these perform the SAME institutional
#               function? (same / partially / different). This is the evidence
#               that actually supports the claim, and it is the same design as
#               the annotation pilot -- blind, stratified, scored separately.
#
# Reported together, never merged into one number.

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from iggen.agents.induce import DimensionInducer
from iggen.config import CACHE_PATH
from iggen.core.cache import Cache
from iggen.core.embed import Embedder
from iggen.core.schema import InducedDimension, Statement
from iggen.eval.keymatrix import KEYS, rekey
from iggen.eval.sweep import load_statements

logger = logging.getLogger(__name__)


def intrinsic(
    dimensions: Sequence[InducedDimension],
    statements: Sequence[Statement],
    embedder: Embedder,
) -> dict:
    """
    Geometric coherence of an induced dimension set.

    intra      mean pairwise similarity within a cluster (higher = tighter)
    nearest    similarity to the nearest OTHER cluster centroid
    separation intra - nearest (higher = better separated)
    silhouette standard, computed over cluster centroids
    """
    by_id = {s.statement_id: s for s in statements}
    phrases: list[str] = []
    index: list[list[int]] = []
    for d in dimensions:
        ids = []
        for sid in d.member_statement_ids:
            s = by_id.get(sid)
            if s and s.function_phrase.strip():
                ids.append(len(phrases))
                phrases.append(s.function_phrase)
        index.append(ids)

    if not phrases:
        return {}

    vecs = embedder.encode(phrases)
    centroids = []
    intra_scores = []
    for ids in index:
        if not ids:
            centroids.append(None)
            continue
        sub = vecs[ids]
        c = sub.mean(axis=0)
        n = np.linalg.norm(c)
        centroids.append(c / n if n > 1e-9 else c)
        if len(ids) > 1:
            sim = np.clip(sub @ sub.T, -1.0, 1.0)
            iu = np.triu_indices(len(ids), k=1)
            intra_scores.append(float(sim[iu].mean()))
        else:
            intra_scores.append(1.0)          # singleton: trivially coherent

    valid = [i for i, c in enumerate(centroids) if c is not None]
    C = np.vstack([centroids[i] for i in valid])
    csim = np.clip(C @ C.T, -1.0, 1.0)
    np.fill_diagonal(csim, -1.0)
    nearest = csim.max(axis=1)

    intra = np.array([intra_scores[i] for i in valid])
    sep = intra - nearest
    sizes = np.array([len(index[i]) for i in valid], dtype=float)

    return {
        "n_dimensions": len(dimensions),
        "n_statements": len(phrases),
        "mean_intra_similarity": round(float(intra.mean()), 4),
        "mean_nearest_other": round(float(nearest.mean()), 4),
        "mean_separation": round(float(sep.mean()), 4),
        "weighted_separation": round(float((sep * sizes).sum() / sizes.sum()), 4),
        "frac_clusters_negative_separation": round(float((sep < 0).mean()), 4),
        "mean_cluster_size": round(float(sizes.mean()), 2),
    }


# ── blind adjudication sheet ─────────────────────────────────────────────────

def write_sheet(
    dimensions: Sequence[InducedDimension],
    statements: Sequence[Statement],
    out: Path,
    n: int = 30,
    max_members: int = 8,
    seed: int = 23,
) -> Path:
    """
    Blind cluster-coherence sheet: member statements only, no cluster label,
    no document names, no key.

    Sampling is stratified by cluster size so the sheet is not dominated by
    the many small clusters, and cannot be accused of showing only the tight
    ones.
    """
    by_id = {s.statement_id: s for s in statements}
    rng = random.Random(seed)

    def bucket(d: InducedDimension) -> str:
        k = len(d.member_statement_ids)
        return "small" if k <= 3 else "medium" if k <= 10 else "large"

    buckets: dict[str, list[InducedDimension]] = {}
    for d in dimensions:
        buckets.setdefault(bucket(d), []).append(d)

    chosen: list[InducedDimension] = []
    for _key, members in buckets.items():
        rng.shuffle(members)
        chosen.extend(members[: max(1, round(n * len(members) / len(dimensions)))])
    rng.shuffle(chosen)
    chosen = chosen[:n]

    lines = [
        "# Induced dimension coherence — BLIND adjudication sheet",
        "",
        f"{len(chosen)} induced dimensions, stratified by cluster size.",
        "",
        "Each block lists statements that the pipeline placed in **one** "
        "induced dimension. Cluster labels, document names and the clustering "
        "key are withheld.",
        "",
        "For each block, judge whether the statements perform the **same "
        "institutional function**:",
        "",
        "- `same` — one institutional function, however differently worded",
        "- `partial` — a coherent core with one or more members that do not belong",
        "- `different` — no single function; the merge is spurious",
        "",
        "Also note `n_wrong`: how many listed members do not belong.",
        "",
        "---",
        "",
    ]
    for i, d in enumerate(chosen, start=1):
        members = [by_id.get(sid) for sid in d.member_statement_ids]
        members = [m for m in members if m and m.function_phrase.strip()]
        rng.shuffle(members)
        lines += [f"## {i}. `{d.dimension_id}` ({len(d.member_statement_ids)} members)", ""]
        for m in members[:max_members]:
            lines.append(f"- {' '.join(m.function_phrase.split())[:160]}")
        if len(members) > max_members:
            lines.append(f"- _… {len(members) - max_members} more_")
        lines += ["", "```yaml",
                  f"dimension_id: {d.dimension_id}",
                  "verdict:      # same | partial | different",
                  "n_wrong:      ",
                  "```", "", "---", ""]

    out.write_text("\n".join(lines))
    jsonl = out.with_suffix(".jsonl")
    with jsonl.open("w") as fh:
        for d in chosen:
            fh.write(json.dumps({
                "dimension_id": d.dimension_id,
                "n_members": len(d.member_statement_ids),
                "members": [
                    by_id[sid].function_phrase for sid in d.member_statement_ids
                    if sid in by_id
                ][:max_members],
            }) + "\n")
    logger.info("Wrote %s and %s", out, jsonl)
    return out


def score_verdicts(verdicts: Sequence[dict]) -> dict:
    """Score a completed adjudication sheet."""
    counts = Counter((v.get("verdict") or "").strip().lower() for v in verdicts)
    total = sum(counts[k] for k in ("same", "partial", "different"))
    if not total:
        return {"n": 0}
    wrong = sum(int(v.get("n_wrong") or 0) for v in verdicts)
    members = sum(int(v.get("n_members") or 0) for v in verdicts)
    return {
        "n": total,
        "same": counts["same"],
        "partial": counts["partial"],
        "different": counts["different"],
        "frac_same": round(counts["same"] / total, 4),
        "frac_same_or_partial": round((counts["same"] + counts["partial"]) / total, 4),
        "member_precision": round(1 - wrong / members, 4) if members else None,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Induced-dimension coherence.")
    p.add_argument("--statements", type=Path, required=True)
    p.add_argument("--keys", nargs="+", default=["I+Bdir", "A+D+Cac+I", "D+I+Bdir"])
    p.add_argument("--distance", type=float, nargs="+", default=[0.45, 0.65, 0.65],
                   help="one distance per key (its own best operating point)")
    p.add_argument("--sheet-key", default="A+D+Cac+I",
                   help="which key to emit a blind adjudication sheet for")
    p.add_argument("--sheet-n", type=int, default=30)
    p.add_argument("--sheet-out", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)-7s %(message)s")

    statements = load_statements(args.statements)
    doc_ids = sorted({s.doc_id for s in statements})
    embedder = Embedder(cache=Cache(CACHE_PATH))

    rows = []
    for key, dist in zip(args.keys, args.distance):
        keyed = [s for s in rekey(statements, KEYS[key]) if s.function_phrase.strip()]
        dims = DimensionInducer(
            embedder=embedder, distance_threshold=dist
        ).induce(keyed, n_docs=len(doc_ids))
        stats = intrinsic(dims, keyed, embedder)
        stats.update({"key": key, "distance": dist})
        rows.append(stats)
        print(f"{key:<12} d={dist:.2f}  dims={stats['n_dimensions']:>4}  "
              f"intra={stats['mean_intra_similarity']:.3f}  "
              f"nearest={stats['mean_nearest_other']:.3f}  "
              f"sep={stats['mean_separation']:+.3f}  "
              f"wsep={stats['weighted_separation']:+.3f}  "
              f"neg={stats['frac_clusters_negative_separation']:.2f}")

        if key == args.sheet_key and args.sheet_out:
            write_sheet(dims, keyed, args.sheet_out, n=args.sheet_n)

    lines = [
        "# Induced-dimension coherence (intrinsic)",
        "",
        "Geometric coherence only. This is **circular in the same way the "
        "recovery experiment was** — it scores an embedding-derived clustering "
        "using the embedding that produced it — so it can detect an incoherent "
        "clustering but cannot certify a coherent one as legally meaningful. "
        "The blind adjudication sheet is the evidence that does that.",
        "",
        "| Key | d | dims | mean size | intra-sim | nearest other | separation | weighted sep | % clusters sep<0 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['key']}` | {r['distance']:.2f} | {r['n_dimensions']} | "
            f"{r['mean_cluster_size']} | {r['mean_intra_similarity']:.3f} | "
            f"{r['mean_nearest_other']:.3f} | **{r['mean_separation']:+.3f}** | "
            f"{r['weighted_separation']:+.3f} | "
            f"{r['frac_clusters_negative_separation']:.0%} |"
        )
    text = "\n".join(lines) + "\n"
    print("\n" + text)

    if args.out:
        Path(args.out).write_text(text)
        Path(args.out).with_suffix(".json").write_text(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

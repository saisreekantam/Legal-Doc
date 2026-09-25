# iggen/eval/sweep.py — clustering-threshold sensitivity.
#
# The cluster distance threshold decides when two statements from different
# documents count as performing the SAME institutional function. It is the one
# free parameter with real leverage over every downstream number, so a result
# that holds only at one setting is not a result.
#
# Because IG coding is cached, the whole downstream chain -- induce, profile,
# compare -- re-runs in seconds. This sweeps the threshold over a cached
# statements file and reports how the induced dimension count, the mechanism
# AUC, and the absolute convergence levels move together.
#
# What to look for:
#   too tight  -> statements from different documents never merge; almost every
#                 cluster is single-document and gets filtered as
#                 non-discriminative; convergence collapses toward 0 for every
#                 pair even though the RANKING may survive
#   too loose  -> unrelated functions merge; dimensions lose meaning; AUC falls
#                 because genuinely different institutions look alike

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from iggen.agents.compare import Comparator
from iggen.agents.induce import DimensionInducer
from iggen.agents.profile import Profiler
from iggen.config import CACHE_PATH
from iggen.core.cache import Cache
from iggen.core.embed import Embedder
from iggen.core.schema import Statement
from iggen.eval.mechanism import evaluate

logger = logging.getLogger(__name__)

DEFAULT_GRID = [0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85]


def load_statements(path: Path) -> list[Statement]:
    return [Statement.from_dict(d) for d in json.loads(Path(path).read_text())]


# Clustering-key variants.
#
# "actor_aim" is the original: A + I + Bdir. The concern it tests against is
# that the actor appears in BOTH the clustering key and the comparison stage,
# which double-counts it -- and worse, fragments clusters, because actor
# wording is the most document-specific part of a statement (the UDRP binds
# "you" and "we"; other policies bind "the Respondent" and "the Registrar").
# Two documents performing the same function under differently-named actors
# would then never merge, and the shared function would be invisible.
#
# "aim" drops the actor from the key, leaving it to the comparison stage where
# it belongs. "aim_short" additionally truncates the object span, since long
# verbatim Bdir text is document-specific and dominates the embedding.
KEY_VARIANTS = ("actor_aim", "aim", "aim_short")


def rekey(statements: Sequence[Statement], variant: str, obj_chars: int = 60) -> list[Statement]:
    """Recompute every statement's clustering key under the given variant."""
    if variant not in KEY_VARIANTS:
        raise ValueError(f"unknown key variant {variant!r}; expected {KEY_VARIANTS}")

    out = []
    for s in statements:
        c = s.components or {}
        constitutive = s.statement_type == "constitutive"
        aim = (c.get("F") if constitutive else c.get("I")) or ""
        obj = (c.get("P") if constitutive else c.get("Bdir")) or ""
        actor = (c.get("E") if constitutive else c.get("A")) or ""

        if variant == "actor_aim":
            parts = [actor, aim, obj]
        elif variant == "aim":
            parts = [aim, obj]
        else:
            parts = [aim, str(obj)[:obj_chars]]

        phrase = " ".join(str(p).strip() for p in parts if p and str(p).strip())
        out.append(Statement(**{**s.to_dict(), "function_phrase": phrase}))
    return out


def run_one(
    statements: Sequence[Statement],
    doc_ids: Sequence[str],
    threshold: float,
    embedder: Embedder,
    reference_id: Optional[str] = None,
    linkage: str = "average",
) -> dict:
    inducer = DimensionInducer(
        embedder=embedder, distance_threshold=threshold, linkage=linkage
    )
    dimensions = inducer.induce(statements, n_docs=len(doc_ids))
    profiles = Profiler().build(doc_ids, statements, dimensions)
    comparator = Comparator(dimensions, embedder=embedder)

    result = {
        "doc_ids": list(doc_ids),
        "reference_id": reference_id,
        "pairs": [p.to_dict() for p in comparator.score_all_pairs(profiles)],
        "conformity": (
            [c.to_dict() for c in comparator.score_all_conformity(profiles, reference_id)]
            if reference_id and reference_id in profiles else []
        ),
    }
    ev = evaluate(result)

    present = [len(p.present_dimensions()) for p in profiles.values()]
    return {
        "threshold": threshold,
        "n_raw_clusters": len(inducer.all_dimensions),
        "n_dimensions": len(dimensions),
        "mean_dims_present": round(sum(present) / max(len(present), 1), 1),
        "docs_with_zero_dims": sum(1 for n in present if n == 0),
        "auc": ev["auc_same_mechanism"],
        "mean_same": ev["mean_same_mechanism"],
        "mean_cross": ev["mean_cross_mechanism"],
        "delta_sep": ev["delta_sep"],
        "conformity_by_mechanism": ev.get("conformity_by_mechanism", {}),
        "auc_conformity": ev.get("auc_conformity_admin"),
    }


def render(rows: list[dict]) -> str:
    lines = [
        "# Clustering-threshold sweep",
        "",
        "`threshold` is cosine DISTANCE: a lower value demands more similarity "
        "before two statements are treated as the same institutional function.",
        "",
        "| Key | Dist | Raw clusters | Kept dims | Mean dims/doc | Docs w/ 0 | AUC | mean same | mean cross | Δsep |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        auc = f"{r['auc']:.3f}" if r["auc"] is not None else "—"
        lines.append(
            f"| {r.get('key', 'actor_aim')} | {r['threshold']:.2f} | {r['n_raw_clusters']} | "
            f"{r['n_dimensions']} | "
            f"{r['mean_dims_present']} | {r['docs_with_zero_dims']} | **{auc}** | "
            f"{r['mean_same']:.3f} | {r['mean_cross']:.3f} | {r['delta_sep']:+.3f} |"
        )
    lines.append("")

    if any(r.get("conformity_by_mechanism") for r in rows):
        lines += [
            "## Conformity to the reference, by mechanism",
            "",
            "| Dist | admin | arbitration | judicial | AUC (admin vs rest) |",
            "|---|---|---|---|---|",
        ]
        for r in rows:
            c = r.get("conformity_by_mechanism") or {}
            ca = f"{r['auc_conformity']:.3f}" if r.get("auc_conformity") is not None else "—"
            lines.append(
                f"| {r['threshold']:.2f} | {c.get('admin', 0):.3f} | "
                f"{c.get('arbitration', 0):.3f} | {c.get('judicial', 0):.3f} | {ca} |"
            )
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Sweep the clustering distance threshold.")
    p.add_argument("--statements", type=Path, required=True)
    p.add_argument("--reference", default=None)
    p.add_argument("--grid", type=float, nargs="+", default=DEFAULT_GRID)
    p.add_argument("--keys", nargs="+", default=["actor_aim"], choices=KEY_VARIANTS,
                   help="clustering-key variants to compare")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)-7s %(message)s")

    statements = load_statements(args.statements)
    doc_ids = sorted({s.doc_id for s in statements})
    print(f"{len(statements)} statements, {len(doc_ids)} documents\n")

    embedder = Embedder(cache=Cache(CACHE_PATH))
    rows = []
    for variant in args.keys:
        keyed = rekey(statements, variant)
        print(f"── key = {variant}")
        for t in args.grid:
            row = run_one(keyed, doc_ids, t, embedder, args.reference)
            row["key"] = variant
            rows.append(row)
            auc = f"{row['auc']:.3f}" if row["auc"] is not None else "—"
            print(
                f"  dist={t:.2f}  dims={row['n_dimensions']:>4}  "
                f"mean/doc={row['mean_dims_present']:>5}  zero={row['docs_with_zero_dims']:>2}  "
                f"AUC={auc}  same={row['mean_same']:.3f}  cross={row['mean_cross']:.3f}"
            )
        print()

    text = render(rows)
    print("\n" + text)
    if args.out:
        args.out.write_text(text)
        args.out.with_suffix(".json").write_text(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

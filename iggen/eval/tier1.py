# iggen/eval/tier1.py — Tier 1 interventions, factorially.
#
#   1. actor normalization  surface actor -> induced canonical role
#   2. Cac in comparison    activation-condition agreement in the score
#
# Both are run as a 2x2 (plus normalizer modes) against the same fixed
# protocol as Experiment 1: same cached codings, same embedding model, same
# clustering procedure, same threshold grid, same evaluation pairs. No new
# inference.
#
# The prediction under test comes from Experiment 1's dissociation: every
# clustering key containing `A` gained sharply in reference-anchored
# conformity (up to 1.000) while losing on symmetric convergence -- the
# signature of a component that is informative but surface-variable across
# documents. If normalizing actors to induced roles converts that conformity
# gain into a convergence gain, the diagnosis was right.

from __future__ import annotations

import argparse
import json
import logging
import sys
from itertools import combinations
from pathlib import Path
from typing import Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from iggen.agents.actor_norm import ActorNormalizer
from iggen.agents.compare import Comparator
from iggen.agents.induce import DimensionInducer
from iggen.agents.profile import Profiler
from iggen.config import CACHE_PATH
from iggen.core.cache import Cache
from iggen.core.embed import Embedder
from iggen.core.schema import Statement
from iggen.eval.keymatrix import KEYS, rekey
from iggen.eval.mechanism import auc, mechanism_of
from iggen.eval.sweep import load_statements

logger = logging.getLogger(__name__)

DEFAULT_GRID = [0.45, 0.55, 0.65]


def evaluate(
    statements: Sequence[Statement],
    doc_ids: Sequence[str],
    mech: dict[str, Optional[str]],
    threshold: float,
    embedder: Embedder,
    reference_id: Optional[str],
    use_condition: bool,
) -> dict:
    inducer = DimensionInducer(embedder=embedder, distance_threshold=threshold)
    dims = inducer.induce(statements, n_docs=len(doc_ids))
    profiles = Profiler().build(doc_ids, statements, dims)
    comparator = Comparator(
        dims, embedder=embedder, use_condition_agreement=use_condition
    )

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

    return {
        "threshold": threshold,
        "n_dimensions": len(dims),
        "mean_dims_per_doc": round(mean(present), 2),
        "mean_doc_freq": round(mean([d.doc_freq for d in dims]), 2),
        "auc_union": auc(scores, labels),
        "same_union": round(mean(same), 4),
        "cross_union": round(mean(cross), 4),
        "delta_union": round(mean(same) - mean(cross), 4),
        "auc_conformity": conf_auc,
    }


def run(
    statements: Sequence[Statement],
    keys: Sequence[str],
    grid: Sequence[float],
    embedder: Embedder,
    reference_id: Optional[str],
    modes: Sequence[str],
    actor_dist: float,
) -> list[dict]:
    doc_ids = sorted({s.doc_id for s in statements})
    mech = {d: mechanism_of(d) for d in doc_ids}
    rows: list[dict] = []

    # Fit each normalizer once on the raw statements; reuse across keys.
    variants: dict[str, Sequence[Statement]] = {"none": statements}
    role_summaries: dict[str, str] = {}
    for mode in modes:
        norm = ActorNormalizer(
            embedder=embedder, mode=mode, distance_threshold=actor_dist
        ).fit(statements)
        variants[mode] = norm.apply(statements)
        role_summaries[mode] = norm.summary()
        print(f"── actor normalization [{mode}]: {len(norm.roles)} roles from "
              f"{len(norm.mapping)} (doc, actor) units")

    for key in keys:
        spec = KEYS[key]
        for variant, stmts in variants.items():
            keyed = [s for s in rekey(stmts, spec) if s.function_phrase.strip()]
            for use_cond in (False, True):
                for t in grid:
                    cell = evaluate(
                        keyed, doc_ids, mech, t, embedder, reference_id, use_cond
                    )
                    cell.update({"key": key, "actor_norm": variant, "cac": use_cond})
                    rows.append(cell)
                    ca = cell["auc_conformity"]
                    print(f"   {key:<11} actor={variant:<11} cac={str(use_cond):<5} "
                          f"d={t:.2f} dims={cell['n_dimensions']:>4} "
                          f"AUC={cell['auc_union']:.3f} "
                          f"same={cell['same_union']:.3f} "
                          f"conf={'  -  ' if ca is None else format(ca, '.3f')}")
        print()
    return rows, role_summaries


def render(rows: list[dict], role_summaries: dict[str, str]) -> str:
    def best(pred) -> Optional[dict]:
        cells = [r for r in rows if pred(r) and r["auc_union"] is not None]
        return max(cells, key=lambda r: r["auc_union"]) if cells else None

    keys = []
    for r in rows:
        if r["key"] not in keys:
            keys.append(r["key"])
    variants = []
    for r in rows:
        if r["actor_norm"] not in variants:
            variants.append(r["actor_norm"])

    lines = [
        "# Tier 1 — actor normalization and Cac in comparison",
        "",
        "Same fixed protocol as Experiment 1: same cached codings, same "
        "embedding model, same clustering procedure, same evaluation pairs. "
        "No new inference.",
        "",
        "## Best union AUC by (key × actor normalization), Cac off",
        "",
        "| Key | " + " | ".join(f"actor={v}" for v in variants) + " |",
        "|---" * (len(variants) + 1) + "|",
    ]
    for k in keys:
        cells = [best(lambda r, k=k, v=v: r["key"] == k and r["actor_norm"] == v
                      and not r["cac"]) for v in variants]
        row = " | ".join(f"{c['auc_union']:.3f}" if c else "—" for c in cells)
        lines.append(f"| `{k}` | {row} |")
    lines.append("")

    lines += [
        "## Best conformity AUC by (key × actor normalization), Cac off",
        "",
        "| Key | " + " | ".join(f"actor={v}" for v in variants) + " |",
        "|---" * (len(variants) + 1) + "|",
    ]
    for k in keys:
        vals = []
        for v in variants:
            cells = [r for r in rows if r["key"] == k and r["actor_norm"] == v
                     and not r["cac"] and r["auc_conformity"] is not None]
            vals.append(max((c["auc_conformity"] for c in cells), default=None))
        row = " | ".join(f"{v:.3f}" if v is not None else "—" for v in vals)
        lines.append(f"| `{k}` | {row} |")
    lines.append("")

    lines += [
        "## Effect of Cac in comparison (best cell per key × actor variant)",
        "",
        "| Key | actor norm | AUC (Cac off) | AUC (Cac on) | Δ | conf (off) | conf (on) |",
        "|---|---|---|---|---|---|---|",
    ]
    for k in keys:
        for v in variants:
            off = best(lambda r, k=k, v=v: r["key"] == k and r["actor_norm"] == v and not r["cac"])
            on = best(lambda r, k=k, v=v: r["key"] == k and r["actor_norm"] == v and r["cac"])
            if not off or not on:
                continue
            co = off["auc_conformity"]
            cn = on["auc_conformity"]
            lines.append(
                f"| `{k}` | {v} | {off['auc_union']:.3f} | {on['auc_union']:.3f} | "
                f"{on['auc_union'] - off['auc_union']:+.3f} | "
                f"{'—' if co is None else format(co, '.3f')} | "
                f"{'—' if cn is None else format(cn, '.3f')} |"
            )
    lines.append("")

    overall = best(lambda r: True)
    if overall:
        lines += [
            "## Best overall cell",
            "",
            f"`{overall['key']}` · actor={overall['actor_norm']} · "
            f"Cac={overall['cac']} · d={overall['threshold']:.2f} → "
            f"**AUC {overall['auc_union']:.3f}**, "
            f"conformity {'—' if overall['auc_conformity'] is None else format(overall['auc_conformity'], '.3f')}, "
            f"{overall['n_dimensions']} dimensions, "
            f"mean doc freq {overall['mean_doc_freq']}.",
            "",
        ]

    for mode, summary in role_summaries.items():
        lines += [f"## Induced roles — {mode}", "", summary, ""]

    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Tier 1: actor normalization + Cac.")
    p.add_argument("--statements", type=Path, required=True)
    p.add_argument("--reference", default="UDRP_Policy_ICANN_2024")
    p.add_argument("--keys", nargs="+", default=["I+Bdir", "A+I+Bdir", "A+D+Cac+I"])
    p.add_argument("--grid", type=float, nargs="+", default=DEFAULT_GRID)
    p.add_argument("--modes", nargs="+", default=["lexical", "functional", "hybrid"])
    p.add_argument("--actor-distance", type=float, default=0.45)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)-7s %(message)s")

    statements = load_statements(args.statements)
    embedder = Embedder(cache=Cache(CACHE_PATH))
    print(f"{len(statements)} statements · "
          f"{len({s.doc_id for s in statements})} documents\n")

    rows, roles = run(
        statements, args.keys, args.grid, embedder, args.reference,
        args.modes, args.actor_distance,
    )
    text = render(rows, roles)
    print("\n" + text)

    if args.out:
        Path(args.out).write_text(text)
        Path(args.out).with_suffix(".json").write_text(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

# iggen/eval/keymatrix.py — EXPERIMENT 1: which components should the
# clustering key be built from?
#
# The annotation pilot (results/ANNOTATION_QUALITY.md) measured per-component
# extraction reliability:
#
#     D 0.92 · Cac 0.88 · A 0.82   >>   Bdir 0.42 · I 0.32
#
# and the current key is `I + Bdir` -- the two least reliable components. The
# three most reliable are used only downstream (D, A) or not at all (Cac). So
# induction may be deciding which statements perform the same institutional
# function from the coder's worst evidence.
#
# This runs the full controlled matrix. Protocol is fixed across every cell:
# same corpus, same cached codings, same embedding model, same clustering
# procedure, same threshold grid, same evaluation pairs, same scoring
# function. ONLY the clustering key changes.
#
# Best-AUC-per-key is deliberately NOT the headline: tuning a threshold per
# key and then comparing winners would smuggle in exactly the hidden
# optimisation this design is meant to exclude. AUC is reported against the
# whole threshold grid for every key.
#
# Beyond final AUC, each cell records induced-structure quality -- raw
# clusters, kept dimensions, dimensions per document, singleton and
# cross-document fractions. A key that reaches the same AUC with FEWER,
# more-shared dimensions is discovering reusable institutional functions
# rather than just producing a better pairwise number.
#
# Each cell is also scored under both denominators (union / absence-aware vs
# fixed-slot / shared-absence), because the claim under test is that
# representation construction and absence-aware comparison are complementary
# requirements, not substitutes.

from __future__ import annotations

import argparse
import json
import logging
import sys
from itertools import combinations
from pathlib import Path
from typing import Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from iggen.agents.compare import Comparator
from iggen.agents.induce import DimensionInducer
from iggen.agents.profile import Profiler
from iggen.config import CACHE_PATH
from iggen.core.cache import Cache
from iggen.core.embed import Embedder
from iggen.core.schema import FUNCTION_OBJECT_CHARS, Statement
from iggen.eval.mechanism import auc, mechanism_of
from iggen.eval.sweep import load_statements

logger = logging.getLogger(__name__)

# Regulative component -> constitutive counterpart. A key is written in
# regulative symbols and translated per statement, so one spec covers both
# statement types.
CONSTITUTIVE_EQUIVALENT = {"A": "E", "I": "F", "Bdir": "P", "D": "M",
                           "Cac": "Cac", "Cex": "Cex", "O": "O"}

# Components whose spans are long and document-specific enough to swamp a
# short-phrase embedding, so they are truncated in the key.
TRUNCATED = {"Bdir", "P", "Cac", "Cex"}

KEYS: dict[str, list[str]] = {
    "I+Bdir":      ["I", "Bdir"],           # current baseline
    "A+I+Bdir":    ["A", "I", "Bdir"],      # does actor information help?
    "I+Bdir+Cac":  ["I", "Bdir", "Cac"],    # add the reliable condition
    "A+I+Cac":     ["A", "I", "Cac"],       # swap unreliable Bdir for A+Cac
    "Cac":         ["Cac"],                 # condition-only stress test
    "D+I+Bdir":    ["D", "I", "Bdir"],      # control: does deontic in the key help?
    "A+D+Cac":     ["A", "D", "Cac"],       # the three most reliable components
    "A+D+Cac+I":   ["A", "D", "Cac", "I"],  # most reliable + action
}

DEFAULT_GRID = [0.25, 0.35, 0.45, 0.55, 0.65]


def build_key(s: Statement, spec: Sequence[str], obj_chars: int = FUNCTION_OBJECT_CHARS) -> str:
    """Render one statement's clustering key under a component spec."""
    comps = s.components or {}
    constitutive = s.statement_type == "constitutive"
    parts: list[str] = []
    for sym in spec:
        actual = CONSTITUTIVE_EQUIVALENT.get(sym, sym) if constitutive else sym
        val = comps.get(actual)
        if not val or not str(val).strip():
            continue
        text = str(val).strip()
        if actual in TRUNCATED:
            text = text[:obj_chars]
        parts.append(text)
    return " ".join(parts)


def rekey(statements: Sequence[Statement], spec: Sequence[str]) -> list[Statement]:
    out = []
    for s in statements:
        out.append(Statement(**{**s.to_dict(), "function_phrase": build_key(s, spec)}))
    return out


def evaluate_cell(
    statements: Sequence[Statement],
    doc_ids: Sequence[str],
    threshold: float,
    embedder: Embedder,
    reference_id: Optional[str],
    mech: dict[str, Optional[str]],
    linkage: str = "average",
) -> dict:
    """One (key, threshold) cell: induce, profile, score both denominators."""
    inducer = DimensionInducer(
        embedder=embedder, distance_threshold=threshold, linkage=linkage
    )
    dims = inducer.induce(statements, n_docs=len(doc_ids))
    raw = inducer.all_dimensions

    profiles = Profiler().build(doc_ids, statements, dims)
    comparator = Comparator(dims, embedder=embedder)

    union_scores: list[float] = []
    fixed_scores: list[float] = []
    labels: list[int] = []
    for a, b in combinations(doc_ids, 2):
        if not (mech.get(a) and mech.get(b)):
            continue
        labels.append(int(mech[a] == mech[b]))
        union_scores.append(comparator.score_pair(profiles[a], profiles[b]).convergence)
        fixed_scores.append(comparator.score_pair_fixed_slot(profiles[a], profiles[b]))

    conf_auc = None
    if reference_id and reference_id in profiles:
        conf = comparator.score_all_conformity(profiles, reference_id)
        cs = [c.conformity for c in conf if mech.get(c.doc)]
        cl = [int(mech[c.doc] == "admin") for c in conf if mech.get(c.doc)]
        conf_auc = auc(cs, cl)

    present = [len(p.present_dimensions()) for p in profiles.values()]
    mean = lambda xs: (sum(xs) / len(xs)) if xs else 0.0  # noqa: E731
    same_u = [s for s, l in zip(union_scores, labels) if l == 1]
    cross_u = [s for s, l in zip(union_scores, labels) if l == 0]
    same_f = [s for s, l in zip(fixed_scores, labels) if l == 1]
    cross_f = [s for s, l in zip(fixed_scores, labels) if l == 0]

    # Induced-structure quality.
    singleton_raw = sum(1 for d in raw if d.doc_freq == 1)
    cross_doc = sum(1 for d in dims if d.doc_freq >= 2)

    return {
        "threshold": threshold,
        "n_statements_keyed": len(statements),
        "n_raw_clusters": len(raw),
        "n_dimensions": len(dims),
        "mean_dims_per_doc": round(mean(present), 2),
        "docs_with_zero_dims": sum(1 for n in present if n == 0),
        "frac_singleton_raw": round(singleton_raw / len(raw), 4) if raw else 0.0,
        "frac_cross_doc_dims": round(cross_doc / len(dims), 4) if dims else 0.0,
        "mean_doc_freq": round(mean([d.doc_freq for d in dims]), 2),
        "auc_union": auc(union_scores, labels),
        "same_union": round(mean(same_u), 4),
        "cross_union": round(mean(cross_u), 4),
        "delta_union": round(mean(same_u) - mean(cross_u), 4),
        "auc_fixed_slot": auc(fixed_scores, labels),
        "same_fixed": round(mean(same_f), 4),
        "cross_fixed": round(mean(cross_f), 4),
        "delta_fixed": round(mean(same_f) - mean(cross_f), 4),
        "auc_conformity": conf_auc,
    }


def run(
    statements: Sequence[Statement],
    keys: dict[str, list[str]],
    grid: Sequence[float],
    embedder: Embedder,
    reference_id: Optional[str],
    linkage: str = "average",
) -> list[dict]:
    doc_ids = sorted({s.doc_id for s in statements})
    mech = {d: mechanism_of(d) for d in doc_ids}
    rows: list[dict] = []

    for name, spec in keys.items():
        keyed_all = rekey(statements, spec)
        keyed = [s for s in keyed_all if s.function_phrase.strip()]
        dropped = len(keyed_all) - len(keyed)
        print(f"── key {name:<12} spec={'+'.join(spec):<16} "
              f"usable {len(keyed)}/{len(keyed_all)} (dropped {dropped} with empty key)")
        for t in grid:
            cell = evaluate_cell(keyed, doc_ids, t, embedder, reference_id, mech, linkage)
            cell["key"] = name
            cell["spec"] = "+".join(spec)
            cell["n_dropped_empty_key"] = dropped
            rows.append(cell)
            au = cell["auc_union"]
            ca = cell["auc_conformity"]
            print(f"   d={t:.2f} dims={cell['n_dimensions']:>4} /doc={cell['mean_dims_per_doc']:>5} "
                  f"xdoc={cell['frac_cross_doc_dims']:.2f} "
                  f"AUC={au:.3f} same={cell['same_union']:.3f} "
                  f"cross={cell['cross_union']:.3f} "
                  f"confAUC={'  -  ' if ca is None else format(ca, '.3f')} "
                  f"| fixed-slot AUC={cell['auc_fixed_slot']:.3f}")
        print()
    return rows


def render(rows: list[dict], grid: Sequence[float]) -> str:
    by_key: dict[str, list[dict]] = {}
    for r in rows:
        by_key.setdefault(r["key"], []).append(r)

    lines = [
        "# Experiment 1 — clustering-key composition",
        "",
        "Fixed protocol across every cell: same corpus, same cached IG codings, "
        "same embedding model, same clustering procedure, same threshold grid, "
        "same evaluation pairs, same scoring function. **Only the clustering "
        "key changes.**",
        "",
        "Component reliability from the annotation pilot: "
        "**D 0.92 · Cac 0.88 · A 0.82 ≫ Bdir 0.42 · I 0.32**.",
        "",
        "## AUC across the full threshold grid (union / absence-aware scoring)",
        "",
        "Reported against every threshold, not best-of, so no per-key tuning "
        "can leak in.",
        "",
        "| Key | " + " | ".join(f"d={t:.2f}" for t in grid) + " | best |",
        "|---" * (len(grid) + 2) + "|",
    ]
    for key, cells in by_key.items():
        cells = sorted(cells, key=lambda c: c["threshold"])
        vals = {c["threshold"]: c["auc_union"] for c in cells}
        best = max((v for v in vals.values() if v is not None), default=None)
        row = " | ".join(
            f"{vals[t]:.3f}" if vals.get(t) is not None else "—" for t in grid
        )
        lines.append(f"| `{key}` | {row} | **{best:.3f}** |")
    lines.append("")

    lines += [
        "## Induced-structure quality at the common threshold (d = 0.45)",
        "",
        "A key reaching comparable AUC with FEWER, more-shared dimensions is "
        "discovering reusable institutional functions rather than merely "
        "producing a better pairwise score.",
        "",
        "| Key | usable stmts | raw clusters | dims | dims/doc | cross-doc frac | mean doc freq | docs w/ 0 | AUC | conf AUC |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, cells in by_key.items():
        c = min(cells, key=lambda x: abs(x["threshold"] - 0.45))
        ca = c["auc_conformity"]
        lines.append(
            f"| `{key}` | {c['n_statements_keyed']} | {c['n_raw_clusters']} | "
            f"{c['n_dimensions']} | {c['mean_dims_per_doc']} | "
            f"{c['frac_cross_doc_dims']:.2f} | {c['mean_doc_freq']} | "
            f"{c['docs_with_zero_dims']} | **{c['auc_union']:.3f}** | "
            f"{'—' if ca is None else format(ca, '.3f')} |"
        )
    lines.append("")

    lines += [
        "## Shared-absence ablation, per key (d = 0.45)",
        "",
        "`union` excludes shared absence; `fixed-slot` credits it, which is "
        "structurally what MDCS does. If better representations keep positive "
        "separation under union but collapse under fixed-slot, then "
        "representation construction and absence-aware comparison are "
        "complementary requirements rather than substitutes.",
        "",
        "| Key | AUC union | Δsep union | AUC fixed-slot | Δsep fixed-slot |",
        "|---|---|---|---|---|",
    ]
    for key, cells in by_key.items():
        c = min(cells, key=lambda x: abs(x["threshold"] - 0.45))
        lines.append(
            f"| `{key}` | **{c['auc_union']:.3f}** | {c['delta_union']:+.3f} | "
            f"{c['auc_fixed_slot']:.3f} | {c['delta_fixed']:+.3f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Experiment 1: clustering-key composition.")
    p.add_argument("--statements", type=Path, required=True)
    p.add_argument("--reference", default="UDRP_Policy_ICANN_2024")
    p.add_argument("--grid", type=float, nargs="+", default=DEFAULT_GRID)
    p.add_argument("--keys", nargs="+", default=None,
                   help=f"subset of {list(KEYS)}")
    p.add_argument("--linkage", default="average")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)-7s %(message)s")

    statements = load_statements(args.statements)
    keys = {k: KEYS[k] for k in (args.keys or KEYS)}
    embedder = Embedder(cache=Cache(CACHE_PATH))

    print(f"{len(statements)} statements · "
          f"{len({s.doc_id for s in statements})} documents · "
          f"{len(keys)} keys × {len(args.grid)} thresholds\n")

    rows = run(statements, keys, args.grid, embedder, args.reference, args.linkage)
    text = render(rows, args.grid)
    print("\n" + text)

    if args.out:
        Path(args.out).write_text(text)
        Path(args.out).with_suffix(".json").write_text(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

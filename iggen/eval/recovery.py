# iggen/eval/recovery.py — THE validation experiment.
#
#   Do the dimensions induced from the corpus recover the 44 attributes a
#   human wrote by hand?
#
# This is the falsifiable test of the generalization claim. Every outcome is a
# result:
#
#   high recovery  -> the codebook was inducible; the weeks of authoring were
#                     avoidable, and the procedure transfers to any corpus
#   partial        -> the boundary of what can be automated is now measured,
#                     and the residue names exactly what still needs an expert
#   novel found    -> induction surfaced dimensions the hand-built codebook
#                     MISSED, which is the stronger result: the corpus, not
#                     the author's UDRP priors, chose the comparison space
#
# Matching is by embedding similarity between each hand-written attribute's
# description and each induced dimension's label plus member phrases. That is
# a semantic-equivalence judgment over short spans -- the one comparison
# sentence encoders are actually good at.

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from iggen.core.embed import Embedder
from iggen.core.schema import InducedDimension, Statement

logger = logging.getLogger(__name__)

DEFAULT_MATCH_THRESHOLD = 0.55


def load_maldca_attributes() -> dict[str, dict]:
    """Load the 44 hand-authored attributes from the MALDCA extractor."""
    maldca = Path(__file__).resolve().parents[2] / "maldca"
    if str(maldca) not in sys.path:
        sys.path.append(str(maldca))
    from agents.attribute_extractor import ATTRIBUTES  # noqa: E402
    return dict(ATTRIBUTES)


def attribute_text(name: str, meta: dict) -> str:
    """
    Render one hand-written attribute as the phrase to match against.

    The attribute NAME is included alongside its description because the
    names are themselves informative ("binding_on_registrar"), and snake_case
    is split so the encoder sees words rather than one unknown token.
    """
    readable = name.replace("_", " ")
    desc = str(meta.get("desc", "")).strip()
    return f"{readable}. {desc}" if desc else readable


def dimension_text(
    dim: InducedDimension,
    statements_by_id: Optional[dict[str, Statement]] = None,
    max_members: int = 5,
) -> str:
    """
    Render one induced dimension as the phrase to match against: its medoid
    label, plus a few member function phrases for context.
    """
    parts = [dim.llm_name or "", dim.label or ""]
    if statements_by_id:
        seen: set[str] = set()
        for sid in dim.member_statement_ids:
            s = statements_by_id.get(sid)
            if s and s.function_phrase and s.function_phrase not in seen:
                seen.add(s.function_phrase)
                parts.append(s.function_phrase)
            if len(seen) >= max_members:
                break
    return ". ".join(p.strip() for p in parts if p and p.strip())


def recover(
    dimensions: Sequence[InducedDimension],
    statements_by_id: Optional[dict[str, Statement]] = None,
    attributes: Optional[dict[str, dict]] = None,
    embedder: Optional[Embedder] = None,
    threshold: float = DEFAULT_MATCH_THRESHOLD,
) -> dict:
    """
    Match hand-written attributes against induced dimensions.

    Returns a report with per-attribute best matches, the recovery rate, and
    the induced dimensions that matched no attribute (candidate novel
    dimensions).
    """
    attributes = attributes if attributes is not None else load_maldca_attributes()
    embedder = embedder or Embedder()

    if not dimensions:
        return {
            "n_attributes": len(attributes), "n_dimensions": 0,
            "recovered": 0, "recovery_rate": 0.0, "threshold": threshold,
            "matches": [], "novel_dimensions": [],
        }

    attr_names = list(attributes)
    attr_vecs = embedder.encode([attribute_text(n, attributes[n]) for n in attr_names])
    dim_vecs = embedder.encode([dimension_text(d, statements_by_id) for d in dimensions])

    sim = np.clip(attr_vecs @ dim_vecs.T, -1.0, 1.0)   # (n_attr, n_dim)

    matches = []
    matched_dims: set[int] = set()
    for i, name in enumerate(attr_names):
        j = int(np.argmax(sim[i]))
        score = float(sim[i, j])
        hit = score >= threshold
        if hit:
            matched_dims.add(j)
        dim = dimensions[j]
        matches.append({
            "attribute": name,
            "cluster": attributes[name].get("cluster"),
            "best_dimension": dim.dimension_id,
            "best_dimension_label": (dim.llm_name or dim.label)[:120],
            "similarity": round(score, 4),
            "recovered": hit,
            "doc_freq": dim.doc_freq,
        })

    novel = [
        {
            "dimension_id": d.dimension_id,
            "label": (d.llm_name or d.label)[:120],
            "doc_freq": d.doc_freq,
            "discriminativeness": round(d.discriminativeness, 3),
            "best_attribute_similarity": round(float(np.max(sim[:, j])), 4),
        }
        for j, d in enumerate(dimensions) if j not in matched_dims
    ]
    novel.sort(key=lambda r: -r["discriminativeness"])

    recovered = sum(m["recovered"] for m in matches)
    by_cluster: dict[str, dict[str, int]] = {}
    for m in matches:
        c = m["cluster"] or "?"
        by_cluster.setdefault(c, {"total": 0, "recovered": 0})
        by_cluster[c]["total"] += 1
        by_cluster[c]["recovered"] += int(m["recovered"])

    return {
        "n_attributes": len(attributes),
        "n_dimensions": len(dimensions),
        "threshold": threshold,
        "recovered": recovered,
        "recovery_rate": round(recovered / len(attributes), 4) if attributes else 0.0,
        "by_cluster": by_cluster,
        "matches": sorted(matches, key=lambda m: -m["similarity"]),
        "novel_dimensions": novel,
    }


def render(report: dict, top_novel: int = 20) -> str:
    lines = [
        "# Attribute recovery — do induced dimensions rediscover the 44 hand-written attributes?",
        "",
        f"**{report['recovered']}/{report['n_attributes']} attributes recovered "
        f"({report['recovery_rate']:.0%})** from {report['n_dimensions']} induced "
        f"dimensions at similarity ≥ {report['threshold']}.",
        "",
    ]

    if report.get("by_cluster"):
        lines += ["## By MALDCA dimension cluster", "",
                  "| Cluster | Recovered | Total |", "|---|---|---|"]
        for c, v in sorted(report["by_cluster"].items()):
            lines.append(f"| {c} | {v['recovered']} | {v['total']} |")
        lines.append("")

    lines += [
        "## Per-attribute best match",
        "",
        "| Attribute | Recovered | Sim | Induced dimension | Docs |",
        "|---|---|---|---|---|",
    ]
    for m in report["matches"]:
        mark = "✓" if m["recovered"] else "·"
        label = str(m["best_dimension_label"]).replace("|", "\\|")
        lines.append(
            f"| `{m['attribute']}` | {mark} | {m['similarity']:.2f} | "
            f"{label} | {m['doc_freq']} |"
        )
    lines.append("")

    novel = report.get("novel_dimensions") or []
    if novel:
        lines += [
            "## Induced dimensions with no hand-written counterpart",
            "",
            f"{len(novel)} dimensions matched no attribute. These are candidate "
            "comparison dimensions the hand-built codebook missed — the corpus "
            "chose them, not the author's priors.",
            "",
            "| Dimension | Docs | Discrim. | Closest attribute sim |",
            "|---|---|---|---|",
        ]
        for d in novel[:top_novel]:
            label = str(d["label"]).replace("|", "\\|")
            lines.append(
                f"| {label} | {d['doc_freq']} | {d['discriminativeness']:.2f} | "
                f"{d['best_attribute_similarity']:.2f} |"
            )
        if len(novel) > top_novel:
            lines.append(f"| _{len(novel) - top_novel} more_ | | | |")
        lines.append("")

    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description="Measure whether induced dimensions recover MALDCA's 44 attributes."
    )
    p.add_argument("--result", type=Path, required=True,
                   help="*_result.json produced by iggen.run")
    p.add_argument("--statements", type=Path, default=None,
                   help="*_statements.json (defaults to sibling of --result)")
    p.add_argument("--threshold", type=float, default=DEFAULT_MATCH_THRESHOLD)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")

    data = json.loads(args.result.read_text())
    dimensions = [InducedDimension(**d) for d in data.get("dimensions", [])]

    stmt_path = args.statements or args.result.with_name(
        args.result.name.replace("_result.json", "_statements.json")
    )
    statements_by_id: dict[str, Statement] = {}
    if stmt_path.exists():
        statements_by_id = {
            s["statement_id"]: Statement.from_dict(s)
            for s in json.loads(stmt_path.read_text())
        }
    else:
        logger.warning("No statements file at %s — matching on labels only", stmt_path)

    report = recover(dimensions, statements_by_id, threshold=args.threshold)
    text = render(report)
    print("\n" + text)

    out = args.out or args.result.with_name(
        args.result.name.replace("_result.json", "_recovery.md")
    )
    out.write_text(text)
    out.with_suffix(".json").write_text(json.dumps(report, indent=2))
    logger.info("Wrote %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

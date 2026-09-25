# iggen/eval/single_doc.py — what does the pipeline find in ONE document,
# with no attribute list, no codebook, and no domain vocabulary?
#
# Tier 2 induction proper is a CORPUS operation: a dimension is kept when some
# documents have it and others do not, which is undefined for a single
# document (every cluster would have doc_freq = 1). So this tool reports the
# stage that IS well-defined on one document -- the distinct institutional
# FUNCTIONS the coder found and clustered -- and then, only afterwards, checks
# how many of MALDCA's 44 hand-written attributes those functions happen to
# cover.
#
# The order matters. The pipeline is never shown the attribute list. The list
# is applied at the end purely as a measuring stick, which is what makes the
# coverage number meaningful rather than circular.

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from iggen.agents.ig_coder import IGCoder, screen_document
from iggen.agents.induce import DimensionInducer
from iggen.agents.ingest import ingest
from iggen.agents.segment import segment
from iggen.config import CACHE_PATH
from iggen.core.cache import Cache
from iggen.core.embed import Embedder
from iggen.core.schema import DEONTIC_NONE, InducedDimension

logger = logging.getLogger(__name__)


def analyze(
    path: Path,
    distance_threshold: float = 0.35,
    cache: Optional[Cache] = None,
    embedder: Optional[Embedder] = None,
    name_them: bool = False,
) -> dict:
    """Code one document and cluster its statements into institutional functions."""
    cache = cache if cache is not None else Cache(CACHE_PATH)
    embedder = embedder or Embedder(cache=cache)

    doc_id, text = ingest(path, cache=cache)
    provisions = segment(text, doc_id)
    screened = screen_document(provisions)

    coder = IGCoder(cache=cache)
    statements = coder.code_document(provisions)
    institutional = [s for s in statements if s.is_institutional and s.function_phrase]

    # Cluster WITHIN the document. No discriminativeness filter is applied --
    # it is undefined for n_docs = 1 -- so every cluster is reported.
    inducer = DimensionInducer(embedder=embedder, distance_threshold=distance_threshold)
    inducer.induce(institutional, n_docs=1)
    functions = sorted(
        inducer.all_dimensions, key=lambda d: (-len(d.member_statement_ids), d.label)
    )

    if name_them and functions:
        from iggen.agents.induce import name_dimensions
        try:
            name_dimensions(functions, {s.statement_id: s for s in statements})
        except Exception as e:  # noqa: BLE001 — naming is cosmetic
            logger.warning("Naming failed (continuing): %s", e)

    by_type = Counter(s.statement_type for s in statements)
    by_deontic = Counter(s.deontic for s in institutional)
    actors = Counter(s.actor for s in institutional if s.actor)

    return {
        "doc_id": doc_id,
        "path": str(path),
        "chars": len(text),
        "n_provisions": len(provisions),
        "n_screened": len(screened),
        "n_statements": len(statements),
        "n_institutional": len(institutional),
        "n_functions": len(functions),
        "distance_threshold": distance_threshold,
        "by_statement_type": dict(by_type),
        "by_deontic": dict(by_deontic),
        "distinct_actors": len(actors),
        "top_actors": actors.most_common(12),
        "functions": [
            {
                "id": f.dimension_id,
                "name": f.llm_name,
                "label": f.label,
                "n_statements": len(f.member_statement_ids),
            }
            for f in functions
        ],
        "_dimensions": functions,          # kept in memory for the coverage step
        "_statements": statements,
    }


def coverage_against_attributes(
    result: dict, embedder: Optional[Embedder] = None, threshold: float = 0.55
) -> dict:
    """
    Measuring stick, applied only AFTER the functions were found: how many of
    MALDCA's hand-written attributes does this single document's induced
    function set cover?

    A miss is not necessarily a pipeline failure -- many of the 44 attributes
    describe things a given document genuinely does not contain, and no coder
    can find what is not there. The interesting quantity is coverage of the
    attributes whose subject matter the document actually addresses.
    """
    from iggen.eval.recovery import attribute_text, dimension_text, load_maldca_attributes

    embedder = embedder or Embedder()
    attributes = load_maldca_attributes()
    functions = result["_dimensions"]
    if not functions:
        return {"n_attributes": len(attributes), "covered": 0, "coverage": 0.0, "matches": []}

    stmt_by_id = {s.statement_id: s for s in result["_statements"]}
    attr_names = list(attributes)
    attr_vecs = embedder.encode([attribute_text(n, attributes[n]) for n in attr_names])
    fn_vecs = embedder.encode([dimension_text(f, stmt_by_id) for f in functions])
    sim = np.clip(attr_vecs @ fn_vecs.T, -1.0, 1.0)

    matches = []
    for i, name in enumerate(attr_names):
        j = int(np.argmax(sim[i]))
        score = float(sim[i, j])
        matches.append({
            "attribute": name,
            "cluster": attributes[name].get("cluster"),
            "covered": score >= threshold,
            "similarity": round(score, 4),
            "matched_function": (functions[j].llm_name or functions[j].label)[:90],
        })

    covered = sum(m["covered"] for m in matches)
    return {
        "n_attributes": len(attributes),
        "n_functions": len(functions),
        "threshold": threshold,
        "covered": covered,
        "coverage": round(covered / len(attributes), 4),
        "matches": sorted(matches, key=lambda m: -m["similarity"]),
    }


def render(result: dict, cov: Optional[dict] = None, top_functions: int = 60) -> str:
    lines = [
        f"# One document, no attribute list — `{result['doc_id']}`",
        "",
        "The pipeline was given this document and nothing else: no codebook, no "
        "attribute list, no domain vocabulary. Everything below was discovered "
        "from the text.",
        "",
        "| Stage | Count |",
        "|---|---|",
        f"| characters | {result['chars']:,} |",
        f"| provisions segmented | {result['n_provisions']} |",
        f"| passed institutional screen | {result['n_screened']} |",
        f"| IG statements coded | {result['n_statements']} |",
        f"| institutional statements | {result['n_institutional']} |",
        f"| **distinct institutional functions** | **{result['n_functions']}** |",
        f"| distinct actors bound | {result['distinct_actors']} |",
        "",
        "Statement types: "
        + ", ".join(f"{k} {v}" for k, v in sorted(result["by_statement_type"].items()))
        + ".  Deontic force: "
        + ", ".join(f"{k} {v}" for k, v in sorted(result["by_deontic"].items()))
        + ".",
        "",
    ]

    if result["top_actors"]:
        lines += ["**Actors the document binds** (discovered, not listed): "
                  + ", ".join(f"`{a}` ×{n}" for a, n in result["top_actors"]), ""]

    lines += [
        "## Institutional functions found",
        "",
        "| # | Function | Statements |",
        "|---|---|---|",
    ]
    for i, f in enumerate(result["functions"][:top_functions], start=1):
        label = (f["name"] or f["label"] or f["id"])
        label = " ".join(str(label).split())[:88].replace("|", "\\|")
        lines.append(f"| {i} | {label} | {f['n_statements']} |")
    if len(result["functions"]) > top_functions:
        lines.append(f"| … | _{len(result['functions']) - top_functions} more_ | |")
    lines.append("")

    if cov:
        lines += [
            "## Measuring stick — coverage of MALDCA's hand-written attributes",
            "",
            f"Applied **after** the functions were found, never before. "
            f"**{cov['covered']}/{cov['n_attributes']}** hand-written attributes "
            f"have a matching induced function at similarity ≥ {cov['threshold']} "
            f"(**{cov['coverage']:.0%}**).",
            "",
            "A miss is not automatically a failure: many attributes describe things "
            "this document genuinely does not contain, and no coder can find what is "
            "not there.",
            "",
            "| Attribute | Covered | Sim | Matched function |",
            "|---|---|---|---|",
        ]
        for m in cov["matches"]:
            mark = "✓" if m["covered"] else "·"
            fn = str(m["matched_function"]).replace("|", "\\|")
            lines.append(
                f"| `{m['attribute']}` | {mark} | {m['similarity']:.2f} | {fn} |"
            )
        lines.append("")

    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description="Analyze a single document with no attribute list."
    )
    p.add_argument("--file", type=Path, required=True)
    p.add_argument("--cluster-distance", type=float, default=0.35)
    p.add_argument("--match-threshold", type=float, default=0.55)
    p.add_argument("--name", action="store_true", help="LLM pass to name each function")
    p.add_argument("--no-coverage", action="store_true",
                   help="skip the 44-attribute measuring stick")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")

    cache = Cache(CACHE_PATH)
    embedder = Embedder(cache=cache)
    result = analyze(
        args.file, args.cluster_distance, cache, embedder, name_them=args.name
    )
    cov = None if args.no_coverage else coverage_against_attributes(
        result, embedder, args.match_threshold
    )

    text = render(result, cov)
    print("\n" + text)

    if args.out:
        args.out.write_text(text)
        payload = {k: v for k, v in result.items() if not k.startswith("_")}
        payload["coverage"] = cov
        args.out.with_suffix(".json").write_text(json.dumps(payload, indent=2))
        logger.info("Wrote %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

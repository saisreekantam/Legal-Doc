# iggen/agents/report.py — Agent 7: human-readable output.
#
# Every score decomposes to named dimensions with verbatim evidence spans. A
# cosine of 0.541 explains nothing; a convergence of 0.34 with "17 dimensions
# present in A only, 2 deontic conflicts" is auditable by a domain expert who
# has never seen the code.

from __future__ import annotations

from typing import Optional, Sequence

from iggen.core.schema import InducedDimension, PairScore

if False:  # typing only
    from iggen.pipeline import CorpusResult


def _dim_label(dim: InducedDimension, max_chars: int = 70) -> str:
    text = dim.llm_name or dim.label or dim.dimension_id
    text = " ".join(str(text).split())
    return text[:max_chars] + ("…" if len(text) > max_chars else "")


def render_dimensions(result: "CorpusResult", top: int = 40) -> str:
    lines = [
        "## Induced dimensions",
        "",
        f"{len(result.all_dimensions)} raw clusters → "
        f"**{len(result.dimensions)} discriminative dimensions** "
        f"across {len(result.doc_ids)} documents.",
        "",
        "| # | Dimension | Docs | Discrim. | Label |",
        "|---|---|---|---|---|",
    ]
    for i, dim in enumerate(result.dimensions[:top], start=1):
        label = _dim_label(dim).replace("|", "\\|")
        lines.append(
            f"| {i} | `{dim.dimension_id}` | {dim.doc_freq}/{len(result.doc_ids)} | "
            f"{dim.discriminativeness:.2f} | {label} |"
        )
    if len(result.dimensions) > top:
        lines.append(f"| … | _{len(result.dimensions) - top} more_ | | | |")
    lines.append("")
    return "\n".join(lines)


def render_profiles(result: "CorpusResult") -> str:
    lines = [
        "## Document profiles",
        "",
        "| Document | Provisions | Institutional statements | Dimensions present |",
        "|---|---|---|---|",
    ]
    n_dims = len(result.dimensions)
    for doc_id in result.doc_ids:
        p = result.profiles.get(doc_id)
        if p is None:
            continue
        lines.append(
            f"| {doc_id} | {p.n_provisions} | {p.n_statements} | "
            f"{len(p.present_dimensions())}/{n_dims} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_pairs(result: "CorpusResult", top: int = 25) -> str:
    if not result.pairs:
        return ""
    ranked = sorted(result.pairs, key=lambda p: -p.convergence)
    lines = [
        "## Pairwise convergence (symmetric, reference-free)",
        "",
        "`convergence` averages agreement over dimensions present in at least one "
        "document. Shared absence earns no credit.",
        "",
        "| Pair | Convergence | Shared | Only A | Only B | Deontic conflicts |",
        "|---|---|---|---|---|---|",
    ]
    for p in ranked[:top]:
        lines.append(
            f"| {p.doc_a} × {p.doc_b} | **{p.convergence:.3f}** | {p.n_shared} | "
            f"{p.n_only_a} | {p.n_only_b} | {len(p.deontic_conflicts)} |"
        )
    if len(ranked) > top:
        lines.append(f"| _{len(ranked) - top} more pairs_ | | | | | |")
    lines.append("")
    return "\n".join(lines)


def render_conformity(result: "CorpusResult") -> str:
    if not result.conformity:
        return ""
    ranked = sorted(result.conformity, key=lambda c: -c.conformity)
    ref = result.reference_id
    lines = [
        f"## Conformity to `{ref}` (asymmetric, reference-anchored)",
        "",
        "How much of the reference's institutional profile does each document "
        "implement? Dimensions a document adds beyond the reference are not "
        "penalized.",
        "",
        "| Document | Conformity | Implemented / reference dimensions |",
        "|---|---|---|",
    ]
    for c in ranked:
        lines.append(
            f"| {c.doc} | **{c.conformity:.3f}** | "
            f"{c.n_implemented}/{c.n_reference_dimensions} |"
        )
    lines.append("")
    return "\n".join(lines)


def explain_pair(
    result: "CorpusResult", pair: PairScore, top: int = 12
) -> str:
    """Dimension-level breakdown of one pair — the auditability surface."""
    dims = result.dimension_by_id()
    pa = result.profiles[pair.doc_a]
    pb = result.profiles[pair.doc_b]

    lines = [
        f"### {pair.doc_a} × {pair.doc_b} — convergence {pair.convergence:.3f}",
        "",
        f"{pair.n_shared} shared, {pair.n_only_a} only in {pair.doc_a}, "
        f"{pair.n_only_b} only in {pair.doc_b}, "
        f"{len(pair.deontic_conflicts)} deontic conflicts.",
        "",
        "| Dimension | Score | " + pair.doc_a + " | " + pair.doc_b + " |",
        "|---|---|---|---|",
    ]
    ordered = sorted(pair.per_dimension.items(), key=lambda kv: kv[1])
    for dim_id, score in ordered[:top]:
        dim = dims.get(dim_id)
        label = _dim_label(dim, 46).replace("|", "\\|") if dim else dim_id
        ia = pa.instances.get(dim_id)
        ib = pb.instances.get(dim_id)
        sa = f"`{ia.deontic}`" if ia and ia.present else "—"
        sb = f"`{ib.deontic}`" if ib and ib.present else "—"
        lines.append(f"| {label} | {score:.2f} | {sa} | {sb} |")
    lines.append("")
    return "\n".join(lines)


def render_report(
    result: "CorpusResult",
    title: str = "iggen — induced institutional convergence",
    explain_top: int = 0,
) -> str:
    stats = result.coder_stats or {}
    parts = [
        f"# {title}",
        "",
        f"_{len(result.doc_ids)} documents · {len(result.statements)} statements · "
        f"{len(result.dimensions)} induced dimensions · "
        f"{len(result.pairs)} pairs · {result.timings.get('total', 0):.0f}s_",
        "",
        "Comparison dimensions were **induced from the corpus**, not authored. "
        "No domain vocabulary appears anywhere in the pipeline.",
        "",
    ]
    if stats:
        parts += [
            "| Coder | Count |",
            "|---|---|",
            f"| provisions seen | {stats.get('provisions_seen', 0)} |",
            f"| screened out (no modal/definitional verb) | {stats.get('provisions_screened_out', 0)} |",
            f"| cache hits | {stats.get('cache_hits', 0)} |",
            f"| LLM calls | {stats.get('llm_calls', 0)} |",
            f"| single retries | {stats.get('retries', 0)} |",
            f"| failures | {stats.get('failures', 0)} |",
            "",
        ]
    parts += [
        render_profiles(result),
        render_dimensions(result),
        render_pairs(result),
        render_conformity(result),
    ]
    if explain_top and result.pairs:
        parts.append("## Pair breakdowns")
        parts.append("")
        ranked = sorted(result.pairs, key=lambda p: -p.convergence)
        for pair in ranked[:explain_top]:
            parts.append(explain_pair(result, pair))
    return "\n".join(p for p in parts if p)

#!/usr/bin/env python3
# iggen/run_domain.py — end-to-end run on any labelled corpus.
#
# Domain-agnostic by construction: the corpus, the reference instrument and
# the evaluation label all come from a manifest, so the same code runs on
# domain-name dispute policies labelled by mechanism type and on
# data-protection statutes labelled by EU adequacy decision, with no edits.
# That is the generalization claim, made executable.
#
# CONFORMITY IS THE PRIMARY OUTPUT. Leave-one-document-out testing on the NDRP
# corpus (results/TIER3_VALIDATION.md) found that symmetric convergence does
# not beat a trivial baseline on unseen jurisdictions (0.797 vs 0.799), while
# reference-anchored conformity transfers intact (0.960 vs 0.850). So
# conformity is reported first and convergence second, and both are reported
# held-out rather than in-sample.
#
#   python -m iggen.run_domain \
#       --manifest /var/tmp/maldca/dp_corpus/corpus_manifest.json \
#       --validation /var/tmp/maldca/dp_corpus/validation.json \
#       --prefix dp_adequacy

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from iggen.agents.compare import Comparator
from iggen.agents.ig_coder import IGCoder
from iggen.agents.induce import DimensionInducer, name_dimensions
from iggen.agents.ingest import ingest
from iggen.agents.profile import Profiler
from iggen.agents.segment import segment
from iggen.config import CACHE_PATH, RESULTS_DIR
from iggen.core.cache import Cache
from iggen.core.embed import Embedder
from iggen.core.schema import Statement
from iggen.eval.labels import LabelSet
from iggen.eval.mechanism import auc
from iggen.eval.merge import dimension_centroids, merge_dimensions

logger = logging.getLogger(__name__)


# ── corpus selection ─────────────────────────────────────────────────────────

def select_documents(
    manifest: Path, validation: Optional[Path], skip: Sequence[str] = (),
) -> tuple[list[Path], LabelSet]:
    """
    Choose the documents to run on.

    Anything the quality gate marked unusable is excluded here rather than
    silently coded: a wrong instrument or a PDF that lost its word boundaries
    produces confident garbage downstream, which is worse than a smaller corpus.
    """
    data = json.loads(manifest.read_text())
    usable_ids = None
    if validation and validation.exists():
        v = json.loads(validation.read_text())
        usable_ids = {r["id"] for r in v.get("usable", [])}
        rejected = [r["id"] for r in v.get("failed", [])]
        if rejected:
            logger.warning("Quality gate excluded: %s", ", ".join(rejected))

    paths, keep = [], []
    for d in data.get("documents", []):
        jid = d["id"]
        if jid in set(skip):
            logger.warning("Skipping %s (explicitly excluded)", jid)
            continue
        if usable_ids is not None and jid not in usable_ids:
            continue
        p = Path(d["path"])
        if not p.exists():
            logger.warning("Missing file for %s: %s", jid, p)
            continue
        paths.append(p)
        keep.append(jid)

    labels = LabelSet.from_manifest(manifest, only=keep)
    return paths, labels


# ── evaluation ───────────────────────────────────────────────────────────────

def evaluate(
    profiles, dims, embedder, labels: LabelSet, eval_pairs=None,
) -> dict:
    """Conformity to the reference (primary) and symmetric convergence."""
    comparator = Comparator(dims, embedder=embedder)
    doc_ids = sorted(profiles)

    conf_scores, conf_labels, conf_rows = [], [], []
    ref = labels.reference
    if ref and ref in profiles:
        for c in comparator.score_all_conformity(profiles, ref):
            lab = labels.label_of(c.doc)
            conf_rows.append({"doc": c.doc, "conformity": c.conformity,
                              "label": lab, "implemented": c.n_implemented,
                              "of": c.n_reference_dimensions})
            if lab is not None:
                conf_scores.append(c.conformity)
                conf_labels.append(lab)

    pairs = eval_pairs if eval_pairs is not None else list(combinations(doc_ids, 2))
    conv_scores, conv_labels = [], []
    for a, b in pairs:
        same = labels.same_label(a, b)
        if same is None:
            continue
        conv_labels.append(same)
        conv_scores.append(comparator.score_pair(profiles[a], profiles[b]).convergence)

    mean = lambda xs: (sum(xs) / len(xs)) if xs else 0.0  # noqa: E731
    pos = [s for s, l in zip(conf_scores, conf_labels) if l == 1]
    neg = [s for s, l in zip(conf_scores, conf_labels) if l == 0]
    same = [s for s, l in zip(conv_scores, conv_labels) if l == 1]
    diff = [s for s, l in zip(conv_scores, conv_labels) if l == 0]

    return {
        "n_documents": len(doc_ids),
        "n_dimensions": len(dims),
        "conformity": {
            "auc": auc(conf_scores, conf_labels),
            "mean_positive": round(mean(pos), 4),
            "mean_negative": round(mean(neg), 4),
            "separation": round(mean(pos) - mean(neg), 4),
            "n_scored": len(conf_scores),
            "per_document": sorted(conf_rows, key=lambda r: -r["conformity"]),
        },
        "convergence": {
            "auc": auc(conv_scores, conv_labels),
            "mean_same_label": round(mean(same), 4),
            "mean_diff_label": round(mean(diff), 4),
            "separation": round(mean(same) - mean(diff), 4),
            "n_pairs": len(conv_scores),
        },
    }


def run_lodo(
    statements: Sequence[Statement], labels: LabelSet, embedder: Embedder,
    base_distance: float, target: Optional[int], sim_floor: float = 0.55,
) -> dict:
    """
    Leave-one-document-out: induce on N-1, project the held-out document in.

    The document is the unit of generalization, so an unseen jurisdiction is
    scored by a schema that never saw it.
    """
    from iggen.eval.lodo import project

    all_docs = sorted({s.doc_id for s in statements})
    ref = labels.reference
    conf_scores, conf_labels, rows = [], [], []

    for held in all_docs:
        if held == ref:
            continue
        train = [s for s in statements if s.doc_id != held]
        train_docs = [d for d in all_docs if d != held]
        if ref not in train_docs:
            continue

        dims = DimensionInducer(
            embedder=embedder, distance_threshold=base_distance
        ).induce(train, n_docs=len(train_docs))
        if not dims:
            continue
        if target:
            cents = dimension_centroids(dims, train, embedder)
            dims = merge_dimensions(dims, cents, target, len(train_docs))

        centroids = dimension_centroids(dims, train, embedder)
        keep = np.flatnonzero(np.linalg.norm(centroids, axis=1) > 1e-9)
        dims = [dims[i] for i in keep]
        centroids = centroids[keep]
        if not dims:
            continue

        projected = project(statements, dims, centroids, embedder, sim_floor)
        profiles = Profiler().build(all_docs, statements, projected)
        comparator = Comparator(dims, embedder=embedder)
        score = comparator.score_conformity(profiles[held], profiles[ref]).conformity

        lab = labels.label_of(held)
        rows.append({"doc": held, "conformity": score, "label": lab,
                     "n_dimensions": len(dims)})
        if lab is not None:
            conf_scores.append(score)
            conf_labels.append(lab)
        logger.info("LODO %s: conformity %.3f (label=%s, %d dims)",
                    held, score, lab, len(dims))

    mean = lambda xs: (sum(xs) / len(xs)) if xs else 0.0  # noqa: E731
    pos = [s for s, l in zip(conf_scores, conf_labels) if l == 1]
    neg = [s for s, l in zip(conf_scores, conf_labels) if l == 0]
    return {
        "n_folds": len(rows),
        "auc": auc(conf_scores, conf_labels),
        "mean_positive": round(mean(pos), 4),
        "mean_negative": round(mean(neg), 4),
        "separation": round(mean(pos) - mean(neg), 4),
        "per_document": sorted(rows, key=lambda r: -r["conformity"]),
    }


# ── report ───────────────────────────────────────────────────────────────────

def render(result: dict, labels: LabelSet, title: str) -> str:
    ins, lodo = result["in_sample"], result.get("lodo") or {}
    c, v = ins["conformity"], ins["convergence"]
    pos, neg = labels.positive_name, labels.negative_name

    lines = [
        f"# {title}",
        "",
        f"_{labels.describe()}_",
        "",
        f"{result['n_statements']} institutional statements from "
        f"{result['n_provisions']} provisions · "
        f"{ins['n_dimensions']} induced dimensions · "
        f"{result['timings'].get('total', 0):.0f}s",
        "",
        "Comparison dimensions were **induced from this corpus**. No domain "
        "schema, no attribute list, no hand-written vocabulary.",
        "",
        "## Conformity to the reference — primary result",
        "",
        "Reference-anchored conformity is reported first because it is the "
        "quantity that survived held-out testing on the NDRP corpus; symmetric "
        "convergence did not.",
        "",
        "| Metric | In-sample | **Held out (LODO)** |",
        "|---|---|---|",
        f"| AUC | {c['auc']:.3f} | "
        f"**{lodo.get('auc', float('nan')):.3f}** |" if lodo.get("auc") is not None
        else f"| AUC | {c['auc']:.3f} | — |",
        f"| mean, label=1 | {c['mean_positive']:.3f} | "
        f"{lodo.get('mean_positive', float('nan')):.3f} |",
        f"| mean, label=0 | {c['mean_negative']:.3f} | "
        f"{lodo.get('mean_negative', float('nan')):.3f} |",
        f"| separation | {c['separation']:+.3f} | "
        f"{lodo.get('separation', float('nan')):+.3f} |",
        "",
        "### Per-document conformity (held out where available)",
        "",
        "| Document | label | conformity | dims implemented |",
        "|---|---|---|---|",
    ]
    lodo_by = {r["doc"]: r for r in lodo.get("per_document", [])}
    for r in c["per_document"]:
        held = lodo_by.get(r["doc"], {}).get("conformity")
        shown = held if held is not None else r["conformity"]
        lab = "—" if r["label"] is None else str(r["label"])
        lines.append(
            f"| {labels.names.get(r['doc'], r['doc'])[:44]} | {lab} | "
            f"**{shown:.3f}** | {r['implemented']}/{r['of']} |"
        )

    lines += [
        "",
        "## Symmetric convergence — secondary",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| AUC (same-label detection) | {v['auc']:.3f} |" if v["auc"] is not None
        else "| AUC | n/a (one class) |",
        f"| mean same-label | {v['mean_same_label']:.3f} |",
        f"| mean different-label | {v['mean_diff_label']:.3f} |",
        f"| separation | {v['separation']:+.3f} |",
        f"| pairs scored | {v['n_pairs']} |",
        "",
    ]
    if result["n_documents"] < 15:
        lines += [
            "> **Underpowered.** Below the ~15-document floor where cluster "
            "discriminativeness becomes meaningful. Treat as a pilot; "
            "confidence intervals are wide and single AUC figures should not "
            "be quoted without them.",
            "",
        ]
    return "\n".join(lines)


# ── main ─────────────────────────────────────────────────────────────────────

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Run iggen on any labelled corpus.")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--validation", type=Path, default=None)
    p.add_argument("--skip", nargs="+", default=[])
    p.add_argument("--prefix", default="domain")
    p.add_argument("--out", type=Path, default=RESULTS_DIR)
    p.add_argument("--title", default=None)
    p.add_argument("--base-distance", type=float, default=0.30)
    p.add_argument("--merge-to", type=int, default=35)
    p.add_argument("--no-merge", action="store_true")
    p.add_argument("--no-lodo", action="store_true")
    p.add_argument("--name-dimensions", action="store_true")
    args = p.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-7s %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )

    t0 = time.time()
    paths, labels = select_documents(args.manifest, args.validation, args.skip)
    if not paths:
        logger.error("No usable documents selected")
        return 2
    logger.info("Corpus: %s", labels.describe())

    cache = Cache(CACHE_PATH)
    embedder = Embedder(cache=cache)
    coder = IGCoder(cache=cache)

    # ── ingest, segment, code ────────────────────────────────────────────────
    statements: list[Statement] = []
    n_provisions = 0
    for i, path in enumerate(paths, start=1):
        doc_id, text = ingest(path, cache=cache)
        provisions = segment(text, doc_id)
        n_provisions += len(provisions)
        logger.info("── [%d/%d] %s: %d provisions", i, len(paths), doc_id,
                    len(provisions))
        statements.extend(coder.code_document(provisions))
    t_code = time.time()

    institutional = [s for s in statements
                     if s.is_institutional and s.function_phrase.strip()]
    logger.info("Coded %d statements (%d institutional) in %.0fs — %s",
                len(statements), len(institutional), t_code - t0, coder.stats)

    doc_ids = sorted({s.doc_id for s in statements})

    # ── induce, merge, profile ───────────────────────────────────────────────
    dims = DimensionInducer(
        embedder=embedder, distance_threshold=args.base_distance
    ).induce(institutional, n_docs=len(doc_ids))
    if not args.no_merge and args.merge_to and len(dims) > args.merge_to:
        cents = dimension_centroids(dims, institutional, embedder)
        dims = merge_dimensions(dims, cents, args.merge_to, len(doc_ids))
    logger.info("Induced %d dimensions", len(dims))

    if args.name_dimensions and dims:
        try:
            name_dimensions(dims, {s.statement_id: s for s in statements})
        except Exception as e:  # noqa: BLE001 — naming is cosmetic
            logger.warning("Dimension naming failed: %s", e)

    profiles = Profiler().build(doc_ids, institutional, dims)
    in_sample = evaluate(profiles, dims, embedder, labels)

    lodo = None
    if not args.no_lodo:
        logger.info("── leave-one-document-out ──")
        lodo = run_lodo(institutional, labels, embedder,
                        args.base_distance,
                        None if args.no_merge else args.merge_to)

    result = {
        "corpus": str(args.manifest),
        "n_documents": len(doc_ids),
        "n_provisions": n_provisions,
        "n_statements": len(institutional),
        "base_distance": args.base_distance,
        "merge_to": None if args.no_merge else args.merge_to,
        "coder_stats": dict(coder.stats),
        "label": labels.label_name,
        "reference": labels.reference,
        "in_sample": in_sample,
        "lodo": lodo,
        "timings": {"code": round(t_code - t0, 1),
                    "total": round(time.time() - t0, 1)},
    }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{args.prefix}_result.json").write_text(json.dumps(result, indent=2))
    (out_dir / f"{args.prefix}_statements.json").write_text(
        json.dumps([s.to_dict() for s in statements], indent=2))

    text = render(result, labels, args.title or f"iggen — {args.prefix}")
    (out_dir / f"{args.prefix}_report.md").write_text(text)
    print("\n" + text)
    logger.info("Wrote %s_{result.json,statements.json,report.md} to %s",
                args.prefix, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())

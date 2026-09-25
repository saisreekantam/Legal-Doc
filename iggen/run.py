#!/usr/bin/env python3
# iggen/run.py — CLI for the schema-induction pipeline.
#
#   python -m iggen.run --corpus maldca/data/wang_10_countries --glob '*.txt' \
#          --reference UDRP_Policy_ICANN_2024 --prefix ndrp_txt
#
#   python -m iggen.run --files a.pdf b.pdf --limit-provisions 20 --dry-run

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from iggen.config import CACHE_PATH, RESULTS_DIR
from iggen.core.cache import Cache
from iggen.core.embed import Embedder
from iggen.pipeline import Pipeline


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Induce institutional comparison dimensions from a corpus "
                    "and score document convergence."
    )
    src = p.add_argument_group("corpus")
    src.add_argument("--corpus", type=Path, help="directory of documents")
    src.add_argument("--glob", default="*", help="glob within --corpus (default: *)")
    src.add_argument("--files", nargs="+", type=Path, help="explicit document paths")
    src.add_argument("--reference", help="doc_id to compute conformity against")
    src.add_argument("--max-docs", type=int, default=0, help="cap document count")

    run = p.add_argument_group("run")
    run.add_argument("--prefix", default="run", help="output filename prefix")
    run.add_argument("--out", type=Path, default=RESULTS_DIR)
    run.add_argument("--cluster-distance", type=float, default=None,
                     help="override cosine distance threshold for clustering")
    run.add_argument("--name-dimensions", action="store_true",
                     help="LLM pass to give each dimension a short name")
    run.add_argument("--explain", type=int, default=0,
                     help="include dimension-level breakdowns for the top N pairs")
    run.add_argument("--limit-provisions", type=int, default=0,
                     help="cap provisions per document (smoke tests)")
    run.add_argument("--no-cache", action="store_true")
    run.add_argument("--dry-run", action="store_true",
                     help="ingest and segment only; no LLM calls")
    run.add_argument("-v", "--verbose", action="store_true")
    return p


def collect_paths(args) -> list[Path]:
    paths: list[Path] = []
    if args.corpus:
        paths.extend(sorted(Path(args.corpus).glob(args.glob)))
    if args.files:
        paths.extend(Path(f) for f in args.files)
    paths = [p for p in paths if p.is_file() and p.suffix.lower() in (".txt", ".pdf")]
    if args.max_docs:
        paths = paths[: args.max_docs]
    return paths


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s  %(levelname)-7s  %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger("iggen.run")

    paths = collect_paths(args)
    if not paths:
        log.error("No input documents found.")
        return 2
    log.info("Corpus: %d documents", len(paths))

    cache = Cache(CACHE_PATH, enabled=not args.no_cache)
    pipeline = Pipeline(cache=cache, embedder=Embedder(cache=cache))

    if args.dry_run:
        provisions = pipeline.ingest_and_segment(paths)
        total = sum(len(v) for v in provisions.values())
        from iggen.agents.ig_coder import screen_document
        per_doc = {doc: len(screen_document(provs)) for doc, provs in provisions.items()}
        keep = sum(per_doc.values())
        print(f"\n{len(provisions)} documents, {total} provisions, "
              f"{keep} pass the institutional screen ({keep / max(total,1):.0%})\n")
        for doc_id, provs in sorted(provisions.items()):
            print(f"  {doc_id:<42} {len(provs):>4} provisions  {per_doc[doc_id]:>4} coded")
        return 0

    result = pipeline.run(
        paths,
        reference_id=args.reference,
        name_dims=args.name_dimensions,
        distance_threshold=args.cluster_distance,
    )

    if args.limit_provisions:
        log.warning("--limit-provisions applies to coding only; see run_smoke.py")

    from iggen.agents.report import render_report

    report = render_report(result, explain_top=args.explain)
    print("\n" + report)

    paths_out = Pipeline.save(result, out_dir=args.out, prefix=args.prefix)
    md = Path(args.out) / f"{args.prefix}_report.md"
    md.write_text(report)
    paths_out["report"] = md
    log.info("Wrote %d output files to %s", len(paths_out), args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

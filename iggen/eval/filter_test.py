# iggen/eval/filter_test.py — does extraction quality bound the results?
#
# The missing-match diagnostic (eval/diagnose.py) found the loss concentrated
# in a "borderline" band, and the extraction audit found why: 52% of coded
# statements carry no Object, so their clustering key collapses to a bare verb
# ("submit", "notify", "be awarded") that is generic across every policy in
# the corpus and cannot cluster meaningfully with anything.
#
# This tests that diagnosis directly. If dropping contentless statements
# RAISES convergence and AUC, then extraction quality -- not the scoring
# formula and not the clustering threshold -- is the binding constraint, and
# the fix belongs in the coder prompt.
#
# Filters are applied to already-coded statements, so this costs no inference.

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from iggen.config import CACHE_PATH
from iggen.core.cache import Cache
from iggen.core.embed import Embedder
from iggen.eval.sweep import load_statements, run_one

logger = logging.getLogger(__name__)


def has_object(s) -> bool:
    c = s.components or {}
    return bool(c.get("Bdir") or c.get("P"))


FILTERS = {
    "baseline (all statements)": lambda s: True,
    "function phrase >= 3 words": lambda s: len(s.function_phrase.split()) >= 3,
    "function phrase >= 4 words": lambda s: len(s.function_phrase.split()) >= 4,
    "function phrase >= 5 words": lambda s: len(s.function_phrase.split()) >= 5,
    "has Object": has_object,
    "has Object + >= 4 words": lambda s: has_object(s) and len(s.function_phrase.split()) >= 4,
    "has Deontic": lambda s: s.deontic != "none",
    "has Deontic + Object": lambda s: s.deontic != "none" and has_object(s),
    "has Deontic + Object + >=4w": lambda s: (
        s.deontic != "none" and has_object(s) and len(s.function_phrase.split()) >= 4
    ),
}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Test whether extraction quality bounds results.")
    p.add_argument("--statements", type=Path, required=True)
    p.add_argument("--reference", default="UDRP_Policy_ICANN_2024")
    p.add_argument("--distance", type=float, default=0.45)
    p.add_argument("--linkage", nargs="+", default=["average"],
                   choices=["average", "single", "complete"])
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)-7s %(message)s")

    statements = load_statements(args.statements)
    doc_ids = sorted({s.doc_id for s in statements})
    embedder = Embedder(cache=Cache(CACHE_PATH))
    print(f"{len(statements)} statements, {len(doc_ids)} documents, "
          f"distance={args.distance}\n")

    rows = []
    for linkage in args.linkage:
        print(f"── linkage = {linkage}")
        header = (f"  {'filter':<32} {'kept':>6} {'dims':>5} {'/doc':>6} "
                  f"{'AUC':>6} {'same':>6} {'cross':>6} {'confAUC':>8}")
        print(header)
        for name, fn in FILTERS.items():
            sub = [s for s in statements if fn(s)]
            if not sub:
                continue
            r = run_one(sub, doc_ids, args.distance, embedder, args.reference,
                        linkage=linkage)
            r["filter"] = name
            r["linkage"] = linkage
            r["n_kept"] = len(sub)
            rows.append(r)
            auc = f"{r['auc']:.3f}" if r["auc"] is not None else "  —  "
            ca = f"{r['auc_conformity']:.3f}" if r.get("auc_conformity") is not None else "  —  "
            print(f"  {name:<32} {len(sub):>6} {r['n_dimensions']:>5} "
                  f"{r['mean_dims_present']:>6} {auc:>6} {r['mean_same']:>6.3f} "
                  f"{r['mean_cross']:>6.3f} {ca:>8}")
        print()

    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=2))
        logger.info("Wrote %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

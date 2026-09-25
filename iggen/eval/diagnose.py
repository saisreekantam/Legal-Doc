# iggen/eval/diagnose.py — WHERE are the missing matches?
#
# The pipeline ranks pairs correctly (mechanism AUC 0.812) but reports tiny
# absolute overlap (mean same-mechanism convergence 0.086). Two documents with
# ~31 dimensions each share only a handful. Before touching the scoring
# formula, this tool localises the loss.
#
# For every dimension present in A but NOT in B, it asks: does B contain a
# statement that performs this function anyway, one that simply landed in a
# different cluster?
#
#   nearest B statement is highly similar   -> CLUSTERING failure.
#       B does the same institutional work; over-fragmentation hid it. Fixable
#       without any domain knowledge (merge synonymous functions, hierarchical
#       clustering).
#
#   nearest B statement is borderline       -> BORDERLINE.
#       Needs human adjudication; reported separately rather than assumed.
#
#   nearest B statement is dissimilar       -> ABSENT-OR-EXTRACTION.
#       Either B genuinely lacks the institution (a true signal the scorer
#       SHOULD count as divergence) or the coder missed it. These two cannot
#       be separated automatically -- only by reading B's text -- so the tool
#       emits sampled cases for manual inspection instead of guessing.
#
# The split between the first and last bucket is the number that decides what
# to fix: a clustering-dominated loss is an engineering problem, an
# absence-dominated loss means the low convergence is largely REAL.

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

from iggen.config import CACHE_PATH
from iggen.core.cache import Cache
from iggen.core.embed import Embedder
from iggen.core.schema import InducedDimension, Statement
from iggen.eval.mechanism import mechanism_of

logger = logging.getLogger(__name__)

# Similarity of an unmatched dimension to the nearest statement in the other
# document. Deliberately generous at the top: a 0.75+ cosine between two short
# institutional-function phrases is a strong claim of same-function.
HIGH_SIM = 0.75
LOW_SIM = 0.55


def load(result_path: Path, statements_path: Path) -> tuple[dict, list[Statement]]:
    result = json.loads(Path(result_path).read_text())
    statements = [Statement.from_dict(d) for d in json.loads(Path(statements_path).read_text())]
    return result, statements


def diagnose(
    result: dict,
    statements: Sequence[Statement],
    embedder: Embedder,
    max_pairs: int = 20,
    seed: int = 0,
    same_mechanism_only: bool = True,
) -> dict:
    doc_ids = result["doc_ids"]
    profiles = result["profiles"]
    dims = {d["dimension_id"]: d for d in result["dimensions"]}

    institutional = [s for s in statements if s.is_institutional and s.function_phrase]
    by_doc: dict[str, list[Statement]] = {}
    for s in institutional:
        by_doc.setdefault(s.doc_id, []).append(s)

    # Embed every statement once; index per document.
    all_phrases = [s.function_phrase for s in institutional]
    vecs = embedder.encode(all_phrases)
    idx_of = {s.statement_id: i for i, s in enumerate(institutional)}

    # Dimension representation = centroid of its member statements' vectors.
    dim_vec: dict[str, np.ndarray] = {}
    for did, d in dims.items():
        ids = [i for i in (idx_of.get(m) for m in d["member_statement_ids"]) if i is not None]
        if not ids:
            continue
        c = vecs[ids].mean(axis=0)
        n = np.linalg.norm(c)
        dim_vec[did] = c / n if n > 1e-9 else c

    # Candidate pairs.
    mech = {d: mechanism_of(d) for d in doc_ids}
    pairs = []
    for i, a in enumerate(doc_ids):
        for b in doc_ids[i + 1:]:
            if same_mechanism_only and not (
                mech.get(a) and mech.get(a) == mech.get(b)
            ):
                continue
            pairs.append((a, b))
    random.Random(seed).shuffle(pairs)
    pairs = pairs[:max_pairs]

    buckets = Counter()
    cases: list[dict] = []
    per_pair = []

    for a, b in pairs:
        pa, pb = profiles[a], profiles[b]
        present_a = {k for k, v in pa["instances"].items() if v["present"]}
        present_b = {k for k, v in pb["instances"].items() if v["present"]}

        b_stmts = by_doc.get(b, [])
        a_stmts = by_doc.get(a, [])
        b_idx = [idx_of[s.statement_id] for s in b_stmts]
        a_idx = [idx_of[s.statement_id] for s in a_stmts]
        b_mat = vecs[b_idx] if b_idx else np.zeros((0, vecs.shape[1]), dtype=np.float32)
        a_mat = vecs[a_idx] if a_idx else np.zeros((0, vecs.shape[1]), dtype=np.float32)

        pair_counts = Counter()

        for direction, only, other_mat, other_stmts, other_doc in (
            ("a_only", present_a - present_b, b_mat, b_stmts, b),
            ("b_only", present_b - present_a, a_mat, a_stmts, a),
        ):
            for did in only:
                dv = dim_vec.get(did)
                if dv is None or other_mat.shape[0] == 0:
                    buckets["absent_or_extraction"] += 1
                    pair_counts["absent_or_extraction"] += 1
                    continue
                sims = other_mat @ dv
                j = int(np.argmax(sims))
                best = float(sims[j])

                if best >= HIGH_SIM:
                    bucket = "clustering"
                elif best >= LOW_SIM:
                    bucket = "borderline"
                else:
                    bucket = "absent_or_extraction"
                buckets[bucket] += 1
                pair_counts[bucket] += 1

                cases.append({
                    "pair": f"{a} × {b}",
                    "direction": direction,
                    "bucket": bucket,
                    "dimension_id": did,
                    "dimension_label": (dims[did].get("llm_name")
                                        or dims[did].get("label", ""))[:90],
                    "best_sim": round(best, 4),
                    "nearest_in_other_doc": other_stmts[j].function_phrase[:130],
                    "nearest_statement_id": other_stmts[j].statement_id,
                    "other_doc": other_doc,
                })

        per_pair.append({
            "pair": f"{a} × {b}",
            "mechanism": mech.get(a),
            "n_present_a": len(present_a),
            "n_present_b": len(present_b),
            "n_shared": len(present_a & present_b),
            "n_unmatched": len(present_a ^ present_b),
            **{k: pair_counts.get(k, 0)
               for k in ("clustering", "borderline", "absent_or_extraction")},
        })

    total = sum(buckets.values())
    return {
        "n_pairs": len(pairs),
        "same_mechanism_only": same_mechanism_only,
        "high_sim": HIGH_SIM,
        "low_sim": LOW_SIM,
        "n_unmatched_dimensions": total,
        "buckets": dict(buckets),
        "bucket_fractions": {
            k: round(v / total, 4) for k, v in buckets.items()
        } if total else {},
        "per_pair": per_pair,
        "cases": cases,
    }


def render(diag: dict, n_examples: int = 14, seed: int = 0) -> str:
    b = diag["buckets"]
    f = diag["bucket_fractions"]
    total = diag["n_unmatched_dimensions"]

    lines = [
        "# Where are the missing matches?",
        "",
        f"{diag['n_pairs']} "
        f"{'same-mechanism' if diag['same_mechanism_only'] else 'mixed'} pairs · "
        f"{total} dimensions present in one document but not the other.",
        "",
        "For each, the nearest statement in the OTHER document was located by "
        "function-phrase similarity, to ask whether that document performs the "
        "same institutional work under a different cluster.",
        "",
        "| Diagnosis | Count | Share | Meaning |",
        "|---|---|---|---|",
        f"| **clustering failure** (≥ {diag['high_sim']}) | {b.get('clustering', 0)} | "
        f"{f.get('clustering', 0):.0%} | the other document DOES perform this "
        "function; over-fragmentation hid it |",
        f"| borderline ({diag['low_sim']}–{diag['high_sim']}) | {b.get('borderline', 0)} | "
        f"{f.get('borderline', 0):.0%} | needs human adjudication |",
        f"| absent or extraction miss (< {diag['low_sim']}) | "
        f"{b.get('absent_or_extraction', 0)} | {f.get('absent_or_extraction', 0):.0%} | "
        "either genuine institutional absence (a real signal) or a coder miss |",
        "",
        "## Per-pair breakdown",
        "",
        "| Pair | dims A | dims B | shared | clustering | borderline | absent/extract |",
        "|---|---|---|---|---|---|---|",
    ]
    for p in sorted(diag["per_pair"], key=lambda x: -x["n_shared"]):
        lines.append(
            f"| {p['pair'][:52]} | {p['n_present_a']} | {p['n_present_b']} | "
            f"{p['n_shared']} | {p['clustering']} | {p['borderline']} | "
            f"{p['absent_or_extraction']} |"
        )
    lines.append("")

    for bucket, title, note in (
        ("clustering", "Clustering failures — same function, different cluster",
         "These are pure engineering loss. Fixing them needs no domain knowledge."),
        ("borderline", "Borderline — needs adjudication", ""),
        ("absent_or_extraction", "Absent or extraction miss — READ THE TEXT",
         "Automatic methods cannot separate genuine absence from a coder miss. "
         "Inspect these against the other document's raw text."),
    ):
        sample = [c for c in diag["cases"] if c["bucket"] == bucket]
        if not sample:
            continue
        random.Random(seed).shuffle(sample)
        lines += [f"## {title}", ""]
        if note:
            lines += [note, ""]
        lines += [
            "| Dimension (in one doc) | Nearest function in the other doc | Sim |",
            "|---|---|---|",
        ]
        for c in sample[:n_examples]:
            d = str(c["dimension_label"]).replace("|", "\\|")
            n = str(c["nearest_in_other_doc"]).replace("|", "\\|")
            lines.append(f"| {d} | {n} | {c['best_sim']:.2f} |")
        lines.append("")

    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Localise where dimension matches are lost.")
    p.add_argument("--result", type=Path, required=True)
    p.add_argument("--statements", type=Path, required=True)
    p.add_argument("--max-pairs", type=int, default=20)
    p.add_argument("--all-pairs", action="store_true",
                   help="include cross-mechanism pairs too")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)-7s %(message)s")

    result, statements = load(args.result, args.statements)
    embedder = Embedder(cache=Cache(CACHE_PATH))
    diag = diagnose(
        result, statements, embedder,
        max_pairs=args.max_pairs, seed=args.seed,
        same_mechanism_only=not args.all_pairs,
    )
    text = render(diag, seed=args.seed)
    print("\n" + text)

    if args.out:
        args.out.write_text(text)
        args.out.with_suffix(".json").write_text(json.dumps(diag, indent=2))
        logger.info("Wrote %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

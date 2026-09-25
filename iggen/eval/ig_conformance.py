#!/usr/bin/env python3
# iggen/eval/ig_conformance.py — is this a valid IG 2.0 representation at all?
#
# WHY THIS EXISTS. Comparing extraction defect rates between two corpora showed
# they were nearly identical (no-Deontic 10.0% vs 11.4%, no-Object 52.5% vs
# 53.4%, mean-Deontic-length 4.2 words in both). That was mis-read as
# reassurance. It is not: identical defect rates across domains mean the coder
# is CONSISTENT, not that it is CORRECT. The annotation pilot already measured
# Aim at F1 0.32 and Object at 0.42, so consistency here is consistency of a
# partly-broken representation.
#
# So this checks the codings against the IG 2.0 specification itself
# (Frantz, Siddiki & Rizo 2022, as encoded in maldca/core/ig_grammar.py),
# not against another run. Cross-corpus agreement cannot establish
# correctness; conformance to the grammar can falsify it.
#
# The checks are ordered by objectivity. The first four are decidable with no
# judgment at all, and a failure on any of them is a hard violation of the
# coding scheme:
#
#   1. VERBATIM      IG 2.0 requires component values to be exact spans of the
#                    source. If the coder paraphrases, the representation is
#                    unsound at the foundation and every span-based downstream
#                    stage inherits the error.
#   2. NECESSARY     regulative needs A, D, I; constitutive needs E, F.
#                    A statement missing one is not that statement type.
#   3. DEONTIC FORM  D is an OPERATOR (shall / may / must not), not a clause.
#                    A D field holding half a sentence has not been extracted,
#                    only located.
#   4. DISJOINT      one source span should not be filed under two components.
#
#   5-6. AIM-IS-VERBAL and ATTRIBUTE-IS-ACTOR are heuristics, reported
#        separately and never mixed into the hard-violation rate.

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

logger = logging.getLogger(__name__)

# The rules themselves live in core/ig_rules.py, shared with the coder's
# conformance gate: the rule enforced at extraction time and the rule
# measured afterwards must be the same rule, or the audit is meaningless.
from iggen.core.ig_rules import (  # noqa: E402
    DEONTIC_OPERATORS,
    MAX_DEONTIC_WORDS,
    check_statement,
    deontic_is_operator,
    is_verbatim,
    norm,
    repair_statement,
)


def audit(records: Sequence[tuple[dict, str]], tag: str) -> dict:
    checked = [check_statement(s, src) for s, src in records]
    inst = [c for c in checked
            if c["statement_type"] in ("regulative", "constitutive", "hybrid")]
    n = len(inst) or 1

    def pct(key):
        return sum(1 for c in inst if c[key]) / n

    res = {
        "tag": tag,
        "n_statements": len(checked),
        "n_institutional": len(inst),
        "hard_violation_rate": round(pct("hard_violation"), 4),
        "non_verbatim": round(pct("non_verbatim"), 4),
        "missing_necessary": round(pct("missing_necessary"), 4),
        "deontic_malformed": round(pct("deontic_malformed"), 4),
        "duplicate_spans": round(pct("duplicate_spans"), 4),
        "aim_non_verbal": round(1 - pct("aim_verbal"), 4),
        "actor_abstract": round(pct("actor_abstract"), 4),
        "top_issues": Counter(
            i.split(":")[0].split(" (")[0]
            for c in inst for i in c["issues"]
        ).most_common(6),
    }
    return res


def render(results: Sequence[dict]) -> str:
    lines = [
        "# IG 2.0 conformance",
        "",
        "Checked against the specification, not against another run. "
        "Cross-corpus agreement on defect rates shows the coder is consistent; "
        "only conformance to the grammar can show it is correct.",
        "",
        "Checks 1–4 are decidable with no judgment; a failure is a hard "
        "violation of the coding scheme. Checks 5–6 are heuristics and are "
        "excluded from the violation rate.",
        "",
        "| Check | " + " | ".join(r["tag"] for r in results) + " |",
        "|---" * (len(results) + 1) + "|",
    ]
    rows = [
        ("**hard violation (any of 1–4)**", "hard_violation_rate"),
        ("1. non-verbatim span", "non_verbatim"),
        ("2. missing necessary component", "missing_necessary"),
        ("3. deontic not an operator", "deontic_malformed"),
        ("4. duplicate spans across slots", "duplicate_spans"),
        ("_5. aim not verb-initial (heuristic)_", "aim_non_verbal"),
        ("_6. actor is a process/instrument (heuristic)_", "actor_abstract"),
    ]
    for label, key in rows:
        cells = " | ".join(f"{r[key]:.1%}" for r in results)
        lines.append(f"| {label} | {cells} |")
    lines.append("")
    for r in results:
        lines.append(f"- **{r['tag']}**: {r['n_institutional']} institutional "
                     f"of {r['n_statements']} statements. "
                     f"Most common: {r['top_issues']}")
    lines.append("")
    return "\n".join(lines)


# ── loaders ──────────────────────────────────────────────────────────────────

def from_statements_json(path: Path) -> list[tuple[dict, str]]:
    out = []
    for s in json.loads(Path(path).read_text()):
        out.append(({"statement_type": s.get("statement_type"),
                     "components": s.get("components")},
                    s.get("source_text") or ""))
    return out


def from_cache(db: Path, limit: int = 100000) -> list[tuple[dict, str]]:
    import sqlite3
    conn = sqlite3.connect(str(db))
    out = []
    for (payload,) in conn.execute(
            "select payload from codings order by rowid desc limit ?", (limit,)):
        d = json.loads(payload)
        src = d.get("source_text") or ""
        for s in d.get("statements", []):
            out.append((s, src))
    return out


def from_corpus_cache(corpus_dir: Path, cache_db: Path,
                      skip: Sequence[str] = ()) -> list[tuple[dict, str]]:
    """
    Pair cached codings with the provision text they came from.

    The cache stores only the model's output, not the clause it was given, so
    the verbatim check has nothing to compare against. But cache keys are
    content-addressed on the clause text, so re-segmenting the corpus
    regenerates exactly the keys that were written and recovers the pairing.
    """
    from iggen.agents.ingest import ingest
    from iggen.agents.segment import segment
    from iggen.config import CODER_PROMPT_VERSION
    from iggen.core.cache import Cache

    cache = Cache(cache_db)
    out: list[tuple[dict, str]] = []
    for f in sorted(Path(corpus_dir).glob("*.txt")):
        if f.stem in set(skip):
            continue
        doc_id, text = ingest(f)
        for prov in segment(text, doc_id):
            for model in ("qwen3:14b",):
                key = Cache.coding_key(CODER_PROMPT_VERSION, model, prov.text)
                coding = cache.get_coding(key)
                if coding:
                    for s in coding.get("statements", []):
                        out.append((s, prov.text))
                    break
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Check IG 2.0 conformance.")
    p.add_argument("--statements", type=Path, nargs="*", default=[],
                   help="*_statements.json files")
    p.add_argument("--cache", type=Path, default=None,
                   help="iggen cache db, paired with --corpus for provision text")
    p.add_argument("--corpus", type=Path, default=None,
                   help="corpus text dir, re-segmented to recover provision text")
    p.add_argument("--skip", nargs="*", default=[])
    p.add_argument("--tags", nargs="*", default=[])
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)-7s %(message)s")

    results = []
    for i, path in enumerate(args.statements):
        tag = args.tags[i] if i < len(args.tags) else path.stem
        results.append(audit(from_statements_json(path), tag))
    if args.cache:
        tag = (args.tags[len(args.statements)]
               if len(args.tags) > len(args.statements) else "cache")
        recs = (from_corpus_cache(args.corpus, args.cache, args.skip)
                if args.corpus else from_cache(args.cache))
        results.append(audit(recs, tag))

    if not results:
        print("nothing to audit")
        return 2

    text = render(results)
    print("\n" + text)
    if args.out:
        Path(args.out).write_text(text)
        Path(args.out).with_suffix(".json").write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

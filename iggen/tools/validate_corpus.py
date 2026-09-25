#!/usr/bin/env python3
# iggen/tools/validate_corpus.py — quality gate for an acquired corpus.
#
# The fetcher's statute check validates STRUCTURE (does this look like
# legislation?). Spot-checking the data-protection corpus showed that is not
# enough, and caught two documents that passed it while being unusable:
#
#   kr_pipa   the Enforcement DECREE of the act, not the act itself -- correct
#             in form, wrong instrument. Structure checks cannot see this.
#   za_popia  a bilingual government gazette whose PDF extraction lost word
#             boundaries: "2.ThepurposeofthisActisto-". Structurally perfect,
#             semantically destroyed, and it would wreck IG coding silently.
#
# So this adds the two checks structure cannot provide:
#
#   TOKEN INTEGRITY  are there spaces between the words? A collapsed-whitespace
#                    PDF passes every structural test and then produces
#                    garbage spans downstream.
#   IDENTITY         is this the instrument we asked for? Checked against an
#                    `expect` phrase in the registry. Cheap, and the only thing
#                    that distinguishes an act from its own enforcement decree.
#
# Documents that fail are reported, never silently dropped: the decision to
# exclude a jurisdiction from a comparative study belongs to the researcher.

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# Mean token length in running legal prose sits around 5-6 characters. Much
# above that means whitespace was lost in extraction.
MAX_MEAN_TOKEN_LEN = 9.0
# Fraction of tokens longer than 25 characters — near-zero in real text.
MAX_LONG_TOKEN_FRAC = 0.02
# A document should be mostly prose, not tables of numbers.
MIN_ALPHA_FRAC = 0.55


def token_integrity(text: str) -> tuple[bool, dict]:
    tokens = text.split()
    if not tokens:
        return False, {"reason": "no tokens"}
    lengths = [len(t) for t in tokens]
    mean_len = sum(lengths) / len(lengths)
    long_frac = sum(1 for n in lengths if n > 25) / len(lengths)
    alpha = sum(1 for c in text if c.isalpha() or c.isspace()) / max(len(text), 1)
    stats = {
        "n_tokens": len(tokens),
        "mean_token_len": round(mean_len, 2),
        "long_token_frac": round(long_frac, 4),
        "alpha_frac": round(alpha, 3),
    }
    ok = (mean_len <= MAX_MEAN_TOKEN_LEN
          and long_frac <= MAX_LONG_TOKEN_FRAC
          and alpha >= MIN_ALPHA_FRAC)
    if not ok:
        reasons = []
        if mean_len > MAX_MEAN_TOKEN_LEN:
            reasons.append(f"mean token length {mean_len:.1f} > {MAX_MEAN_TOKEN_LEN} "
                           "— word boundaries lost in extraction")
        if long_frac > MAX_LONG_TOKEN_FRAC:
            reasons.append(f"{long_frac:.1%} of tokens exceed 25 chars")
        if alpha < MIN_ALPHA_FRAC:
            reasons.append(f"only {alpha:.0%} alphabetic/whitespace")
        stats["reason"] = "; ".join(reasons)
    return ok, stats


def identity(text: str, expect: list[str], reject: list[str]) -> tuple[bool, str]:
    """Does this look like the instrument we asked for, and not a near neighbour?"""
    head = text[:20000]
    for pat in reject:
        hits = len(re.findall(pat, head, re.IGNORECASE))
        if hits >= 3:
            return False, f"matches reject pattern {pat!r} ({hits}x) — likely the wrong instrument"
    if not expect:
        return True, "no expect pattern configured"
    for pat in expect:
        if re.search(pat, head, re.IGNORECASE):
            return True, f"matched {pat!r}"
    return False, f"none of the expected phrases found: {expect}"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Validate an acquired statutory corpus.")
    p.add_argument("--registry", type=Path, required=True)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    reg = json.loads(args.registry.read_text())
    by = {j["id"]: j for j in reg["jurisdictions"]}
    text_dir = args.corpus / "text"

    rows = []
    for f in sorted(text_dir.glob("*.txt")):
        jid = f.stem
        j = by.get(jid, {})
        text = f.read_text(errors="replace")
        tok_ok, stats = token_integrity(text)
        id_ok, id_note = identity(text, j.get("expect", []), j.get("reject", []))
        rows.append({
            "id": jid, "name": j.get("name", "?"),
            "adequacy": j.get("adequacy"),
            "is_reference": j.get("is_reference", False),
            "chars": len(text), **stats,
            "token_integrity": tok_ok,
            "identity_ok": id_ok, "identity_note": id_note,
            "usable": tok_ok and id_ok,
        })

    usable = [r for r in rows if r["usable"]]
    failed = [r for r in rows if not r["usable"]]

    print(f"{'id':<18}{'chars':>9}{'tok/len':>9}{'long%':>7}  {'tok':<5}{'id':<5}verdict")
    for r in sorted(rows, key=lambda x: (x["usable"], x["id"])):
        print(f"{r['id']:<18}{r['chars']:>9,}{r['mean_token_len']:>9.1f}"
              f"{r['long_token_frac']*100:>6.1f}%  "
              f"{'ok' if r['token_integrity'] else 'FAIL':<5}"
              f"{'ok' if r['identity_ok'] else 'FAIL':<5}"
              f"{'usable' if r['usable'] else 'UNUSABLE'}")

    if failed:
        print("\nFAILURES:")
        for r in failed:
            why = r.get("reason") or ""
            if not r["identity_ok"]:
                why = (why + "; " if why else "") + r["identity_note"]
            print(f"  {r['id']:<18} {why}")

    ad = sum(1 for r in usable if r["adequacy"] == 1)
    na = sum(1 for r in usable if r["adequacy"] == 0)
    ref = any(r["is_reference"] for r in usable)
    print(f"\n{len(usable)}/{len(rows)} usable — "
          f"{ad} adequate, {na} not-adequate, reference {'present' if ref else 'MISSING'}")

    if args.out:
        args.out.write_text(json.dumps(
            {"usable": usable, "failed": failed}, indent=2, ensure_ascii=False))
        print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

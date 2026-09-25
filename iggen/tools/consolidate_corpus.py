#!/usr/bin/env python3
# iggen/tools/consolidate_corpus.py — build a corpus manifest from DISK state.
#
# The fetcher writes a manifest describing only the run that produced it, so a
# targeted retry of a few jurisdictions overwrites the record of everything
# fetched earlier. That is how a document already sitting on disk (Turkey)
# came to be reported as a gap. This scans what is actually present, joins it
# to the registry for labels, and writes the manifest the pipeline should use.
#
#   python -m iggen.tools.consolidate_corpus \
#       --registry iggen/data/dp_registry.json --corpus /var/tmp/maldca/dp_corpus

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Rebuild a corpus manifest from disk.")
    p.add_argument("--registry", type=Path, required=True)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--min-chars", type=int, default=4000)
    args = p.parse_args(argv)

    reg = json.loads(args.registry.read_text())
    by = {j["id"]: j for j in reg["jurisdictions"]}
    text_dir = args.corpus / "text"

    have, missing, too_small = [], [], []
    for jid, j in by.items():
        f = text_dir / f"{jid}.txt"
        entry = {"id": jid, "name": j["name"], "adequacy": j.get("adequacy"),
                 "is_reference": j.get("is_reference", False)}
        if not f.exists() or f.stat().st_size == 0:
            missing.append({**entry, "urls": j.get("urls", [])[:2]})
        elif f.stat().st_size < args.min_chars:
            too_small.append({**entry, "chars": f.stat().st_size})
        else:
            have.append({**entry, "chars": f.stat().st_size, "path": str(f)})

    # Any file dropped in manually that the registry does not know about.
    known = set(by)
    extra = [f.stem for f in text_dir.glob("*.txt") if f.stem not in known]

    have.sort(key=lambda x: (not x["is_reference"], -(x["adequacy"] or 0), x["id"]))
    manifest = {
        "reference": reg["_about"]["reference"],
        "label": reg["_about"]["label"],
        "label_source": reg["_about"]["label_source"],
        "n_documents": len(have),
        "n_missing": len(missing),
        "documents": have,
        "missing": missing,
        "too_small": too_small,
        "unregistered_files": extra,
    }
    out = args.corpus / "corpus_manifest.json"
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))

    adequate = [d for d in have if d["adequacy"] == 1]
    not_adequate = [d for d in have if d["adequacy"] == 0]
    reference = [d for d in have if d["is_reference"]]
    total_chars = sum(d["chars"] for d in have)

    print(f"CORPUS ON DISK: {len(have)} documents, {total_chars:,} chars")
    print(f"  reference      : {reference[0]['name'] if reference else 'MISSING'}")
    print(f"  adequate   (1) : {len(adequate):>2}  {[d['id'] for d in adequate]}")
    print(f"  not-adequate(0): {len(not_adequate):>2}  {[d['id'] for d in not_adequate]}")
    if too_small:
        print(f"  suspiciously small: {[(d['id'], d['chars']) for d in too_small]}")
    if extra:
        print(f"  unregistered files : {extra}")

    print(f"\nMISSING ({len(missing)}) — drop text into {text_dir}/<id>.txt:")
    for m in sorted(missing, key=lambda x: (x["adequacy"] is None, -(x["adequacy"] or 0))):
        tag = "REFERENCE" if m["is_reference"] else f"adequacy={m['adequacy']}"
        print(f"  {m['id']:<18} {tag:<13} {m['name']}")

    n_labelled = len(adequate) + len(not_adequate)
    print(f"\n{n_labelled} labelled documents "
          f"({len(adequate)} adequate / {len(not_adequate)} not) + "
          f"{'reference' if reference else 'NO REFERENCE'}")
    if n_labelled < 15:
        print("  NOTE: below the ~15-document floor where cluster "
              "discriminativeness becomes meaningful. Runnable as a pilot; "
              "expect wide confidence intervals.")
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

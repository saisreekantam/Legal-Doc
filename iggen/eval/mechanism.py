# iggen/eval/mechanism.py — does induced convergence separate mechanism types?
#
# The external validity check. Paper 1 established that mechanism type
# (administrative panel vs. judicial referral) is the single structural divide
# in the NDRP corpus, with MALDCA's hand-built MDCS reaching AUC 0.994 and
# every embedding baseline falling below 0.650.
#
# The question here is whether a pipeline that was never told what a panel is
# -- one that induced its own comparison dimensions -- reproduces that
# separation. Outputs are formatted to drop directly into paper 2's baselines
# table.
#
# Both quantities are reported, because they answer different questions:
#   convergence  same-mechanism pairs should outscore cross-mechanism pairs
#   conformity   admin documents should conform to the UDRP; judicial ones
#                should not -- and this is where MALDCA's +0.521
#                judicial x judicial error lives

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

logger = logging.getLogger(__name__)

# Mechanism labels from paper1_findings.md / paper2_findings.md §7. Keys are
# matched case-insensitively as substrings of the doc_id, so filenames like
# "southafrica_zadna_adr_ocr" resolve without an exact-name table.
MECHANISM_BY_KEY: dict[str, str] = {
    # administrative panel (UDRP-model)
    "udrp": "admin", "wipo": "admin",
    "audrp": "admin", "australia": "admin",
    "cdrp": "admin", "canada": "admin",
    "estonia": "admin", "eerdr": "admin",
    "hongkong": "admin", "hkdrp": "admin",
    "iceland": "admin", "isdrp": "admin",
    "india": "admin", "indrp": "admin",
    "ireland": "admin",
    "isleoeman": "admin", "isleofman": "admin", "iomdrp": "admin",
    "italy": "admin", "itdrp": "admin",
    "malaysia": "admin", "mydrp": "admin",
    "netherlands": "admin", "_nl_": "admin", "sidn": "admin",
    "saudi": "admin", "sdrp": "admin",
    "serbia": "admin", "pravilnik": "admin",
    "slovenia": "admin", "sidrp": "admin",
    "southafrica": "admin", "zadna": "admin",
    "switzerland": "admin", "chdrp": "admin",
    "taiwan": "admin",
    "turkey": "admin", "iaaucm": "admin",
    "uae": "admin", "aedrp": "admin",
    "usa": "admin", "usdrp": "admin",
    "drs": "admin",                      # UK Nominet DRS
    # judicial / non-panel
    "dominica": "judicial", "dmdrp": "judicial",
    "kazakhstan": "judicial", "kzdrp": "judicial",
    "kuwait": "judicial",
    "vietnam": "judicial", "vndrp": "judicial",
    # arbitration court (neither pure admin panel nor ordinary court)
    "poland": "arbitration", "pldrp": "arbitration",
}


def mechanism_of(doc_id: str) -> Optional[str]:
    """Resolve a document id to its mechanism label, or None if unknown."""
    key = doc_id.lower()
    hits = {m for k, m in MECHANISM_BY_KEY.items() if k in key}
    if len(hits) == 1:
        return hits.pop()
    if hits:
        logger.warning("Ambiguous mechanism for %s: %s", doc_id, sorted(hits))
    return None


def auc(scores: Sequence[float], labels: Sequence[int]) -> Optional[float]:
    """ROC-AUC; None if only one class is present."""
    if len(set(labels)) < 2:
        return None
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(list(labels), list(scores)))


def evaluate(result: dict, positive: str = "same_mechanism") -> dict:
    """
    Score the pipeline's pairs against known mechanism labels.

    Positive class = same-mechanism pairs, matching paper 2's convention.
    """
    doc_ids = result.get("doc_ids", [])
    mech = {d: mechanism_of(d) for d in doc_ids}
    unknown = [d for d, m in mech.items() if m is None]

    groups: dict[str, list[float]] = {}
    scores: list[float] = []
    labels: list[int] = []
    rows = []

    for p in result.get("pairs", []):
        ma, mb = mech.get(p["doc_a"]), mech.get(p["doc_b"])
        if ma is None or mb is None:
            continue
        if ma == mb:
            group = f"{ma}-{ma}"
            label = 1
        else:
            group = "-".join(sorted([ma, mb]))
            label = 0
        groups.setdefault(group, []).append(p["convergence"])
        scores.append(p["convergence"])
        labels.append(label)
        rows.append({
            "doc_a": p["doc_a"], "doc_b": p["doc_b"], "group": group,
            "same_mechanism": bool(label), "convergence": p["convergence"],
            "n_shared": p["n_shared"], "n_union": p["n_union"],
        })

    same = [s for s, l in zip(scores, labels) if l == 1]
    cross = [s for s, l in zip(scores, labels) if l == 0]
    mean = lambda xs: (sum(xs) / len(xs)) if xs else 0.0  # noqa: E731

    out = {
        "n_documents": len(doc_ids),
        "unknown_mechanism": unknown,
        "mechanism_counts": {
            m: sum(1 for v in mech.values() if v == m)
            for m in sorted({v for v in mech.values() if v})
        },
        "n_pairs_scored": len(scores),
        "auc_same_mechanism": auc(scores, labels),
        "mean_same_mechanism": round(mean(same), 4),
        "mean_cross_mechanism": round(mean(cross), 4),
        "delta_sep": round(mean(same) - mean(cross), 4),
        "group_means": {g: round(mean(v), 4) for g, v in sorted(groups.items())},
        "group_counts": {g: len(v) for g, v in sorted(groups.items())},
        "pairs": rows,
    }

    conf = result.get("conformity") or []
    if conf:
        by_mech: dict[str, list[float]] = {}
        for c in conf:
            m = mech.get(c["doc"])
            if m:
                by_mech.setdefault(m, []).append(c["conformity"])
        out["conformity_by_mechanism"] = {
            m: round(mean(v), 4) for m, v in sorted(by_mech.items())
        }
        out["conformity_reference"] = result.get("reference_id")
        c_scores = [c["conformity"] for c in conf if mech.get(c["doc"])]
        c_labels = [int(mech[c["doc"]] == "admin") for c in conf if mech.get(c["doc"])]
        out["auc_conformity_admin"] = auc(c_scores, c_labels)

    return out


def render(ev: dict) -> str:
    lines = [
        "# Mechanism separation — induced dimensions vs. known mechanism type",
        "",
        f"{ev['n_documents']} documents "
        f"({', '.join(f'{k}: {v}' for k, v in ev['mechanism_counts'].items())}), "
        f"{ev['n_pairs_scored']} labelled pairs.",
        "",
    ]
    if ev["unknown_mechanism"]:
        lines += [f"_Unlabelled documents (excluded): {', '.join(ev['unknown_mechanism'])}_", ""]

    a = ev["auc_same_mechanism"]
    lines += [
        "## Convergence (symmetric, reference-free)",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| AUC (same-mechanism detection) | **{a:.3f}** |" if a is not None
        else "| AUC | n/a (one class) |",
        f"| mean same-mechanism | {ev['mean_same_mechanism']:.3f} |",
        f"| mean cross-mechanism | {ev['mean_cross_mechanism']:.3f} |",
        f"| Δsep | **{ev['delta_sep']:+.3f}** |",
        "",
        "### Group means",
        "",
        "| Group | n | Mean convergence |",
        "|---|---|---|",
    ]
    for g, m in ev["group_means"].items():
        lines.append(f"| {g} | {ev['group_counts'][g]} | {m:.3f} |")
    lines.append("")

    if "conformity_by_mechanism" in ev:
        lines += [
            f"## Conformity to `{ev.get('conformity_reference')}` (asymmetric)",
            "",
            "| Mechanism | Mean conformity |",
            "|---|---|",
        ]
        for m, v in ev["conformity_by_mechanism"].items():
            lines.append(f"| {m} | {v:.3f} |")
        ca = ev.get("auc_conformity_admin")
        if ca is not None:
            lines += ["", f"AUC (admin vs non-admin, by conformity): **{ca:.3f}**"]
        lines.append("")

    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description="Evaluate induced convergence against known mechanism labels."
    )
    p.add_argument("--result", type=Path, required=True)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
    result = json.loads(args.result.read_text())
    ev = evaluate(result)
    text = render(ev)
    print("\n" + text)

    out = args.out or args.result.with_name(
        args.result.name.replace("_result.json", "_mechanism.md")
    )
    out.write_text(text)
    out.with_suffix(".json").write_text(json.dumps(ev, indent=2))
    logger.info("Wrote %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

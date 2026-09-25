#!/usr/bin/env python3
# iggen/probe/ssr.py — does a sentence encoder represent deontic force?
#
# THE CONTROLLED CONTRAST. Both of these change exactly one word:
#
#     shall -> must    meaning PRESERVED   (obligation stays obligation)
#     shall -> may     meaning INVERTED    (obligation becomes permission)
#
# so edit magnitude is held constant and only legal meaning varies. If an
# encoder moves the same cosine distance for both, it does not represent
# deontic force. No appeal to "the paraphrase changed more tokens" can rescue
# it, because nothing else changed.
#
#     SSR = mean Δcos(inverting) / mean Δcos(preserving)
#
# SSR >> 1  the encoder tracks legal meaning
# SSR ~ 1   the encoder is blind to the distinction
# SSR < 1   the encoder moves FURTHER for edits that preserve meaning than for
#           edits that invert it -- actively anti-aligned with the task
#
# Reported per model and per edit type, with a paired bootstrap CI on the
# controlled contrast, because that single comparison carries the claim.

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from iggen.probe.minimal_pairs import MinimalPair, build_corpus_pairs

logger = logging.getLogger(__name__)

DEFAULT_MODELS = [
    "sentence-transformers/LaBSE",
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    "sentence-transformers/all-MiniLM-L6-v2",
]


def load_provisions(corpus: Path, skip: Sequence[str] = (),
                    max_docs: Optional[int] = None) -> list[tuple[str, str]]:
    from iggen.agents.ingest import ingest
    from iggen.agents.segment import segment

    out = []
    files = sorted(f for f in corpus.iterdir()
                   if f.is_file() and f.suffix.lower() in (".txt", ".pdf"))
    if max_docs:
        files = files[:max_docs]
    for f in files:
        doc_id, text = ingest(f)
        if doc_id in set(skip):
            continue
        for p in segment(text, doc_id):
            out.append((p.provision_id, p.text))
    return out


def embed_pairs(pairs: Sequence[MinimalPair], model_name: str) -> np.ndarray:
    """Cosine distance between original and edited, one row per pair."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    originals = [p.original for p in pairs]
    edited = [p.edited for p in pairs]
    a = model.encode(originals, normalize_embeddings=True, show_progress_bar=False,
                     batch_size=32)
    b = model.encode(edited, normalize_embeddings=True, show_progress_bar=False,
                     batch_size=32)
    cos = np.sum(np.asarray(a) * np.asarray(b), axis=1)
    return 1.0 - np.clip(cos, -1.0, 1.0)


def paired_bootstrap(inv: np.ndarray, pres: np.ndarray, n: int = 2000,
                     seed: int = 0) -> tuple[float, float]:
    """CI on the ratio of means, resampling provisions independently."""
    rng = np.random.default_rng(seed)
    ratios = []
    for _ in range(n):
        i = rng.integers(0, len(inv), len(inv))
        j = rng.integers(0, len(pres), len(pres))
        d = pres[j].mean()
        if d > 1e-9:
            ratios.append(inv[i].mean() / d)
    if not ratios:
        return float("nan"), float("nan")
    return float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))


def analyze(pairs: Sequence[MinimalPair], distances: np.ndarray, model: str) -> dict:
    by_type: dict[str, list[float]] = defaultdict(list)
    by_family: dict[str, list[float]] = defaultdict(list)
    for p, d in zip(pairs, distances):
        by_type[p.edit_type].append(float(d))
        by_family[p.family].append(float(d))

    inv = np.array(by_family.get("inverting", []))
    pres = np.array(by_family.get("preserving", []))
    ssr = float(inv.mean() / pres.mean()) if len(inv) and pres.mean() > 1e-9 else float("nan")
    lo, hi = paired_bootstrap(inv, pres) if len(inv) and len(pres) else (float("nan"),) * 2

    # The controlled contrast: matched single-token deontic edits only.
    ci = np.array(by_type.get("deontic_inverting", []))
    cp = np.array(by_type.get("deontic_preserving", []))
    ctrl = float(ci.mean() / cp.mean()) if len(ci) and cp.mean() > 1e-9 else float("nan")
    clo, chi = paired_bootstrap(ci, cp) if len(ci) and len(cp) else (float("nan"),) * 2

    return {
        "model": model,
        "n_pairs": len(pairs),
        "ssr_all": round(ssr, 4),
        "ssr_all_ci": [round(lo, 4), round(hi, 4)],
        "ssr_controlled": round(ctrl, 4),
        "ssr_controlled_ci": [round(clo, 4), round(chi, 4)],
        "n_controlled_inverting": len(ci),
        "n_controlled_preserving": len(cp),
        "mean_distance_by_type": {
            k: round(float(np.mean(v)), 5) for k, v in sorted(by_type.items())
        },
        "n_by_type": {k: len(v) for k, v in sorted(by_type.items())},
    }


def render(results: Sequence[dict]) -> str:
    lines = [
        "# Structural Sensitivity Ratio",
        "",
        "`SSR = mean Δcos(meaning-inverting edits) / mean Δcos(meaning-preserving edits)`",
        "",
        "**The controlled contrast** holds edit magnitude constant: both families "
        "change exactly one word on the deontic operator — `shall→must` preserves "
        "the obligation, `shall→may` turns it into a permission. An encoder that "
        "represents deontic force must move further for the second.",
        "",
        "SSR ≫ 1 tracks legal meaning · SSR ≈ 1 blind to it · "
        "SSR < 1 **anti-aligned**: moves further for edits that change nothing.",
        "",
        "| Model | SSR (controlled) | 95% CI | SSR (all edits) | 95% CI | n |",
        "|---|---|---|---|---|---|",
    ]
    for r in results:
        c, ci = r["ssr_controlled"], r["ssr_controlled_ci"]
        a, ai = r["ssr_all"], r["ssr_all_ci"]
        lines.append(
            f"| `{r['model'].split('/')[-1]}` | **{c:.2f}** | "
            f"[{ci[0]:.2f}, {ci[1]:.2f}] | {a:.2f} | [{ai[0]:.2f}, {ai[1]:.2f}] | "
            f"{r['n_pairs']} |"
        )
    lines.append("")

    lines += ["## Mean cosine distance by edit type", "",
              "| Edit type | family | " +
              " | ".join(r["model"].split("/")[-1][:18] for r in results) + " |",
              "|---|---|" + "---|" * len(results)]
    families = {"deontic_preserving": "preserving", "deontic_inverting": "inverting",
                "negation": "inverting", "actor_swap": "inverting",
                "connective_flip": "inverting", "filler_insert": "preserving",
                "condition_reorder": "preserving"}
    for et in ["deontic_preserving", "deontic_inverting", "negation", "actor_swap",
               "connective_flip", "filler_insert", "condition_reorder"]:
        cells = []
        for r in results:
            v = r["mean_distance_by_type"].get(et)
            n = r["n_by_type"].get(et, 0)
            cells.append(f"{v:.4f} (n={n})" if v is not None else "—")
        lines.append(f"| `{et}` | {families.get(et, '')} | " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Measure Structural Sensitivity Ratio.")
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    p.add_argument("--max-docs", type=int, default=None)
    p.add_argument("--max-pairs", type=int, default=None)
    p.add_argument("--skip", nargs="*", default=[])
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)-7s %(message)s")

    provisions = load_provisions(args.corpus, args.skip, args.max_docs)
    pairs = build_corpus_pairs(provisions, args.max_pairs)
    if not pairs:
        print("no minimal pairs could be built")
        return 2

    by_type: dict[str, int] = defaultdict(int)
    for x in pairs:
        by_type[x.edit_type] += 1
    print(f"{len(provisions)} provisions -> {len(pairs)} minimal pairs")
    for k, v in sorted(by_type.items()):
        print(f"   {k:<22} {v}")
    print()

    results = []
    for m in args.models:
        print(f"embedding with {m} ...")
        d = embed_pairs(pairs, m)
        r = analyze(pairs, d, m)
        results.append(r)
        print(f"   SSR(controlled)={r['ssr_controlled']:.3f}  "
              f"SSR(all)={r['ssr_all']:.3f}")

    text = render(results)
    print("\n" + text)
    if args.out:
        Path(args.out).write_text(text)
        Path(args.out).with_suffix(".json").write_text(json.dumps(
            {"results": results,
             "examples": [vars(x) for x in pairs[:40]]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

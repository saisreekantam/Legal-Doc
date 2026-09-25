# iggen/eval/annotate.py — IG annotation quality: the credibility experiment.
#
# The open reviewer objection is precise:
#
#     "Your 0.812 might simply be an artifact of noisy LLM extraction."
#
# It cannot be answered by completeness statistics. The filter experiment
# (eval/filter_test.py) already showed that structural COMPLETENESS and
# structural CORRECTNESS are different things: statements missing an Object or
# a Deontic carry signal, and removing them monotonically degrades every
# downstream metric. So "52% missing Object" says nothing about whether the
# populated fields are RIGHT.
#
# Answering it needs component-level precision/recall/F1 against human
# annotation. This module provides the whole apparatus:
#
#   sample   stratified sample over document, statement type, deontic
#            presence, object presence, and function frequency -- so the
#            sample cannot be accused of cherry-picking clean examples
#   sheet    a BLIND annotation sheet: provision text only, never the model's
#            coding, so the annotator is not anchored by it
#   score    per-component P/R/F1, with exact and partial match reported
#            separately
#
# The scoring half is agnostic about who produced the gold file, so a
# model-adjudicated first pass and a human pass are scored identically and
# are directly comparable.

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from iggen.core.schema import Statement, normalize_deontic

logger = logging.getLogger(__name__)

# IG 2.0 Core components, in the order they are annotated.
COMPONENTS = ["A", "D", "I", "Bdir", "Bind", "Cac", "Cex", "O"]
COMPONENT_NAMES = {
    "A": "Attributes (actor)",
    "D": "Deontic",
    "I": "Aim (action)",
    "Bdir": "Direct Object",
    "Bind": "Indirect Object",
    "Cac": "Activation Condition",
    "Cex": "Execution Constraint",
    "O": "Or else (consequence)",
}

# Partial match: token-level F1 between gold and predicted spans must reach
# this. Legal spans vary at the edges ("the Complainant" vs "Complainant";
# "shall transfer the domain name" vs "transfer"), and scoring those as
# outright errors would understate a coder that located the right span.
PARTIAL_F1_MIN = 0.5


# ── stratified sampling ──────────────────────────────────────────────────────

# Annotation is PROVISION-level, not statement-level.
#
# A statement id like "estonia_eerdr::24.s7" means "the 7th statement the
# coder extracted from provision 24". A blind annotator cannot know which
# statement that is supposed to be, so asking them to fill in components for
# it is ill-posed whenever a provision contains more than one statement --
# and the mean here is 2.25. Worse, statement-level scoring would silently
# assume the coder found the right NUMBER of statements, which is itself one
# of the things under test.
#
# So the annotator codes every statement they find in a provision, and
# scoring aligns the two sets (see align_statements). That yields component
# P/R/F1 *and* statement-level segmentation quality for free.

def _strata(prov_statements: Sequence[Statement], freq: dict[str, int]) -> tuple:
    """
    Stratification key for a provision, derived from what the coder found in
    it. Deliberately includes the two defect axes from the audit (deontic
    presence, object presence) so the sample contains suspect provisions in
    proportion, not just the well-formed ones.
    """
    types = {s.statement_type for s in prov_statements}
    any_deontic = any(s.deontic != "none" for s in prov_statements)
    any_object = any(
        (s.components or {}).get("Bdir") or (s.components or {}).get("P")
        for s in prov_statements
    )
    any_frequent = any(freq.get(s.function_phrase, 0) > 1 for s in prov_statements)
    n = len(prov_statements)
    return (
        "constitutive" if "constitutive" in types else "regulative",
        any_deontic,
        any_object,
        "frequent" if any_frequent else "rare",
        "single" if n == 1 else "multi",
    )


def group_by_provision(statements: Sequence[Statement]) -> dict[str, list[Statement]]:
    out: dict[str, list[Statement]] = defaultdict(list)
    for s in statements:
        if s.is_institutional:
            out[s.provision_id].append(s)
    return dict(out)


def sample(
    statements: Sequence[Statement],
    n: int = 60,
    seed: int = 17,
    per_doc_cap: Optional[int] = None,
    max_chars: Optional[int] = 1600,
) -> list[tuple[str, list[Statement]]]:
    """
    Proportional stratified sample of PROVISIONS.

    Returns [(provision_id, statements the coder extracted from it)].
    `max_chars` drops the handful of very long provisions that escaped
    segmentation (1.1% of the corpus, up to 6.6k chars); they are a separate,
    known defect and would dominate an annotator's time without informing
    component quality.
    """
    by_prov = group_by_provision(statements)
    if not by_prov:
        return []

    freq = Counter(s.function_phrase for s in statements if s.is_institutional)
    items = [
        (pid, sts) for pid, sts in by_prov.items()
        if not max_chars or len((sts[0].source_text or "")) <= max_chars
    ]

    buckets: dict[tuple, list[tuple[str, list[Statement]]]] = defaultdict(list)
    for pid, sts in items:
        buckets[_strata(sts, freq)].append((pid, sts))

    rng = random.Random(seed)
    total = len(items)
    chosen: list[tuple[str, list[Statement]]] = []
    for _key, members in sorted(buckets.items(), key=lambda kv: -len(kv[1])):
        take = max(1, round(len(members) / total * n))
        rng.shuffle(members)
        chosen.extend(members[:take])

    rng.shuffle(chosen)

    if per_doc_cap:
        seen: Counter = Counter()
        capped = []
        for pid, sts in chosen:
            doc = sts[0].doc_id
            if seen[doc] < per_doc_cap:
                capped.append((pid, sts))
                seen[doc] += 1
        chosen = capped

    return chosen[:n]


# ── blind annotation sheet ───────────────────────────────────────────────────

def write_sheet(sampled: Sequence[tuple[str, list[Statement]]], out: Path) -> Path:
    """
    Emit a BLIND annotation sheet: provision text only.

    The model's coding -- including how many statements it found -- is
    deliberately withheld. An annotator shown the prediction first anchors on
    it, and the resulting agreement number would be meaningless.
    """
    lines = [
        "# IG 2.0 annotation sheet (BLIND)",
        "",
        f"{len(sampled)} provisions, stratified over document, statement type, "
        "deontic presence, object presence, function frequency, and whether the "
        "provision holds one statement or several.",
        "",
        "For each provision, list **every** institutional statement it contains. "
        "The number of statements is part of what is being measured, so do not "
        "assume one per provision.",
        "",
        "Fill in the components you judge present; leave a field blank if the "
        "component is absent — blank is a real answer and is scored. Quote spans "
        "**verbatim** from the provision.",
        "",
        "`type` is one of: regulative / constitutive / hybrid / non_institutional.",
        "Components: "
        + ", ".join(f"`{c}` {COMPONENT_NAMES[c]}" for c in COMPONENTS) + ".",
        "",
        "Do not consult the model's output while annotating.",
        "",
        "---",
        "",
    ]
    for i, (pid, sts) in enumerate(sampled, start=1):
        lines += [
            f"## {i}. `{pid}`",
            "",
            f"_{sts[0].doc_id}_",
            "",
            "> " + " ".join((sts[0].source_text or "").split())[:1800],
            "",
            "```yaml",
            f"provision_id: {pid}",
            "statements:",
            "  - type: ",
        ]
        lines += [f"    {c}: " for c in COMPONENTS]
        lines += ["  # add further '- type:' blocks for more statements",
                  "```", "", "---", ""]

    out.write_text("\n".join(lines))

    jsonl = out.with_suffix(".jsonl")
    with jsonl.open("w") as fh:
        for pid, sts in sampled:
            fh.write(json.dumps({
                "provision_id": pid,
                "doc_id": sts[0].doc_id,
                "source_text": sts[0].source_text,
                "n_predicted": len(sts),
            }) + "\n")
    logger.info("Wrote %s and %s", out, jsonl)
    return out


# ── matching ─────────────────────────────────────────────────────────────────

def _norm(text: Optional[str]) -> str:
    if not text:
        return ""
    keep = "".join(ch.lower() if (ch.isalnum() or ch.isspace()) else " " for ch in str(text))
    return " ".join(keep.split())


def _tokens(text: Optional[str]) -> list[str]:
    return _norm(text).split()


def token_f1(a: Optional[str], b: Optional[str]) -> float:
    ta, tb = Counter(_tokens(a)), Counter(_tokens(b))
    if not ta or not tb:
        return 0.0
    overlap = sum((ta & tb).values())
    if overlap == 0:
        return 0.0
    p = overlap / sum(ta.values())
    r = overlap / sum(tb.values())
    return 2 * p * r / (p + r)


def match(component: str, gold: Optional[str], pred: Optional[str]) -> tuple[bool, bool]:
    """
    Return (exact, partial) for one component.

    The Deontic is compared on NORMALIZED FORCE rather than surface string:
    "shall" and "must" are the same institutional operator, and "shall not"
    is a different one. Surface-string scoring would both over-penalise the
    first case and under-penalise the second, which is the distinction the
    whole pipeline turns on.
    """
    g, p = _norm(gold), _norm(pred)
    if not g and not p:
        return True, True          # agreed absence
    if not g or not p:
        return False, False

    if component == "D":
        same = normalize_deontic(gold) == normalize_deontic(pred)
        return same, same

    if g == p:
        return True, True
    partial = token_f1(gold, pred) >= PARTIAL_F1_MIN or g in p or p in g
    return False, partial


# ── scoring ──────────────────────────────────────────────────────────────────

def _affinity(gold_stmt: dict, pred: Statement, components: Sequence[str]) -> float:
    """Overlap between a gold and a predicted statement, for alignment."""
    gc = gold_stmt.get("components", gold_stmt)
    pc = pred.components or {}
    # Aim and objects identify a statement; context and consequence vary more.
    weights = {"I": 3.0, "Bdir": 2.0, "A": 2.0, "D": 1.0,
               "Bind": 0.5, "Cac": 0.5, "Cex": 0.5, "O": 0.5}
    total = 0.0
    for c in components:
        gv, pv = gc.get(c), pc.get(c)
        if not _norm(gv) or not _norm(pv):
            continue
        sim = 1.0 if (c == "D" and normalize_deontic(gv) == normalize_deontic(pv)) \
            else token_f1(gv, pv)
        total += weights.get(c, 1.0) * sim
    return total


def align_statements(
    gold_stmts: Sequence[dict], pred_stmts: Sequence[Statement],
    components: Sequence[str],
) -> tuple[list[tuple[dict, Statement]], list[dict], list[Statement]]:
    """
    Greedily align gold statements to predicted ones within a provision.

    Highest-affinity pairs are bound first; leftovers on either side are
    reported as unmatched, which is how statement-level over- and
    under-segmentation enters the score rather than being hidden.
    """
    pairs: list[tuple[float, int, int]] = []
    for gi, g in enumerate(gold_stmts):
        for pi, p in enumerate(pred_stmts):
            pairs.append((_affinity(g, p, components), gi, pi))
    pairs.sort(key=lambda t: -t[0])

    used_g: set[int] = set()
    used_p: set[int] = set()
    matched: list[tuple[dict, Statement]] = []
    for aff, gi, pi in pairs:
        if aff <= 0 or gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        matched.append((gold_stmts[gi], pred_stmts[pi]))

    unmatched_g = [g for i, g in enumerate(gold_stmts) if i not in used_g]
    unmatched_p = [p for i, p in enumerate(pred_stmts) if i not in used_p]
    return matched, unmatched_g, unmatched_p


def score(
    gold: dict[str, dict],
    predicted_by_provision: dict[str, list[Statement]],
    components: Sequence[str] = COMPONENTS,
) -> dict:
    """
    Component-level precision / recall / F1, over provision-aligned statements.

    Per component:
      TP  both populated and matching
      FP  model populated it, gold did not -- or populated it wrongly
      FN  gold populated it, model did not -- or populated it wrongly
      TN  both agree it is absent (reported, not scored into P/R)

    A mismatch counts as BOTH a false positive and a false negative: the model
    asserted a span that is not the gold one, and missed the one that is.

    Statements the coder invented (unmatched predictions) contribute FPs for
    every component they populate; statements it missed (unmatched gold)
    contribute FNs. Segmentation error therefore shows up in the component
    scores instead of being silently excluded.
    """
    stats = {c: Counter() for c in components}
    type_correct = type_total = 0
    n = 0
    n_gold_stmts = n_pred_stmts = n_matched = 0

    for pid, g_entry in gold.items():
        preds = predicted_by_provision.get(pid)
        if preds is None:
            continue
        n += 1
        gold_stmts = g_entry.get("statements") or [g_entry]
        n_gold_stmts += len(gold_stmts)
        n_pred_stmts += len(preds)

        matched, unmatched_g, unmatched_p = align_statements(gold_stmts, preds, components)
        n_matched += len(matched)

        for g, pred in matched:
            gt = (g.get("type") or g.get("statement_type") or "").strip().lower()
            if gt:
                type_total += 1
                type_correct += int(gt == pred.statement_type)

            gc = g.get("components", g)
            pc = pred.components or {}
            for c in components:
                gv, pv = gc.get(c), pc.get(c)
                exact, partial = match(c, gv, pv)
                has_g, has_p = bool(_norm(gv)), bool(_norm(pv))

                if not has_g and not has_p:
                    stats[c]["tn"] += 1
                elif exact:
                    stats[c]["tp_exact"] += 1
                    stats[c]["tp_partial"] += 1
                elif partial:
                    stats[c]["tp_partial"] += 1
                    stats[c]["fp_exact"] += 1
                    stats[c]["fn_exact"] += 1
                else:
                    for suffix in ("exact", "partial"):
                        if has_p:
                            stats[c][f"fp_{suffix}"] += 1
                        if has_g:
                            stats[c][f"fn_{suffix}"] += 1

        for g in unmatched_g:                      # coder missed this statement
            gc = g.get("components", g)
            for c in components:
                if _norm(gc.get(c)):
                    stats[c]["fn_exact"] += 1
                    stats[c]["fn_partial"] += 1
        for pred in unmatched_p:                   # coder invented this statement
            for c in components:
                if _norm((pred.components or {}).get(c)):
                    stats[c]["fp_exact"] += 1
                    stats[c]["fp_partial"] += 1

    def prf(tp: int, fp: int, fn: int) -> dict:
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
                "tp": tp, "fp": fp, "fn": fn}

    per_component = {}
    for c in components:
        s = stats[c]
        per_component[c] = {
            "name": COMPONENT_NAMES.get(c, c),
            "exact": prf(s["tp_exact"], s["fp_exact"], s["fn_exact"]),
            "partial": prf(s["tp_partial"], s["fp_partial"], s["fn_partial"]),
            "agreed_absent": s["tn"],
        }

    seg_p = n_matched / n_pred_stmts if n_pred_stmts else 0.0
    seg_r = n_matched / n_gold_stmts if n_gold_stmts else 0.0
    return {
        "n_provisions_scored": n,
        "n_gold_statements": n_gold_stmts,
        "n_predicted_statements": n_pred_stmts,
        "n_aligned": n_matched,
        "segmentation": {
            "precision": round(seg_p, 4),
            "recall": round(seg_r, 4),
            "f1": round(2 * seg_p * seg_r / (seg_p + seg_r), 4) if seg_p + seg_r else 0.0,
        },
        "statement_type_accuracy": round(type_correct / type_total, 4) if type_total else None,
        "partial_f1_min": PARTIAL_F1_MIN,
        "per_component": per_component,
    }


def render_scores(res: dict, title: str = "IG annotation quality") -> str:
    seg = res["segmentation"]
    lines = [
        f"# {title}",
        "",
        f"{res['n_provisions_scored']} provisions · "
        f"{res['n_gold_statements']} gold statements vs "
        f"{res['n_predicted_statements']} predicted · "
        f"{res['n_aligned']} aligned.",
        "",
        "**Statement segmentation** (did the coder find the right statements at "
        f"all?): P {seg['precision']:.2f} · R {seg['recall']:.2f} · "
        f"**F1 {seg['f1']:.2f}**.",
    ]
    if res.get("statement_type_accuracy") is not None:
        lines.append(f"**Statement-type accuracy** (on aligned pairs): "
                     f"**{res['statement_type_accuracy']:.1%}**.")
    lines += [
        "",
        f"Partial match = token-F1 ≥ {res['partial_f1_min']} or containment. "
        "Deontic is matched on normalized force (`shall` ≡ `must`; "
        "`shall not` distinct), not surface string.",
        "",
        "| Component | P (exact) | R (exact) | F1 (exact) | P (partial) | R (partial) | F1 (partial) | agreed absent |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for c, v in res["per_component"].items():
        e, p = v["exact"], v["partial"]
        lines.append(
            f"| {c} — {v['name']} | {e['precision']:.2f} | {e['recall']:.2f} | "
            f"**{e['f1']:.2f}** | {p['precision']:.2f} | {p['recall']:.2f} | "
            f"**{p['f1']:.2f}** | {v['agreed_absent']} |"
        )
    lines.append("")
    return "\n".join(lines)


# ── CLI ──────────────────────────────────────────────────────────────────────

def load_statements(path: Path) -> list[Statement]:
    return [Statement.from_dict(d) for d in json.loads(Path(path).read_text())]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="IG annotation quality apparatus.")
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("sample", help="draw a stratified blind annotation sheet")
    ps.add_argument("--statements", type=Path, required=True)
    ps.add_argument("-n", type=int, default=250)
    ps.add_argument("--seed", type=int, default=17)
    ps.add_argument("--per-doc-cap", type=int, default=None)
    ps.add_argument("--out", type=Path, required=True)

    pc = sub.add_parser("score", help="score gold annotations against model codings")
    pc.add_argument("--statements", type=Path, required=True)
    pc.add_argument("--gold", type=Path, required=True,
                    help="JSON or JSONL: {statement_id, type, components{...}}")
    pc.add_argument("--out", type=Path, default=None)
    pc.add_argument("--title", default="IG annotation quality")

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")

    statements = load_statements(args.statements)

    if args.cmd == "sample":
        chosen = sample(statements, n=args.n, seed=args.seed, per_doc_cap=args.per_doc_cap)
        write_sheet(chosen, args.out)
        freq = Counter(s.function_phrase for s in statements if s.is_institutional)
        strata = Counter(_strata(sts, freq) for _pid, sts in chosen)
        docs = {sts[0].doc_id for _pid, sts in chosen}
        n_stmts = sum(len(sts) for _pid, sts in chosen)
        print(f"\nSampled {len(chosen)} provisions ({n_stmts} predicted statements) "
              f"from {len(docs)} documents.\n")
        print(f"{'type':<15}{'deontic':<9}{'object':<8}{'freq':<10}{'n':<8}count")
        for (t, d, o, f, m), c in sorted(strata.items(), key=lambda kv: -kv[1]):
            print(f"{t:<15}{str(d):<9}{str(o):<8}{f:<10}{m:<8}{c}")
        return 0

    raw = args.gold.read_text().strip()
    if args.gold.suffix == ".jsonl":
        gold_list = [json.loads(ln) for ln in raw.splitlines() if ln.strip()]
    else:
        loaded = json.loads(raw)
        gold_list = loaded if isinstance(loaded, list) else list(loaded.values())
    gold = {g["provision_id"]: g for g in gold_list}

    res = score(gold, group_by_provision(statements))
    text = render_scores(res, args.title)
    print("\n" + text)
    if args.out:
        args.out.write_text(text)
        args.out.with_suffix(".json").write_text(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

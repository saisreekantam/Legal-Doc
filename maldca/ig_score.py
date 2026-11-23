# ig_score.py — Score IG 2.0 Coding Agent output against a human gold coding
#
# Usage:
#   python ig_score.py \
#       --gold  results/safe_harbour/gold_coding_sheet.xlsx \
#       --agent results/safe_harbour/agent_output/ig_coding_ITA-79.json \
#               results/safe_harbour/agent_output/ig_coding_DSA-6.json \
#       --out-dir results/safe_harbour/score
#
# Inputs
#   --gold   workbook produced for gold coding (sheets "Coder A", "Coder B",
#            "Reconciled (GOLD)", "Expected Differences"). The sheet scored
#            against is --sheet (default "Reconciled (GOLD)").
#   --agent  one or more ig_coding_*.json files written by ig_run.py.
#
# Method
#   1. Alignment. Coders and the agent may split a subsection into different
#      numbers of atomic statements, so statements are NOT joined on
#      statement_id. Within each subsection (chunk), gold and agent statements
#      are paired by maximum-weight bipartite matching (Hungarian) on token-F1
#      between the concatenation of all their component spans. Pairs below
#      MIN_ALIGN_SIM are discarded: those gold statements count as missed and
#      those agent statements as extra.
#   2. Per matched pair:
#        type        exact match of statement_type
#        components  for each of A D I Bdir Bind E F P M Cac Cex O:
#                      both empty    -> agree_absent
#                      gold only     -> missed
#                      agent only    -> spurious
#                      both present  -> exact / partial (token-F1 >= 0.5) /
#                                       mismatch, plus the token-F1 itself
#        deontic     D and M compared after mapping to canonical
#                    must / may / must not (core.ig_grammar.DEONTIC_VALUES)
#        context     Cac/Cex subtype (tmp, spt, dom, ...) where both coded it
#        xrefs       set of referenced subsections, normalised to "79(1)" form
#        nesting     set of logical operators (AND / OR / XOR) present. Gold
#                    reads its "Horizontal nesting" column; the agent reads its
#                    chunk-level horizontal_nesting plus upper-case AND/OR/XOR
#                    inside Cac/Cex. A coarse signal only.
#   3. Inter-coder agreement (if "Coder A" and "Coder B" are both filled):
#      same alignment, then Cohen's kappa on statement type and on pooled
#      component presence, and mean span token-F1.
#   4. Expected Differences sheet: tallies of the Y / N / partial columns.
#
# Token normalisation for span comparison: lower-case, curly quotes and dashes
# flattened, punctuation dropped, articles (a / an / the) removed.
#
# Outputs (in --out-dir)
#   score_report.md   headline metrics, per-component table, confusion matrix,
#                     per-statement detail, unmatched statements
#   score_pairs.csv   one row per (aligned pair, component) with both spans

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).parent))

from core.ig_grammar import DEONTIC_VALUES

COMPONENTS = ["A", "D", "I", "Bdir", "Bind", "E", "F", "P", "M", "Cac", "Cex", "O"]
TYPES = ["regulative", "constitutive", "hybrid", "non_institutional"]
MIN_ALIGN_SIM = 0.15
PARTIAL_F1 = 0.5
ARTICLES = {"a", "an", "the"}
GOLD_SHEET = "Reconciled (GOLD)"

# Gold sheet header label -> internal key (component columns are parsed from "X — Name")
HEADER_KEYS = {
    "Statement ID": "statement_id",
    "Section": "section_label",
    "Subsection": "chunk_id",
    "Source span (verbatim)": "source_span",
    "Split decision": "split_decision",
    "Type": "statement_type",
    "Cac subtype": "Cac_subtype",
    "Cex subtype": "Cex_subtype",
    "Horizontal nesting (AND/OR/XOR)": "horizontal_nesting",
    "Cross references": "cross_references",
    "Coder confidence": "confidence",
    "Hard-call notes / reasoning": "notes",
}


# ─────────────────────────────────────────────────────────────────────────────
# Text helpers
# ─────────────────────────────────────────────────────────────────────────────

def tokens(text) -> list[str]:
    if not text:
        return []
    t = str(text).lower()
    t = t.translate(str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": " ", "—": " ", "―": " "}))
    t = re.sub(r"[^\w\s]", " ", t)
    return [w for w in t.split() if w not in ARTICLES]


def token_f1(a, b) -> float:
    ta, tb = Counter(tokens(a)), Counter(tokens(b))
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    overlap = sum((ta & tb).values())
    if overlap == 0:
        return 0.0
    p, r = overlap / sum(tb.values()), overlap / sum(ta.values())
    return 2 * p * r / (p + r)


def present(v) -> bool:
    return bool(v) and bool(str(v).strip()) and str(v).strip().lower() not in {"null", "none", "-", "n/a"}


_DEONTIC_PHRASES = sorted(
    ((phrase, canon) for canon, phrases in DEONTIC_VALUES.items() for phrase in phrases),
    key=lambda x: -len(x[0]),
)


def canonical_deontic(text):
    if not present(text):
        return None
    t = " ".join(str(text).lower().split())
    for phrase, canon in _DEONTIC_PHRASES:
        if re.search(rf"\b{re.escape(phrase)}\b", t):
            return canon
    return t  # unrecognised: compare literally


def norm_xrefs(v) -> frozenset:
    """'ITA-79(1), 9(3)' or ['9(1)'] -> {'79(1)', '9(3)'}."""
    if not v:
        return frozenset()
    text = " ".join(v) if isinstance(v, (list, tuple)) else str(v)
    return frozenset(f"{a}({b})" for a, b in re.findall(r"(\d+)\s*\((\d+)\)", text))


def operators(text, case_sensitive: bool) -> frozenset:
    if not text:
        return frozenset()
    flags = 0 if case_sensitive else re.I
    found = {m.upper() for m in re.findall(r"\b(AND|OR|XOR)\b", str(text), flags)}
    if "?" in str(text):
        found.add("?")
    return frozenset(found)


def parse_context(ctx, comps: dict) -> dict:
    """Agent context_type comes as dict, 'Cac: dom', 'Cac(tmp)', or bare 'pur'."""
    out = {}
    if not ctx:
        return out
    if isinstance(ctx, dict):
        return {k: str(v).strip().lower() for k, v in ctx.items() if k in ("Cac", "Cex") and present(v)}
    s = str(ctx)
    for comp, sub in re.findall(r"(Cac|Cex)\W*([a-z]{3})", s):
        out[comp] = sub
    if not out:
        bare = re.findall(r"\b([a-z]{3})\b", s.lower())
        has = [c for c in ("Cac", "Cex") if present(comps.get(c))]
        if bare and len(has) == 1:
            out[has[0]] = bare[0]
    return out


def chunk_of(statement_id: str) -> str:
    m = re.match(r"^(.*?\(\d+\))", statement_id or "")
    return m.group(1) if m else (statement_id or "")


# ─────────────────────────────────────────────────────────────────────────────
# Loading
# ─────────────────────────────────────────────────────────────────────────────

def load_agent(paths) -> list[dict]:
    stmts = []
    for p in paths:
        d = json.loads(Path(p).read_text())
        sec = d.get("section_label", "")
        for c in d.get("chunks", []):
            if c.get("error"):
                print(f"warning: {c.get('chunk_id')} has an agent error, no statements scored", file=sys.stderr)
            for s in c.get("statements", []):
                comps = s.get("components") or {}
                stmts.append({
                    "statement_id": s.get("statement_id", ""),
                    "section_label": sec,
                    "chunk_id": c.get("chunk_id", ""),
                    "statement_type": (s.get("statement_type") or "").strip().lower(),
                    **{k: comps.get(k) for k in COMPONENTS},
                    "context": parse_context(s.get("context_type"), comps),
                    "xrefs": norm_xrefs(c.get("cross_references")),
                    "ops": operators(c.get("horizontal_nesting"), True)
                           | operators(comps.get("Cac"), True) | operators(comps.get("Cex"), True),
                })
    return stmts


def load_gold_sheet(wb, sheet: str) -> tuple[list[dict], list[str]]:
    ws = wb[sheet]
    rows = list(ws.iter_rows(values_only=True))
    keys = []
    for h in rows[0]:
        h = (h or "").strip()
        if h in HEADER_KEYS:
            keys.append(HEADER_KEYS[h])
        elif " — " in h and h.split(" — ")[0] in COMPONENTS:
            keys.append(h.split(" — ")[0])
        else:
            keys.append(None)
    out, warnings = [], []
    for r in rows[1:]:
        rec = {k: v for k, v in zip(keys, r) if k}
        sid = str(rec.get("statement_id") or "").strip()
        if not sid:
            continue
        split = str(rec.get("split_decision") or "").strip().lower()
        if split in ("split further", "merge with previous"):
            continue  # parent replaced by its parts / folded into previous row
        stype = str(rec.get("statement_type") or "").strip().lower()
        if not stype:
            warnings.append(f"{sheet}: {sid} has no Type, skipped as uncoded")
            continue
        chunk = str(rec.get("chunk_id") or "").strip() or chunk_of(sid)
        ctx = {c: str(rec.get(f"{c}_subtype")).strip().lower()
               for c in ("Cac", "Cex") if present(rec.get(f"{c}_subtype"))}
        out.append({
            "statement_id": sid,
            "section_label": str(rec.get("section_label") or "").strip() or chunk.split("(")[0],
            "chunk_id": chunk,
            "statement_type": stype,
            **{k: rec.get(k) for k in COMPONENTS},
            "context": ctx,
            "xrefs": norm_xrefs(rec.get("cross_references")),
            "ops": operators(rec.get("horizontal_nesting"), False),
        })
    return out, warnings


# ─────────────────────────────────────────────────────────────────────────────
# Alignment and comparison
# ─────────────────────────────────────────────────────────────────────────────

def stmt_text(s) -> str:
    return " ".join(str(s[k]) for k in COMPONENTS if present(s.get(k)))


def align(gold: list[dict], pred: list[dict]):
    """Per-chunk Hungarian matching. Returns (pairs, unmatched_gold, unmatched_pred)."""
    by_g, by_p = defaultdict(list), defaultdict(list)
    for g in gold:
        by_g[g["chunk_id"]].append(g)
    for p in pred:
        by_p[p["chunk_id"]].append(p)
    pairs, ug, up = [], [], []
    for chunk in sorted(set(by_g) | set(by_p)):
        G, P = by_g.get(chunk, []), by_p.get(chunk, [])
        if not G or not P:
            ug += G
            up += P
            continue
        sim = np.array([[token_f1(stmt_text(g), stmt_text(p)) for p in P] for g in G])
        ri, ci = linear_sum_assignment(-sim)
        used_g, used_p = set(), set()
        for i, j in zip(ri, ci):
            if sim[i, j] >= MIN_ALIGN_SIM:
                pairs.append((G[i], P[j], float(sim[i, j])))
                used_g.add(i)
                used_p.add(j)
        ug += [g for i, g in enumerate(G) if i not in used_g]
        up += [p for j, p in enumerate(P) if j not in used_p]
    return pairs, ug, up


def compare_component(g, p, comp) -> dict:
    gv, pv = g.get(comp), p.get(comp)
    gp, pp = present(gv), present(pv)
    rec = {"component": comp, "gold": gv if gp else "", "agent": pv if pp else "", "f1": None}
    if not gp and not pp:
        rec["outcome"] = "agree_absent"
    elif gp and not pp:
        rec["outcome"] = "missed"
    elif pp and not gp:
        rec["outcome"] = "spurious"
    else:
        f1 = token_f1(gv, pv)
        rec["f1"] = f1
        rec["outcome"] = "exact" if tokens(gv) == tokens(pv) else ("partial" if f1 >= PARTIAL_F1 else "mismatch")
        if comp in ("D", "M"):
            rec["deontic_match"] = canonical_deontic(gv) == canonical_deontic(pv)
    return rec


def cohen_kappa(a: list, b: list):
    n = len(a)
    if n == 0:
        return None
    labels = sorted(set(a) | set(b), key=str)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[l] * cb[l] for l in labels) / (n * n)
    if pe == 1:
        return 1.0 if po == 1 else None
    return (po - pe) / (1 - pe)


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
    return p, r, f


def score(gold, pred):
    pairs, ug, up = align(gold, pred)
    comp_recs = []  # (pair_idx, rec)
    for i, (g, p, _) in enumerate(pairs):
        for comp in COMPONENTS:
            comp_recs.append((i, compare_component(g, p, comp)))

    per_comp = {}
    for comp in COMPONENTS:
        recs = [r for _, r in comp_recs if r["component"] == comp]
        oc = Counter(r["outcome"] for r in recs)
        both = oc["exact"] + oc["partial"] + oc["mismatch"]
        f1s = [r["f1"] for r in recs if r["f1"] is not None]
        p, r, f = prf(both, oc["spurious"], oc["missed"])
        per_comp[comp] = {
            "gold_n": both + oc["missed"], "agent_n": both + oc["spurious"], "both": both,
            "missed": oc["missed"], "spurious": oc["spurious"],
            "exact": oc["exact"], "partial": oc["partial"], "mismatch": oc["mismatch"],
            "presence_p": p, "presence_r": r, "presence_f1": f,
            "span_f1": sum(f1s) / len(f1s) if f1s else None,
        }

    tot = Counter()
    for c in per_comp.values():
        for k in ("both", "missed", "spurious", "exact", "partial"):
            tot[k] += c[k]
    all_f1 = [r["f1"] for _, r in comp_recs if r["f1"] is not None]
    # Credit-weighted component score: span F1 where both present, 0 for missed / spurious
    credit = [r["f1"] if r["f1"] is not None else 0.0
              for _, r in comp_recs if r["outcome"] != "agree_absent"]

    deon = [r["deontic_match"] for _, r in comp_recs if "deontic_match" in r]
    ctx_n = ctx_ok = 0
    for g, p, _ in pairs:
        for c in ("Cac", "Cex"):
            if c in g["context"] and c in p["context"]:
                ctx_n += 1
                ctx_ok += g["context"][c] == p["context"][c]

    confusion = Counter((g["statement_type"], p["statement_type"]) for g, p, _ in pairs)
    type_ok = sum(g["statement_type"] == p["statement_type"] for g, p, _ in pairs)
    xref_ok = sum(g["xrefs"] == p["xrefs"] for g, p, _ in pairs)
    ops_ok = sum(g["ops"] == p["ops"] for g, p, _ in pairs)

    sp, sr, sf = prf(len(pairs), len(up), len(ug))
    mp, mr, mf = prf(tot["both"], tot["spurious"], tot["missed"])
    return {
        "pairs": pairs, "unmatched_gold": ug, "unmatched_pred": up, "comp_recs": comp_recs,
        "per_comp": per_comp, "confusion": confusion,
        "headline": {
            "gold_statements": len(gold), "agent_statements": len(pred), "aligned": len(pairs),
            "stmt_precision": sp, "stmt_recall": sr, "stmt_f1": sf,
            "type_acc": type_ok / len(pairs) if pairs else None,
            "type_kappa": cohen_kappa([g["statement_type"] for g, _, _ in pairs],
                                      [p["statement_type"] for _, p, _ in pairs]),
            "presence_p": mp, "presence_r": mr, "presence_f1": mf,
            "span_f1": sum(all_f1) / len(all_f1) if all_f1 else None,
            "exact_rate": tot["exact"] / tot["both"] if tot["both"] else None,
            "component_credit": sum(credit) / len(credit) if credit else None,
            "deontic_acc": sum(deon) / len(deon) if deon else None, "deontic_n": len(deon),
            "context_acc": ctx_ok / ctx_n if ctx_n else None, "context_n": ctx_n,
            "xref_acc": xref_ok / len(pairs) if pairs else None,
            "nesting_ops_acc": ops_ok / len(pairs) if pairs else None,
        },
    }


def intercoder(a, b):
    pairs, ua, ub = align(a, b)
    if not pairs:
        return None
    types_a = [g["statement_type"] for g, _, _ in pairs]
    types_b = [p["statement_type"] for _, p, _ in pairs]
    pres_a, pres_b, f1s = [], [], []
    for g, p, _ in pairs:
        for c in COMPONENTS:
            pa, pb = present(g.get(c)), present(p.get(c))
            pres_a.append(pa)
            pres_b.append(pb)
            if pa and pb:
                f1s.append(token_f1(g[c], p[c]))
    return {
        "aligned": len(pairs), "unmatched_a": len(ua), "unmatched_b": len(ub),
        "type_agreement": sum(x == y for x, y in zip(types_a, types_b)) / len(pairs),
        "type_kappa": cohen_kappa(types_a, types_b),
        "presence_agreement": sum(x == y for x, y in zip(pres_a, pres_b)) / len(pres_a),
        "presence_kappa": cohen_kappa(pres_a, pres_b),
        "span_f1": sum(f1s) / len(f1s) if f1s else None,
    }


def expected_differences(wb):
    if "Expected Differences" not in wb.sheetnames:
        return None
    ws = wb["Expected Differences"]
    rows = list(ws.iter_rows(values_only=True))
    hdr = [str(h or "") for h in rows[0]]
    gi = next((i for i, h in enumerate(hdr) if h.startswith("Gold shows")), None)
    ai = next((i for i, h in enumerate(hdr) if h.startswith("Agent captures")), None)
    if gi is None or ai is None:
        return None
    items = [r for r in rows[1:] if isinstance(r[0], int)]
    norm = lambda v: str(v).strip().lower() if v not in (None, "") else ""
    gold = Counter(norm(r[gi]) for r in items)
    agent = Counter(norm(r[ai]) for r in items)
    both = [(r[0], r[1], norm(r[gi]), norm(r[ai])) for r in items]
    return {"n": len(items), "gold": gold, "agent": agent, "rows": both}


# ─────────────────────────────────────────────────────────────────────────────
# Reporting
# ─────────────────────────────────────────────────────────────────────────────

def fmt(x, pct=False):
    if x is None:
        return "–"
    return f"{x:.1%}" if pct else f"{x:.3f}"


def esc(s, n=None):
    s = " ".join(str(s or "").split()).replace("|", "\\|")
    return (s[: n - 1] + "…") if n and len(s) > n else s


OUTCOME_CODE = {"exact": "=", "partial": "≈", "mismatch": "≠", "missed": "–", "spurious": "+", "agree_absent": ""}


def render(res_all, res_by_sec, ic, ed, gold_sheet, warnings, args) -> str:
    L = []
    h = res_all["headline"]
    L += ["# IG Coding Agent — score against gold", "",
          f"Gold: `{args.gold}` (sheet *{gold_sheet}*)  ",
          f"Agent: {', '.join(f'`{a}`' for a in args.agent)}", ""]
    if warnings:
        L += ["**Warnings**", ""] + [f"- {w}" for w in warnings] + [""]

    L += ["## Headline", "",
          "| Metric | Value | What it means |", "|---|---|---|",
          f"| Statements: gold / agent / aligned | {h['gold_statements']} / {h['agent_statements']} / {h['aligned']} | aligned = paired within the same subsection |",
          f"| Statement segmentation F1 | {fmt(h['stmt_f1'])} | P {fmt(h['stmt_precision'])}, R {fmt(h['stmt_recall'])}; penalises splitting differently from gold |",
          f"| Statement type accuracy | {fmt(h['type_acc'], True)} | κ = {fmt(h['type_kappa'])} |",
          f"| Component presence F1 | {fmt(h['presence_f1'])} | P {fmt(h['presence_p'])}, R {fmt(h['presence_r'])}; did the agent fill the components gold filled? |",
          f"| Span token-F1 (both present) | {fmt(h['span_f1'])} | quality of the text placed in a component, when both coded it |",
          f"| Exact span rate (both present) | {fmt(h['exact_rate'], True)} | identical after normalisation |",
          f"| **Component credit** | **{fmt(h['component_credit'])}** | span F1 averaged over every component either side filled (missed / spurious score 0). Best single number. |",
          f"| Deontic / modal (canonical) | {fmt(h['deontic_acc'], True)} | n = {h['deontic_n']}; shall ≡ must, shall not ≡ must not |",
          f"| Context subtype accuracy | {fmt(h['context_acc'], True)} | n = {h['context_n']} conditions both sides subtyped |",
          f"| Cross-reference set match | {fmt(h['xref_acc'], True)} | per aligned statement |",
          f"| Nesting operator-set match | {fmt(h['nesting_ops_acc'], True)} | coarse: same set of AND/OR/XOR/? only |",
          ""]

    if len(res_by_sec) > 1:
        L += ["## By section", "",
              "| Section | Gold | Agent | Aligned | Seg. F1 | Type acc | Presence F1 | Span F1 | Credit |",
              "|---|---|---|---|---|---|---|---|---|"]
        for sec, r in res_by_sec.items():
            x = r["headline"]
            L.append(f"| {sec} | {x['gold_statements']} | {x['agent_statements']} | {x['aligned']} | {fmt(x['stmt_f1'])} | "
                     f"{fmt(x['type_acc'], True)} | {fmt(x['presence_f1'])} | {fmt(x['span_f1'])} | {fmt(x['component_credit'])} |")
        L.append("")

    L += ["## Per component", "",
          "| Comp | Gold n | Agent n | Both | Missed | Spurious | Exact | Partial | Mismatch | Presence F1 | Span F1 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for comp in COMPONENTS:
        c = res_all["per_comp"][comp]
        if c["gold_n"] == 0 and c["agent_n"] == 0:
            continue
        L.append(f"| {comp} | {c['gold_n']} | {c['agent_n']} | {c['both']} | {c['missed']} | {c['spurious']} | "
                 f"{c['exact']} | {c['partial']} | {c['mismatch']} | {fmt(c['presence_f1'])} | {fmt(c['span_f1'])} |")
    L.append("")

    L += ["## Statement type confusion (rows = gold, columns = agent)", "",
          "| gold \\ agent | " + " | ".join(TYPES) + " |", "|---|" + "---|" * len(TYPES)]
    for gt in TYPES:
        L.append(f"| {gt} | " + " | ".join(str(res_all["confusion"].get((gt, at), 0)) for at in TYPES) + " |")
    other = {k: v for k, v in res_all["confusion"].items() if k[0] not in TYPES or k[1] not in TYPES}
    if other:
        L.append("")
        L.append("Other labels: " + ", ".join(f"{g}→{a}: {n}" for (g, a), n in other.items()))
    L.append("")

    L += ["## Per statement", "",
          f"Codes: `=` exact, `≈` partial (F1 ≥ {PARTIAL_F1}), `≠` mismatch, `–` missed by agent, `+` spurious (agent only), blank = both empty.", "",
          "| Gold ID | Agent ID | Align sim | Type (gold→agent) | " + " | ".join(COMPONENTS) + " |",
          "|---|---|---|---|" + "---|" * len(COMPONENTS)]
    by_pair = defaultdict(dict)
    for i, r in res_all["comp_recs"]:
        by_pair[i][r["component"]] = r["outcome"]
    for i, (g, p, s) in enumerate(res_all["pairs"]):
        t = g["statement_type"] if g["statement_type"] == p["statement_type"] else f"**{g['statement_type']}→{p['statement_type']}**"
        L.append(f"| {g['statement_id']} | {p['statement_id']} | {s:.2f} | {t} | "
                 + " | ".join(OUTCOME_CODE[by_pair[i][c]] for c in COMPONENTS) + " |")
    L.append("")

    if res_all["unmatched_gold"] or res_all["unmatched_pred"]:
        L += ["## Unmatched statements", ""]
        for g in res_all["unmatched_gold"]:
            L.append(f"- **missed** gold {g['statement_id']} ({g['statement_type']}): {esc(stmt_text(g), 160)}")
        for p in res_all["unmatched_pred"]:
            L.append(f"- **extra** agent {p['statement_id']} ({p['statement_type']}): {esc(stmt_text(p), 160)}")
        L.append("")

    L += ["## Inter-coder agreement (Coder A vs Coder B)", ""]
    if ic:
        L += ["| Metric | Value |", "|---|---|",
              f"| Aligned statements | {ic['aligned']} (unmatched A {ic['unmatched_a']}, B {ic['unmatched_b']}) |",
              f"| Type agreement / κ | {fmt(ic['type_agreement'], True)} / {fmt(ic['type_kappa'])} |",
              f"| Component presence agreement / κ | {fmt(ic['presence_agreement'], True)} / {fmt(ic['presence_kappa'])} |",
              f"| Span token-F1 (both present) | {fmt(ic['span_f1'])} |", "",
              "The human-to-human figures are the ceiling to read the agent's numbers against.", ""]
    else:
        L += ["Not computed: 'Coder A' and 'Coder B' are not both filled.", ""]

    L += ["## Expected differences checklist", ""]
    if ed and any(ed["gold"][k] for k in ("y", "n", "partial")):
        L += [f"{ed['n']} items. Gold shows it: Y {ed['gold']['y']}, N {ed['gold']['n']}, blank {ed['gold']['']}. "
              f"Agent captures it: Y {ed['agent']['y']}, partial {ed['agent']['partial']}, N {ed['agent']['n']}, blank {ed['agent']['']}.", "",
              "| # | Dimension | Gold | Agent |", "|---|---|---|---|"]
        L += [f"| {n} | {esc(d)} | {g or '–'} | {a or '–'} |" for n, d, g, a in ed["rows"]]
    else:
        L += ["Not filled yet."]
    L.append("")
    return "\n".join(L)


def write_pairs_csv(res, path: Path):
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gold_id", "agent_id", "align_sim", "gold_type", "agent_type", "component",
                    "outcome", "span_f1", "gold_span", "agent_span"])
        for i, r in res["comp_recs"]:
            g, p, s = res["pairs"][i]
            if r["outcome"] == "agree_absent":
                continue
            w.writerow([g["statement_id"], p["statement_id"], f"{s:.3f}", g["statement_type"], p["statement_type"],
                        r["component"], r["outcome"], "" if r["f1"] is None else f"{r['f1']:.3f}",
                        r["gold"], r["agent"]])
        for g in res["unmatched_gold"]:
            w.writerow([g["statement_id"], "", "", g["statement_type"], "", "", "statement_missed", "", stmt_text(g), ""])
        for p in res["unmatched_pred"]:
            w.writerow(["", p["statement_id"], "", "", p["statement_type"], "", "statement_extra", "", "", stmt_text(p)])


def main():
    ap = argparse.ArgumentParser(description="Score IG Coding Agent output against a human gold coding")
    ap.add_argument("--gold", required=True, help="Gold coding workbook (.xlsx)")
    ap.add_argument("--agent", nargs="+", required=True, help="ig_coding_*.json files from ig_run.py")
    ap.add_argument("--sheet", default=GOLD_SHEET, help=f"Gold sheet to score against (default: {GOLD_SHEET!r})")
    ap.add_argument("--out-dir", default=None, help="Output directory (default: <gold dir>/score)")
    args = ap.parse_args()

    wb = load_workbook(args.gold, data_only=True)
    if args.sheet not in wb.sheetnames:
        sys.exit(f"Sheet {args.sheet!r} not found. Sheets: {wb.sheetnames}")
    gold, warnings = load_gold_sheet(wb, args.sheet)
    if not gold:
        sys.exit(f"No coded rows in sheet {args.sheet!r} (every row has an empty Type). Fill the gold coding first.")
    pred = load_agent(args.agent)

    gold_secs = {g["section_label"] for g in gold}
    pred_secs = {p["section_label"] for p in pred}
    for s in sorted(gold_secs ^ pred_secs):
        warnings.append(f"section {s} appears only in {'gold' if s in gold_secs else 'agent output'}")

    res_all = score(gold, pred)
    res_by_sec = {sec: score([g for g in gold if g["section_label"] == sec],
                             [p for p in pred if p["section_label"] == sec])
                  for sec in sorted(gold_secs & pred_secs)}

    ic = None
    if "Coder A" in wb.sheetnames and "Coder B" in wb.sheetnames:
        a, wa = load_gold_sheet(wb, "Coder A")
        b, wb_ = load_gold_sheet(wb, "Coder B")
        if a and b:
            ic = intercoder(a, b)
    ed = expected_differences(wb)

    out = Path(args.out_dir) if args.out_dir else Path(args.gold).parent / "score"
    out.mkdir(parents=True, exist_ok=True)
    (out / "score_report.md").write_text(render(res_all, res_by_sec, ic, ed, args.sheet, warnings, args))
    write_pairs_csv(res_all, out / "score_pairs.csv")

    h = res_all["headline"]
    print(f"statements gold/agent/aligned: {h['gold_statements']}/{h['agent_statements']}/{h['aligned']}  "
          f"seg F1 {fmt(h['stmt_f1'])}  type acc {fmt(h['type_acc'], True)}  "
          f"presence F1 {fmt(h['presence_f1'])}  span F1 {fmt(h['span_f1'])}  credit {fmt(h['component_credit'])}")
    if ic:
        print(f"inter-coder: type κ {fmt(ic['type_kappa'])}  presence κ {fmt(ic['presence_kappa'])}  span F1 {fmt(ic['span_f1'])}")
    for w in warnings:
        print("warning:", w, file=sys.stderr)
    print(f"wrote {out / 'score_report.md'} and {out / 'score_pairs.csv'}")


if __name__ == "__main__":
    main()

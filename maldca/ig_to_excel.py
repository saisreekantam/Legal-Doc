# ig_to_excel.py — Export IG 2.0 Coding Agent JSON output to a spreadsheet
#
# Usage:
#   python ig_to_excel.py --json results/ig_coding_DPDP-8.json --out results/ig_coding_DPDP-8.xlsx
#   python ig_to_excel.py --json results/ig_coding_DPDP-8.json results/ig_coding_DPDP-9.json --out results/ig_coding_DPDP.xlsx
#
# Produces a workbook with:
#   "IG Coding"  — one row per atomic institutional statement, all IG Core
#                  components as columns, plus notation/nesting/validation.
#   "Legend"     — symbol reference (mirrors the IG 2.0 Quick Reference
#                  Guide's Symbol Reference page) so the sheet is readable
#                  standalone.

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from core.ig_grammar import REGULATIVE_COMPONENTS, CONSTITUTIVE_COMPONENTS

HEADER_FILL = PatternFill(start_color="1F2937", end_color="1F2937", fill_type="solid")
HEADER_FONT = Font(color="FFFFFF", bold=True)
WRAP = Alignment(wrap_text=True, vertical="top")

COLUMNS = [
    ("section_label",           "Section"),
    ("chunk_id",                "Subsection"),
    ("statement_id",            "Statement ID"),
    ("statement_type",          "Type"),
    ("A",                       "A — Attributes"),
    ("D",                       "D — Deontic"),
    ("I",                       "I — Aim"),
    ("Bdir",                    "Bdir — Direct Object"),
    ("Bind",                    "Bind — Indirect Object"),
    ("E",                       "E — Constituted Entity"),
    ("F",                       "F — Constitutive Function"),
    ("P",                       "P — Constituting Properties"),
    ("M",                       "M — Modal"),
    ("Cac",                     "Cac — Activation Condition"),
    ("Cex",                     "Cex — Execution Constraint"),
    ("O",                       "O — Or else"),
    ("context_type",            "Context Subtype"),
    ("notation",                "IG Core Notation"),
    ("reasoning",               "Reason"),
    ("horizontal_nesting",      "Horizontal Nesting"),
    ("cross_references",        "Cross References"),
    ("cross_reference_relation","Cross Ref. Relation"),
    ("confidence",              "Confidence"),
    ("validation_flags",        "Validation Flags"),
    ("source_text",             "Source Text (subsection)"),
]

COLUMN_WIDTHS = {
    "section_label": 10, "chunk_id": 12, "statement_id": 14, "statement_type": 12,
    "A": 22, "D": 12, "I": 22, "Bdir": 30, "Bind": 26,
    "E": 22, "F": 22, "P": 30, "M": 10,
    "Cac": 32, "Cex": 30, "O": 20, "context_type": 16,
    "notation": 55, "reasoning": 60, "horizontal_nesting": 22,
    "cross_references": 16, "cross_reference_relation": 16,
    "confidence": 10, "validation_flags": 26, "source_text": 55,
}


def _fmt_ctx(ctx) -> str:
    if not ctx:
        return ""
    if isinstance(ctx, dict):
        return ", ".join(f"{k}={v}" for k, v in ctx.items())
    return str(ctx)


def _fmt_flags(flags) -> str:
    if not flags:
        return ""
    out = []
    for f in flags:
        sid = f.get("statement_id", "")
        issue = f.get("issue", "")
        missing = f.get("missing", "")
        out.append(f"{issue}{(' ' + str(missing)) if missing else ''}".strip())
    return "; ".join(out)


def build_rows(section_result: dict) -> list[dict]:
    """Flatten one code_section() result into one row per atomic statement."""
    section_label = section_result.get("section_label", "")
    rows = []
    for chunk in section_result.get("chunks", []):
        chunk_id = chunk.get("chunk_id", "")
        source_text = chunk.get("source_text", "")
        xrefs = ", ".join(chunk.get("cross_references") or [])
        xref_rel = chunk.get("cross_reference_relation") or ""
        nesting = chunk.get("horizontal_nesting") or ""
        # Match validation flags back to their statement_id
        flags_by_stmt: dict[str, list] = {}
        for f in chunk.get("validation_flags") or []:
            flags_by_stmt.setdefault(f.get("statement_id"), []).append(f)

        if chunk.get("error"):
            rows.append({
                "section_label": section_label, "chunk_id": chunk_id,
                "statement_id": "", "statement_type": "ERROR",
                "source_text": source_text, "notation": chunk.get("error", ""),
            })
            continue

        for stmt in chunk.get("statements", []):
            comps = stmt.get("components", {}) or {}
            sid = stmt.get("statement_id", "")
            row = {
                "section_label": section_label,
                "chunk_id": chunk_id,
                "statement_id": sid,
                "statement_type": stmt.get("statement_type", ""),
                "context_type": _fmt_ctx(stmt.get("context_type")),
                "notation": stmt.get("notation", ""),
                "reasoning": stmt.get("reasoning", ""),
                "horizontal_nesting": nesting,
                "cross_references": xrefs,
                "cross_reference_relation": xref_rel,
                "confidence": stmt.get("confidence", ""),
                "validation_flags": _fmt_flags(flags_by_stmt.get(sid)),
                "source_text": source_text,
            }
            for sym in ("A", "D", "I", "Bdir", "Bind", "E", "F", "P", "M", "Cac", "Cex", "O"):
                row[sym] = comps.get(sym) or ""
            rows.append(row)
    return rows


def write_workbook(section_results: list[dict], out_path: Path):
    wb = Workbook()
    ws = wb.active
    ws.title = "IG Coding"

    headers = [label for _, label in COLUMNS]
    ws.append(headers)
    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(vertical="center")
    ws.freeze_panes = "A2"

    all_rows = []
    for sr in section_results:
        all_rows.extend(build_rows(sr))

    for row_data in all_rows:
        ws.append([row_data.get(key, "") for key, _ in COLUMNS])

    for i, (key, _) in enumerate(COLUMNS, start=1):
        letter = get_column_letter(i)
        ws.column_dimensions[letter].width = COLUMN_WIDTHS.get(key, 18)
        for r in range(2, len(all_rows) + 2):
            ws.cell(row=r, column=i).alignment = WRAP

    # ── Legend sheet ─────────────────────────────────────────────────────────
    lg = wb.create_sheet("Legend")
    lg.append(["Institutional Grammar 2.0 — Symbol Reference"])
    lg["A1"].font = Font(bold=True, size=13)
    lg.append([])
    lg.append(["Statement types: regulative, constitutive (IG 2.0) — plus two escape-hatch labels "
                "used by this agent when a clause doesn't cleanly fit either: \"hybrid\" (carries both "
                "regulative and constitutive force in one statement) and \"non_institutional\" (no "
                "deontic/modal operator; regulates or constitutes nothing, e.g. a bare purpose recital)."])
    lg["A3"].alignment = WRAP
    lg.row_dimensions[3].height = 45
    lg.append([])
    lg.append(["Regulative statement components (Frantz, Siddiki & Rizo 2022)"])
    lg["A5"].font = Font(bold=True)
    lg.append(["Symbol", "Component", "Necessary?", "Description"])
    for c in range(1, 5):
        lg.cell(row=6, column=c).font = Font(bold=True)
    for sym, meta in REGULATIVE_COMPONENTS.items():
        lg.append([sym, meta["name"], "Yes" if meta["necessary"] else "No (sufficient)", meta["desc"]])

    lg.append([])
    row_idx = lg.max_row + 1
    lg.cell(row=row_idx, column=1, value="Constitutive statement components").font = Font(bold=True)
    lg.append(["Symbol", "Component", "Necessary?", "Description"])
    for c in range(1, 5):
        lg.cell(row=lg.max_row, column=c).font = Font(bold=True)
    for sym, meta in CONSTITUTIVE_COMPONENTS.items():
        lg.append([sym, meta["name"], "Yes" if meta["necessary"] else "No (sufficient)", meta["desc"]])

    lg.column_dimensions["A"].width = 12
    lg.column_dimensions["B"].width = 28
    lg.column_dimensions["C"].width = 16
    lg.column_dimensions["D"].width = 90
    for r in range(1, lg.max_row + 1):
        lg.cell(row=r, column=4).alignment = WRAP

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)
    return len(all_rows)


def main():
    parser = argparse.ArgumentParser(description="Export IG coding JSON to an Excel spreadsheet")
    parser.add_argument("--json", nargs="+", required=True, help="One or more ig_coding_*.json files")
    parser.add_argument("--out", required=True, help="Output .xlsx path")
    args = parser.parse_args()

    section_results = [json.loads(Path(p).read_text()) for p in args.json]
    out_path = Path(args.out)
    n = write_workbook(section_results, out_path)
    print(f"Wrote {n} statement rows across {len(section_results)} section(s) → {out_path}")


if __name__ == "__main__":
    main()

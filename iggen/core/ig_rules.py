# iggen/core/ig_rules.py — the IG 2.0 rules that can be checked mechanically.
#
# Shared by the coder (which enforces them at extraction time) and the auditor
# (which measures conformance after the fact). They live in core/ rather than
# eval/ so that agents/ never has to import from eval/ -- the coder enforcing
# a rule and the evaluator measuring it must be the same rule, but the
# dependency should point downward.
#
# WHY THIS EXISTS. An audit of the first full runs found that 55% of coded
# institutional statements violate the IG 2.0 scheme, near-identically in two
# unrelated corpora (NDRP 54.7%, data protection 56.2%). The dominant failures:
#
#   35%  the Deontic slot holds a clause or a main verb ("is administered by",
#        "does not prevent either party from") rather than an operator
#   22%  a component is not a verbatim span of the source -- the coder
#        paraphrased ("are not obliged" for "There are no fees payable by...")
#
# The root cause was structural: MALDCA's original ig_agent.py validated
# necessary components, and iggen's coder was written without porting that
# check, so nothing verified the prompt's own rules. These functions are that
# missing gate.

from __future__ import annotations

import re
from typing import Optional

# IG 2.0's canonical deontic operators and their ordinary surface forms.
# Order matters for splitting: longest first, so "shall not" is preferred to
# "shall" -- a negation silently reduced to its positive stem is the single
# most consequential error possible in this representation.
DEONTIC_OPERATORS = [
    "shall not", "may not", "must not", "is not permitted", "are not permitted",
    "is not required", "are not required", "need not", "cannot", "may",
    "shall", "must", "should", "will", "can", "ought to", "ought",
    "is required to", "are required to", "is obliged to", "are obliged to",
    "is entitled to", "are entitled to", "is permitted to", "are permitted to",
    "is prohibited from", "are prohibited from", "has a duty to",
    # non-English operators present in these corpora
    "müssen", "muss", "sollen", "soll", "dürfen", "darf", "können", "kann",
    "doivent", "doit", "peuvent", "peut", "devem", "deve", "deben", "debe",
    "deberá", "poderá", "musi", "może", "gerekir", "zorundadır",
]

# Generous: "shall not be required to" is five words and is still an operator.
MAX_DEONTIC_WORDS = 4

REGULATIVE_NECESSARY = ("A", "D", "I")
CONSTITUTIVE_NECESSARY = ("E", "F")

_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[^\w\s]")


def norm(text: Optional[str]) -> str:
    """Normalize for comparison: whitespace, case, and quote/dash variants."""
    if not text:
        return ""
    t = _WS.sub(" ", str(text)).strip().lower()
    for a, b in (("’", "'"), ("‘", "'"), ("“", '"'),
                 ("”", '"'), ("–", "-"), ("—", "-"),
                 (" ", " ")):
        t = t.replace(a, b)
    return t


def is_verbatim(value: Optional[str], source: str) -> bool:
    """
    Is this component an exact span of the provision it was coded from?

    IG 2.0 requires verbatim component values. Everything downstream in this
    pipeline treats them as spans -- the clustering key is built by
    concatenating them -- so a paraphrase is unsound at the foundation, not a
    cosmetic slip.
    """
    v, s = norm(value), norm(source)
    if not v:
        return True                       # an absent component is fine
    if v in s:
        return True
    v2, s2 = _PUNCT.sub("", v), _PUNCT.sub("", s)
    return bool(v2) and v2 in s2


def find_operator(value: Optional[str]) -> Optional[str]:
    """The deontic operator inside a span, longest match first, or None."""
    v = norm(value)
    if not v:
        return None
    for op in sorted(DEONTIC_OPERATORS, key=len, reverse=True):
        if re.search(rf"(?<!\w){re.escape(op)}(?!\w)", v):
            return op
    return None


def deontic_is_operator(value: Optional[str]) -> tuple[bool, str]:
    """Is the Deontic slot an operator rather than a clause?"""
    v = norm(value)
    if not v:
        return True, "absent"
    if len(v.split()) > MAX_DEONTIC_WORDS:
        return False, f"clause of {len(v.split())} words, not an operator"
    if find_operator(v) is None:
        return False, "no recognized deontic operator"
    return True, "ok"


def split_deontic(value: str) -> tuple[Optional[str], str]:
    """
    Split a clause-shaped Deontic into (operator, remainder).

    "must publish on its website" -> ("must", "publish on its website")

    The remainder is the Aim that was swallowed by the Deontic slot, which is
    why repair moves it rather than discarding it.
    """
    v = _WS.sub(" ", str(value or "")).strip()
    op = find_operator(v)
    if not op:
        return None, v
    m = re.search(rf"(?<!\w){re.escape(op)}(?!\w)", v, re.IGNORECASE)
    if not m:
        return None, v
    return v[m.start():m.end()], (v[:m.start()] + " " + v[m.end():]).strip(" ,;:")


def repair_statement(stmt: dict, source: str) -> tuple[dict, list[str]]:
    """
    Mechanical repairs that need no model call and cannot lose information.

    Only one repair is safe enough to apply automatically: a Deontic slot
    holding a clause is split, the operator kept, and the remainder moved into
    the Aim *if and only if* the Aim is empty. If the Aim already has a value
    the remainder is left alone rather than overwriting a coded component --
    a silent overwrite would be worse than the original defect.

    Paraphrase cannot be repaired mechanically; that needs a re-ask.
    """
    comps = dict(stmt.get("components") or {})
    repairs: list[str] = []

    for slot, aim_slot in (("D", "I"), ("M", "F")):
        val = comps.get(slot)
        if not val:
            continue
        ok, _why = deontic_is_operator(val)
        if ok:
            continue
        op, remainder = split_deontic(val)
        if not op:
            continue                       # no operator to salvage; leave for retry
        comps[slot] = op
        repairs.append(f"{slot}: kept operator {op!r} from a clause")
        if remainder and not (comps.get(aim_slot) or "").strip():
            comps[aim_slot] = remainder
            repairs.append(f"{aim_slot}: recovered {remainder[:40]!r} from {slot}")

    if repairs:
        stmt = {**stmt, "components": comps}
    return stmt, repairs


def check_statement(stmt: dict, source: str) -> dict:
    """
    Conformance of one coded statement. Checks 1-4 are decidable with no
    judgment; a failure on any is a hard violation of the coding scheme.
    """
    comps = {k: v for k, v in (stmt.get("components") or {}).items() if v}
    stype = (stmt.get("statement_type") or "").strip().lower()
    issues: list[str] = []

    non_verbatim = sorted(k for k, v in comps.items() if not is_verbatim(v, source))
    if non_verbatim:
        issues.append(f"non-verbatim spans in {','.join(non_verbatim)} "
                      "(components must be exact quotations of the provision)")

    missing: list[str] = []
    if stype == "regulative":
        missing = [c for c in REGULATIVE_NECESSARY if not comps.get(c)]
    elif stype == "constitutive":
        missing = [c for c in CONSTITUTIVE_NECESSARY if not comps.get(c)]
    if missing:
        issues.append(f"missing necessary component(s) {','.join(missing)} "
                      f"for a {stype} statement")

    d_field = comps.get("D") or comps.get("M")
    d_ok, d_note = deontic_is_operator(d_field)
    if not d_ok:
        issues.append(f"Deontic {str(d_field)[:60]!r} is {d_note} — it must be "
                      "just the operator (shall / may / shall not)")

    seen: dict[str, str] = {}
    dupes: list[str] = []
    for k, v in comps.items():
        nv = norm(v)
        if not nv:
            continue
        if nv in seen:
            dupes.append(f"{seen[nv]} and {k}")
        seen[nv] = k
    if dupes:
        issues.append(f"the same span is filed under {'; '.join(dupes)}")

    aim = norm(comps.get("I") or comps.get("F"))
    actor = norm(comps.get("A") or comps.get("E"))
    return {
        "statement_type": stype,
        "issues": issues,
        "hard_violation": bool(issues),
        "non_verbatim": bool(non_verbatim),
        "missing_necessary": bool(missing),
        "deontic_malformed": not d_ok,
        "duplicate_spans": bool(dupes),
        "aim_verbal": bool(aim) and aim.split()[0] not in {
            "the", "a", "an", "any", "such", "this", "that", "these", "those"},
        "actor_abstract": bool(re.match(
            r"^(the\s+)?(processing|purpose|basis|provision|section|article|"
            r"paragraph|decision|complaint|response|procedure|dispute|policy|"
            r"rule|law|act|regulation|information|data|notice|fee|evidence|"
            r"document|request|application|proceeding)\b", actor)),
        "has_actor": bool(actor),
    }

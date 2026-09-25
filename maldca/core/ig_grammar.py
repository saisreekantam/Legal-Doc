# core/ig_grammar.py — Institutional Grammar 2.0 (IG 2.0) schema
#
# Encodes the coding rules from Frantz, Siddiki & Rizo, "IG 2.0 Quick
# Reference Guide" (2022), https://institutionalgrammar.org — as structured
# Python data (component definitions, symbol legend, nesting rules, decision
# heuristics, few-shot examples) so the IG Agent's LLM prompts stay anchored
# to the actual codebook rather than an LLM's prior notion of "legal parsing".
#
# Coding level targeted: IG Core (the base level — human-readable, captures
# the necessary/sufficient syntactic components without the sub-typed
# annotations of IG Extended/Logico). Context subtypes (temporal, spatial,
# ...) are included for reference and light tagging, not full IG Logico
# semantic annotation.

# ─────────────────────────────────────────────────────────────────────────────
# Statement types
# ─────────────────────────────────────────────────────────────────────────────

STATEMENT_TYPES = ["regulative", "constitutive"]

# IG 2.0's own theory only names two statement forms (regulative/constitutive).
# In practice, statutory text also contains clauses that mix both (a single
# sentence that both compels an actor AND defines/parameterizes an entity)
# or that carry no deontic/modal force at all (preambular purpose statements,
# pure explanatory/definitional asides). Forcing those into regulative or
# constitutive produces a missing-necessary-component false positive or a
# misleading fit. The agent is allowed two additional labels for such cases
# — they are NOT part of the IG 2.0 codebook, they are an escape hatch so
# the coder doesn't have to lie about the fit:
#   "hybrid"           — genuinely carries both regulative and constitutive
#                         force in one statement (both component sets may be
#                         populated).
#   "non_institutional" — no deontic/modal operator and nothing is being
#                         regulated or constituted (e.g. a bare statement of
#                         legislative purpose/intent). No necessary
#                         components are required for this label.
EXTENDED_STATEMENT_TYPES = STATEMENT_TYPES + ["hybrid", "non_institutional"]

# ─────────────────────────────────────────────────────────────────────────────
# Regulative statement components
# Necessary: Attributes, Aim, Deontic (a regulative statement without a
# deontic operator is not prescriptive — it is either constitutive or not
# an institutional statement at all).
# Sufficient (i.e. may be implicit/absent): Object, Context, Or else.
# ─────────────────────────────────────────────────────────────────────────────

REGULATIVE_COMPONENTS = {
    "A": {
        "name": "Attributes",
        "necessary": True,
        "desc": (
            "The actor (individual or corporate) who carries out, or is "
            "expected to/not to carry out, the action indicated by Aim."
        ),
    },
    "D": {
        "name": "Deontic",
        "necessary": True,
        "desc": (
            "Prescriptive operator defining the extent to which the "
            "statement's action is compelled, restrained, or discretionary. "
            "Canonical values: must (obligation — 'shall'), may "
            "(permission — 'may'/'is entitled to'), must not "
            "(prohibition — 'shall not'/'is prohibited from')."
        ),
    },
    "I": {
        "name": "Aim",
        "necessary": True,
        "desc": "The goal or action regulated by the statement (the main verb).",
    },
    "Bdir": {
        "name": "Direct Object",
        "necessary": False,
        "desc": "The entity a particular action is directly targeted at or affects.",
    },
    "Bind": {
        "name": "Indirect Object",
        "necessary": False,
        "desc": (
            "The entity indirectly affected by the action captured in Aim "
            "(e.g. a receiving party, a beneficiary)."
        ),
    },
    "Cac": {
        "name": "Context — Activation Condition",
        "necessary": False,
        "desc": (
            "Context clause that instantiates a discrete setting/event "
            "activating the statement AS A WHOLE (all non-context clauses "
            "together). Default when absent: 'under all conditions'."
        ),
    },
    "Cex": {
        "name": "Context — Execution Constraint",
        "necessary": False,
        "desc": (
            "Context clause that merely QUALIFIES the action/function within "
            "an already-activated statement (does not gate the whole "
            "statement). Default when absent: 'no constraints'."
        ),
    },
    "O": {
        "name": "Or else",
        "necessary": False,
        "desc": (
            "Consequence (incentivizing or punitive) attached to "
            "non-compliance with the statement. Represented via vertical "
            "nesting as a separate consequential statement."
        ),
    },
}

# ─────────────────────────────────────────────────────────────────────────────
# Constitutive statement components
# Necessary: Constituted Entity, Constitutive Function.
# Sufficient: Constituting Properties, Modal, Context, Or else.
# ─────────────────────────────────────────────────────────────────────────────

CONSTITUTIVE_COMPONENTS = {
    "E": {
        "name": "Constituted Entity",
        "necessary": True,
        "desc": "The entity being constituted, reconstituted, modified, or otherwise directly affected.",
    },
    "F": {
        "name": "Constitutive Function",
        "necessary": True,
        "desc": (
            "Expression that functionally links the Constituted Entity to "
            "the institutional setting (e.g. 'is established', 'consists of', "
            "'is responsible for', 'is defined as')."
        ),
    },
    "P": {
        "name": "Constituting Properties",
        "necessary": False,
        "desc": "Properties linked to the Constituted Entity as mediated by the Constitutive Function.",
    },
    "M": {
        "name": "Modal",
        "necessary": False,
        "desc": (
            "Operator signaling necessity or (im-)possibility of the "
            "constitution specified in the Constitutive Function "
            "(e.g. 'shall', 'may')."
        ),
    },
    "Cac": {
        "name": "Context — Activation Condition",
        "necessary": False,
        "desc": "Same definition as in regulative statements, applied to the constitutive statement as a whole.",
    },
    "Cex": {
        "name": "Context — Execution Constraint",
        "necessary": False,
        "desc": "Same definition as in regulative statements, qualifying the Constitutive Function only.",
    },
    "O": {
        "name": "Or else",
        "necessary": False,
        "desc": "Consequence associated with non-fulfilment of the Constitutive Function.",
    },
}

# ─────────────────────────────────────────────────────────────────────────────
# Deontic taxonomy — canonical values + common statutory phrasing
# ─────────────────────────────────────────────────────────────────────────────

DEONTIC_VALUES = {
    "must": ["shall", "must", "is required to", "is obligated to"],
    "may": ["may", "is entitled to", "is permitted to", "can"],
    "must not": ["shall not", "must not", "is prohibited from", "may not"],
}

# ─────────────────────────────────────────────────────────────────────────────
# Context taxonomy — subtypes for Cac/Cex clauses (IG 2.0 Codebook, abridged)
# Used for light tagging in the "context_type" field; not full IG Logico.
# ─────────────────────────────────────────────────────────────────────────────

CONTEXT_TAXONOMY = {
    "tmp": "Temporal — point in time, timeframe, or frequency ('starting Jan 1', 'annually')",
    "spt": "Spatial — location, direction, or path ('within the territory of India')",
    "dom": "Domain — a specified topical/activity realm ('in relation to digital personal data')",
    "ste": "State — a specific state or state transition ('where consent has been withdrawn')",
    "prc": "Procedural order — explicit/implied execution order ('upon receiving a request')",
    "met": "Method — manner or instrument by which the action is performed ('in such manner as may be prescribed')",
    "pur": "Purpose/Function — purpose or intent of the Aim ('for the purpose of processing')",
    "evt": "Observed state/event — a change in the environment triggering the statement ('in the event of a personal data breach')",
}

# ─────────────────────────────────────────────────────────────────────────────
# Nesting principles
# ─────────────────────────────────────────────────────────────────────────────

NESTING_RULES = """
Horizontal nesting: combine two or more ATOMIC statements that co-occur or
are alternatives, using AND (co-occurrence, both required), AND/OR
(inclusive disjunction, one or both), or XOR (exclusive disjunction, exactly
one). Use parentheses to signal precedence, e.g.:
  (Atomic1 AND Atomic2) XOR (Atomic3)

Vertical nesting: relates a leading (monitored) statement to one or more
Or-else (consequential) statements. The monitored statement's Or else
component is filled by a nested consequential statement, which may itself
carry further Or-else statements (2nd-order, 3rd-order, ...), e.g.:
  Monitored: "A must I Bdir"
  1st-order consequential (Or else of the above): "O must I2 Bdir2"
"""

# ─────────────────────────────────────────────────────────────────────────────
# Decision heuristics: Activation Condition vs Execution Constraint
# (from the Quick Reference Guide's "Decision Heuristics" page)
# ─────────────────────────────────────────────────────────────────────────────

CAC_VS_CEX_HEURISTIC = """
Treat a context clause as an ACTIVATION CONDITION (Cac) if it instantiates a
discrete setting or event that activates the statement's non-context clauses
AS A WHOLE — e.g. "Upon receiving final notice of non-compliance, ...",
"Starting Jan. 1st, ...", a change in the Attribute/actor performing the
action, or a change in the Object the action targets.

Treat it as an EXECUTION CONSTRAINT (Cex) if it merely QUALIFIES how the
already-activated action/function is carried out, without gating whether the
statement applies at all — e.g. "... in accordance with market rules",
"... in such manner as may be prescribed".

For constitutive statements: Cac if the clause instantiates a change in the
Entity being constituted; Cex if it qualifies the constituting properties
without changing whether the Entity is constituted.
"""

# ─────────────────────────────────────────────────────────────────────────────
# Few-shot examples — taken directly from the IG 2.0 Quick Reference Guide
# (organic-farming domain), used verbatim to anchor the LLM's notation style.
# ─────────────────────────────────────────────────────────────────────────────

FEW_SHOT_REGULATIVE = [
    {
        "text": "A(Certified) A(farmer) D(must) I(submit) Bdir(an organic systems plan) Cex(annually).",
        "source_sentence": "Certified farmers must submit an organic systems plan annually.",
        "note": "IG Core regulative. A,p(Certified) modifies Attribute farmer. Cex qualifies Aim frequency — 'annually' does not gate applicability, it qualifies execution.",
    },
    {
        "text": "A(Certifier) D(will) I(revoke) Bdir(organic certification) Cac(if a farmer violates code of conduct).",
        "source_sentence": "The Certifier will revoke organic certification if a farmer violates the code of conduct.",
        "note": "Cac here — the violation is a discrete triggering EVENT that activates the whole statement, not a manner qualifier.",
    },
    {
        "text": "A(Certifier) A(must not) I(approve) Bdir(applications) Cex(by offenders).",
        "source_sentence": "Certifiers must not approve applications by offenders.",
        "note": "Prohibitive deontic ('must not').",
    },
]

FEW_SHOT_CONSTITUTIVE = [
    {
        "text": "Cex(Starting January 1st,) E(the Department of Agriculture) F(is) P(the certifying authority), O(else E(the organic program) F(cannot be administered)).",
        "source_sentence": "Starting January 1, the Department of Agriculture is the certifying authority, or else the organic program cannot be administered.",
        "note": "Constitutive statement with vertical nesting: an Or-else consequential statement nested for non-fulfilment.",
    },
    {
        "text": "Cex(hereby) F(established) E,p(public) E(Food Security Advisory Board).",
        "source_sentence": "There is hereby established a public Food Security Advisory Board.",
        "note": "IG Core constitutive. F='established' functionally links E to the institutional setting. p(public) is a property of E.",
    },
]

# ─────────────────────────────────────────────────────────────────────────────
# Necessary-component validation
# ─────────────────────────────────────────────────────────────────────────────

def _is_filled(components: dict, symbol: str) -> bool:
    val = components.get(symbol)
    return bool(val) and not (isinstance(val, str) and not val.strip())


def missing_necessary_components(statement_type: str, components: dict) -> list[str]:
    """
    Return the list of missing NECESSARY component keys for a coded statement.
    components: dict of {symbol: value_or_None}, e.g. {"A": "...", "D": None, ...}

    "non_institutional" statements have no necessary components by design.
    "hybrid" statements must satisfy at least one side's necessary set
    (regulative OR constitutive) rather than both, since a hybrid may lean
    on either component set to carry its institutional force.
    """
    if statement_type == "regulative":
        schema = REGULATIVE_COMPONENTS
    elif statement_type == "constitutive":
        schema = CONSTITUTIVE_COMPONENTS
    elif statement_type == "non_institutional":
        return []
    elif statement_type == "hybrid":
        missing_reg = [s for s, m in REGULATIVE_COMPONENTS.items() if m["necessary"] and not _is_filled(components, s)]
        missing_con = [s for s, m in CONSTITUTIVE_COMPONENTS.items() if m["necessary"] and not _is_filled(components, s)]
        return missing_reg if len(missing_reg) <= len(missing_con) else missing_con
    else:
        return [f"unknown_statement_type:{statement_type}"]

    missing = []
    for symbol, meta in schema.items():
        if not meta["necessary"]:
            continue
        if not _is_filled(components, symbol):
            missing.append(symbol)
    return missing

# agents/ig_agent.py — Institutional Grammar 2.0 Coding Agent
#
# Codes statutory text into IG 2.0 Core notation (Frantz, Siddiki & Rizo,
# "Institutional Grammar 2.0 Quick Reference Guide", 2022).
#
# This is the first piece of MALDCA's generalization beyond NDRP/UDRP into
# arbitrary regulatory text — starting with cyber law (India's Digital
# Personal Data Protection Act, 2023). The original MALDCA brief explicitly
# deferred an IG Agent ("no ADICO-annotated ground truth exists for
# UDRP/NDRP" — see MALDCA_ClaudeCode_Brief.md §14) because NF was computed
# via a cheap deontic keyword counter instead. This agent is that deferred
# work, built for a domain where full institutional-statement decomposition
# is the actual analytical target, not just a proxy feature.
#
# Pipeline:
#   1. segment_section()               — deterministic regex split on
#                                         top-level numbered subsections.
#                                         Lettered/roman sub-clauses are left
#                                         attached; the LLM resolves any
#                                         horizontal nesting inside them.
#   2. IGCodingAgent.code_chunk()       — one LLM call per subsection,
#                                         grounded in core/ig_grammar.py's
#                                         component rules, decision
#                                         heuristics, and few-shot examples.
#   3. IGCodingAgent._validate()        — necessary-component check per
#                                         IG 2.0 rules (core/ig_grammar.py).
#   4. render_report()                  — human-readable IG Core coding
#                                         sheet (markdown).
#
# LLM: qwen3:14b via Ollama (core/llm.py) — same backend as the rest of
# MALDCA's attribute extraction and reasoning agents.

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Optional

from core.ig_grammar import (
    REGULATIVE_COMPONENTS,
    CONSTITUTIVE_COMPONENTS,
    DEONTIC_VALUES,
    CONTEXT_TAXONOMY,
    NESTING_RULES,
    CAC_VS_CEX_HEURISTIC,
    FEW_SHOT_REGULATIVE,
    FEW_SHOT_CONSTITUTIVE,
    missing_necessary_components,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Segmentation
# ─────────────────────────────────────────────────────────────────────────────

# Matches a top-level numbered subsection marker — "(1)", "(2)", ... — at the
# start of a sentence (preceded by start-of-text, ". ", or a newline; followed
# by a capital letter). Deliberately digit-only: lettered "(a)" and roman
# "(i)" sub-clause markers are NOT split on here, since in statutory drafting
# they usually form part of a single institutional statement whose internal
# AND/OR/XOR structure is resolved by the LLM (horizontal nesting), not by
# the segmenter. This also avoids mis-splitting on backreferences like
# "sub-sections (1) and (3)" which are followed by a lowercase word.
SUBSECTION_RE = re.compile(r"(?:(?<=^)|(?<=\.\s)|(?<=\n))\((\d+)\)\s+(?=[A-Z])")


@dataclass
class StatuteChunk:
    chunk_id: str      # e.g. "9(1)"
    text: str


def segment_section(section_text: str, section_label: str) -> list[StatuteChunk]:
    """
    Split a statute section into top-level numbered-subsection chunks.
    Falls back to treating the whole section as one chunk if no digit-marker
    subsections are found (e.g. a single-sentence, unnumbered section).
    """
    text = section_text.strip()
    matches = list(SUBSECTION_RE.finditer(text))
    if not matches:
        return [StatuteChunk(chunk_id=section_label, text=text)]

    chunks = []
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sub_id = m.group(1)
        chunk_text = text[start:end].strip()
        chunks.append(StatuteChunk(chunk_id=f"{section_label}({sub_id})", text=chunk_text))
    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# Prompt construction
# ─────────────────────────────────────────────────────────────────────────────

def _rules_block() -> str:
    reg_lines = "\n".join(
        f"  {sym} = {meta['name']} "
        f"[{'NECESSARY' if meta['necessary'] else 'optional'}] — {meta['desc']}"
        for sym, meta in REGULATIVE_COMPONENTS.items()
    )
    con_lines = "\n".join(
        f"  {sym} = {meta['name']} "
        f"[{'NECESSARY' if meta['necessary'] else 'optional'}] — {meta['desc']}"
        for sym, meta in CONSTITUTIVE_COMPONENTS.items()
    )
    deontic_lines = "\n".join(
        f"  {val}: e.g. {', '.join(phrases)}" for val, phrases in DEONTIC_VALUES.items()
    )
    context_lines = "\n".join(f"  {k}: {v}" for k, v in CONTEXT_TAXONOMY.items())

    return f"""INSTITUTIONAL GRAMMAR 2.0 — CODING RULES (Frantz, Siddiki & Rizo 2022)

An institutional statement is REGULATIVE (prescribes action for an actor) or
CONSTITUTIVE (defines/parameterizes a feature of the institutional system).

REGULATIVE STATEMENT COMPONENTS:
{reg_lines}

CONSTITUTIVE STATEMENT COMPONENTS:
{con_lines}

DEONTIC / MODAL VALUES:
{deontic_lines}

CONTEXT SUBTYPES (tag Cac/Cex clauses with these where clear; else omit):
{context_lines}

{CAC_VS_CEX_HEURISTIC.strip()}

{NESTING_RULES.strip()}"""


def _few_shot_block() -> str:
    reg = "\n".join(
        f'  Source: "{ex["source_sentence"]}"\n  Notation: {ex["text"]}\n  Note: {ex["note"]}'
        for ex in FEW_SHOT_REGULATIVE
    )
    con = "\n".join(
        f'  Source: "{ex["source_sentence"]}"\n  Notation: {ex["text"]}\n  Note: {ex["note"]}'
        for ex in FEW_SHOT_CONSTITUTIVE
    )
    return f"REGULATIVE EXAMPLES:\n{reg}\n\nCONSTITUTIVE EXAMPLES:\n{con}"


CODING_PROMPT_TEMPLATE = """You are an expert institutional-grammar coder applying the Institutional Grammar 2.0 (IG 2.0) codebook to statutory legal text. Code at the IG CORE level: human-readable, capturing the syntactic components without deep semantic sub-typing.

{rules}

{few_shots}

TASK:
Read the statute clause below (id: {chunk_id}) and produce its IG Core coding.

RULES FOR THIS TASK:
- If the clause contains two or more independent regulative or constitutive
  statements that should be horizontally nested (a clear AND / AND-OR / XOR
  combination of clauses, e.g. distinct Aims joined by "and", or alternative
  Objects/Aims under a shared Attribute joined by "or"), return one entry
  per atomic statement in "statements", and describe the combination in
  "horizontal_nesting" using the atomic statement_ids, e.g.
  "{chunk_id}.1 AND {chunk_id}.2".
- Distinguish that AND/OR case from a lettered list that instead names
  ALTERNATIVE CONDITIONS feeding into ONE shared consequent statement (e.g.
  "Where X is likely to be (a) ... ; or (b) ..., the Actor shall Aim").
  That pattern is a SINGLE atomic statement whose Cac is the OR-combination
  of (a) and (b), not two separate atomic statements — set Cac to something
  like "(likely to be used to make a decision that affects the Data
  Principal) OR (disclosed to another Data Fiduciary)" and keep one entry
  in "statements".
- When a lettered list under a shared condition IS split into separate
  horizontally-nested atomic statements (the AND case above), give EACH
  atomic statement ONLY its own lettered clause's condition in Cac — do not
  let one statement's Cac/Cex absorb the other statement's lettered clause
  text. A trailing qualifier shared by the whole list (e.g. "for such time
  period as may be prescribed") belongs in Cex on each atomic statement that
  it actually qualifies, not appended only to one of them.
- If the clause is a single atomic statement, return exactly one entry.
- If the clause references another subsection of this same section (e.g.
  "the provisions of sub-sections (1) and (3) shall not apply..."), set
  "cross_references" to the referenced subsection ids (e.g. ["9(1)", "9(3)"])
  and "cross_reference_relation" to one of: "exception", "exemption",
  "extends", "definition_reference", "other".
- For each atomic statement, fill every applicable component with the EXACT
  supporting text span (verbatim substring of the clause) — do not
  paraphrase. Use null for components that are absent.
- statement_type is NOT limited to a forced binary choice between
  "regulative" and "constitutive". Use whichever of these four fits best:
    "regulative"        — prescribes action for an actor (needs Deontic).
    "constitutive"       — defines/parameterizes a feature of the system
                           (needs Modal).
    "hybrid"             — the SAME statement genuinely carries both
                           regulative and constitutive force at once (e.g.
                           it both defines an entity's status AND compels an
                           actor to act on that status in one sentence).
                           Populate whichever component sets apply from both
                           schemas.
    "non_institutional"  — the clause has no deontic/modal operator and
                           regulates nothing and constitutes nothing (e.g. a
                           bare recital of legislative purpose, a pure
                           procedural aside). Do not force a Deontic/Modal
                           onto text that does not carry one. Populate only
                           the components that genuinely apply (often just a
                           free-text summary belongs in "notation").
  Do not default to "regulative" just because the clause contains "shall" in
  a loosely related part of the sentence, and do not force a clause into
  "constitutive" just to satisfy the Modal requirement — if in doubt, use
  "hybrid" or "non_institutional" and explain the call in "reasoning".
- Deontic (D) for regulative statements, or Modal (M) for constitutive
  statements, is a NECESSARY component in IG 2.0 for THOSE two types — but
  it is only necessary because the type was correctly regulative/
  constitutive to begin with. Do not manufacture a deontic value; if none is
  genuinely present, that is itself evidence the statement is
  "non_institutional" or "hybrid" rather than pure regulative/constitutive.
- "reasoning": for every atomic statement, give a short chain-of-reasoning
  (2-5 sentences) explaining: (a) why you chose this statement_type over the
  alternatives, (b) why you drew the Cac vs Cex boundary where you did (or
  why there is none), (c) any non-obvious component assignment or judgment
  call you made (e.g. why text went into Bdir vs Bind, why a lettered list
  was or wasn't split into horizontal nesting). Write it so a human auditor
  who has never seen the clause can verify your coding decision — do not
  just restate the notation in prose.
- SCAN THE FULL CLAUSE for a temporal/conditional subordinate clause — one
  starting with words like "before", "after", "upon", "if", "when", "in the
  event", "where" — even if it is embedded in the MIDDLE of the sentence
  rather than at the start. If such a clause gates whether the statement
  applies at all, it MUST be captured as Cac. Do not drop it just because it
  is not adjacent to the main verb.
- A clause whose GRAMMATICAL SUBJECT is itself a PROVISION, SECTION, or
  SUB-SECTION (e.g. "the provisions of sub-section (1) shall not apply
  to...", "this section does not apply where...") is a CONSTITUTIVE
  statement about the scope/applicability of another institutional
  statement — code it as constitutive with E = the referenced provision(s),
  F = the applicability function, Cex/Cac = the qualifying conditions. Do
  NOT force it into a regulative statement with a missing Attribute.
  CONTRAST: if the grammatical subject is an ACTOR (a person, body, or
  organization — e.g. "The Central Government may notify...", "A Data
  Fiduciary shall...") who performs an action, it stays REGULATIVE with
  that actor as Attribute, even if the action's object concerns granting an
  exemption or referencing another sub-section's applicability. The
  constitutive/disapplication rule above applies only when no actor is
  performing the action — only a provision's own scope is being stated.
- Build "notation" as a single canonical IG Core string using symbol(value)
  syntax exactly like the examples above, concatenating components in the
  order A/D/I/Bdir/Bind/Cac/Cex/O (regulative) or E/F/P/M/Cac/Cex/O
  (constitutive) — omit components that are null.

STATUTE CLAUSE ({chunk_id}):
\"\"\"{clause_text}\"\"\"

Respond with valid JSON ONLY, this exact structure:
{{
  "chunk_id": "{chunk_id}",
  "cross_references": [],
  "cross_reference_relation": null,
  "horizontal_nesting": null,
  "statements": [
    {{
      "statement_id": "{chunk_id}.1",
      "statement_type": "regulative | constitutive | hybrid | non_institutional",
      "components": {{
        "A": null, "D": null, "I": null, "Bdir": null, "Bind": null,
        "Cac": null, "Cex": null, "O": null,
        "E": null, "F": null, "P": null, "M": null
      }},
      "context_type": null,
      "notation": "",
      "reasoning": "",
      "confidence": "high"
    }}
  ]
}}
Populate components relevant to the statement's actual type — regulative uses A/D/I/Bdir/Bind/Cac/Cex/O; constitutive uses E/F/P/M/Cac/Cex/O; hybrid may use both sets; non_institutional may leave most null — set the rest to null. confidence is one of "high"/"medium"/"low"."""


# ─────────────────────────────────────────────────────────────────────────────
# IG Coding Agent
# ─────────────────────────────────────────────────────────────────────────────

class IGCodingAgent:
    """
    Codes statutory sections into IG 2.0 Core notation, one LLM call per
    top-level numbered subsection.
    """

    def code_chunk(self, chunk: StatuteChunk, client) -> dict:
        prompt = CODING_PROMPT_TEMPLATE.format(
            rules=_rules_block(),
            few_shots=_few_shot_block(),
            chunk_id=chunk.chunk_id,
            clause_text=chunk.text,
        )
        result = client.generate_json(prompt)
        if result is None:
            logger.error("IG coding failed for %s — no parseable JSON", chunk.chunk_id)
            return {
                "chunk_id": chunk.chunk_id,
                "source_text": chunk.text,
                "error": "llm_generation_failed",
                "statements": [],
            }
        result["source_text"] = chunk.text
        return result

    def code_section(
        self,
        section_text: str,
        section_label: str,
        client: Optional[Any] = None,
    ) -> dict:
        """
        Code every subsection of a statute section.
        Returns {"section_label": ..., "chunks": [per-chunk coding results]}.
        """
        if client is None:
            from core.llm import get_llm_client
            client = get_llm_client()

        chunks = segment_section(section_text, section_label)
        logger.info(
            "IG Agent: section %s segmented into %d chunk(s): %s",
            section_label, len(chunks), [c.chunk_id for c in chunks],
        )

        results = []
        for chunk in chunks:
            logger.info("Coding %s (%d chars)…", chunk.chunk_id, len(chunk.text))
            coded = self.code_chunk(chunk, client)
            coded["validation_flags"] = self._validate(coded)
            results.append(coded)

        return {"section_label": section_label, "chunks": results}

    @staticmethod
    def _validate(coded: dict) -> list[dict]:
        """Check necessary-component completeness for every atomic statement."""
        flags = []
        for stmt in coded.get("statements", []):
            stype = stmt.get("statement_type", "")
            comps = stmt.get("components", {}) or {}
            missing = missing_necessary_components(stype, comps)
            if missing:
                flags.append({
                    "statement_id": stmt.get("statement_id"),
                    "issue": "missing_necessary_component",
                    "missing": missing,
                })
            if not stmt.get("notation", "").strip():
                flags.append({
                    "statement_id": stmt.get("statement_id"),
                    "issue": "empty_notation",
                })
        return flags


# ─────────────────────────────────────────────────────────────────────────────
# Report rendering
# ─────────────────────────────────────────────────────────────────────────────

def render_report(section_result: dict) -> str:
    """Render a human-readable IG Core coding sheet (markdown) for a section."""
    label = section_result.get("section_label", "?")
    lines = [
        f"# IG 2.0 Core Coding — Section {label}",
        "",
    ]

    total_statements = 0
    total_flags = 0

    for chunk in section_result.get("chunks", []):
        chunk_id = chunk.get("chunk_id", "?")
        lines.append(f"## {chunk_id}")
        lines.append("")
        lines.append(f"> {chunk.get('source_text', '').strip()}")
        lines.append("")

        if chunk.get("error"):
            lines.append(f"**ERROR:** {chunk['error']}")
            lines.append("")
            continue

        xrefs = chunk.get("cross_references") or []
        if xrefs:
            rel = chunk.get("cross_reference_relation") or "other"
            lines.append(f"**Cross-references:** {', '.join(xrefs)}  (_relation: {rel}_)")
            lines.append("")

        nesting = chunk.get("horizontal_nesting")
        if nesting:
            lines.append(f"**Horizontal nesting:** {nesting}")
            lines.append("")

        for stmt in chunk.get("statements", []):
            total_statements += 1
            sid = stmt.get("statement_id", "?")
            stype = stmt.get("statement_type", "?")
            conf = stmt.get("confidence", "?")
            lines.append(f"**{sid}** — _{stype}_ (confidence: {conf})")
            lines.append("")
            lines.append(f"`{stmt.get('notation', '').strip()}`")
            lines.append("")

            comps = stmt.get("components", {}) or {}
            if stype == "regulative":
                schema = REGULATIVE_COMPONENTS
            elif stype == "constitutive":
                schema = CONSTITUTIVE_COMPONENTS
            else:
                schema = {**REGULATIVE_COMPONENTS, **CONSTITUTIVE_COMPONENTS}
            rows = [(sym, meta["name"], comps.get(sym)) for sym, meta in schema.items()]
            populated = [r for r in rows if r[2]]
            if populated:
                lines.append("| Symbol | Component | Text |")
                lines.append("|---|---|---|")
                for sym, name, val in populated:
                    val_clean = str(val).replace("|", "\\|")
                    lines.append(f"| {sym} | {name} | {val_clean} |")
                lines.append("")

            ctx_type = stmt.get("context_type")
            if ctx_type:
                if isinstance(ctx_type, dict):
                    ctx_str = ", ".join(f"{k}={v}" for k, v in ctx_type.items())
                else:
                    ctx_str = str(ctx_type)
                lines.append(f"_Context subtype: {ctx_str}_")
                lines.append("")

            reasoning = stmt.get("reasoning")
            if reasoning:
                lines.append(f"**Reasoning:** {reasoning}")
                lines.append("")

        flags = chunk.get("validation_flags") or []
        if flags:
            total_flags += len(flags)
            lines.append("**Validation flags:**")
            for f in flags:
                lines.append(f"- {f.get('statement_id')}: {f.get('issue')} {f.get('missing', '')}")
            lines.append("")

        lines.append("---")
        lines.append("")

    lines.insert(1, f"_{total_statements} atomic statement(s) coded, {total_flags} validation flag(s)._")
    lines.insert(2, "")

    return "\n".join(lines)

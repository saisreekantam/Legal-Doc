# iggen/agents/ig_coder.py — Agent 3 (TIER 1): provisions -> IG 2.0 statements.
#
# This is the universal layer. Every regulatory sentence in every legal system
# decomposes into the same components (Frantz, Siddiki & Rizo 2022):
#
#   regulative    A(actor) D(deontic) I(aim) Bdir/Bind(objects) Cac/Cex(context) O(or else)
#   constitutive  E(entity) F(function) P(properties) M(modal) Cac/Cex O
#
# No domain vocabulary appears in this module or its prompt. The same code
# runs on a domain-name dispute policy, a data-protection statute, or a
# procurement regulation.
#
# Differences from maldca/agents/ig_agent.py (which this supersedes for
# corpus-scale use):
#   * batches several provisions per LLM call, with per-provision retry for
#     any the model drops, and per-provision content-addressed caching
#   * screens out provisions that cannot contain an institutional statement
#     before spending inference on them
#   * emits normalized deontic force / actor / function phrase, which is what
#     Tier 2 induction clusters on

from __future__ import annotations

import logging
import re
import time
from typing import Iterable, Optional

from iggen.config import (
    CODER_PROMPT_VERSION,
    CODING_BATCH_CHARS,
    CODING_BATCH_MAX_PROVISIONS,
)
from iggen.core.cache import Cache
from iggen.core.ig_rules import check_statement, repair_statement
from iggen.core.schema import (
    DEONTIC_NONE,
    Provision,
    Statement,
    build_function_phrase,
    normalize_deontic,
)

logger = logging.getLogger(__name__)

# ── Pre-screen ───────────────────────────────────────────────────────────────
# IG 2.0 makes Deontic necessary for regulative statements and Modal necessary
# for constitutive ones. A provision containing neither a modal operator nor a
# definitional verb therefore cannot yield an institutional statement, and can
# be skipped without loss. This is a rule of the grammar, not of the domain --
# it is what filters out scraped page navigation, tables of contents and
# preambular recitals, which is most of what ingestion cannot remove.
#
# The screen is an inference-saving optimisation, never a decision: anything
# it wrongly drops would surface downstream as institutional ABSENCE, which is
# this pipeline's most load-bearing signal. It therefore (a) covers the modal
# systems of the major legal-drafting languages, not just English, and (b)
# fails open per document -- see `screen_document`.
_MODAL_PATTERNS = [
    # English
    r"shall|must|may|can|will|should|ought|require[sd]?|oblig\w*|entitled|"
    r"permitted|prohibit\w*|forbid\w*|responsible|liable|"
    r"means|refers?\s+to|defined|deemed|constitutes?|consists?\s+of|shall\s+be",
    # German / Dutch
    r"muss|müssen|soll|sollen|darf|dürfen|kann|können|verpflichtet|berechtigt|"
    r"untersagt|bedeutet|gilt\s+als|ist\s+zu|hat\s+zu|"
    r"moet|moeten|mag|mogen|dient|betekent|wordt\s+verstaan",
    # French / Italian / Spanish / Portuguese
    r"doit|doivent|peut|peuvent|est\s+tenu|sont\s+tenus|signifie|désigne|"
    r"deve|devono|può|possono|significa|"
    r"debe|deben|deberá|podrá|puede|pueden|"
    r"pode|podem|devem",
    # Polish / Turkish / Nordic
    r"musi|może|powinien|oznacza|"
    r"zorunda\w*|gerekir|edebilir|hakkına\s+sahip|"
    r"skal|kan|må|ska|tulee|voi",
]
_MODAL_RE = re.compile(r"\b(?:" + "|".join(_MODAL_PATTERNS) + r")\b", re.IGNORECASE)

# Needs at least this much text to be a provision rather than a fragment.
_MIN_SCREEN_CHARS = 60

# If a document's pass rate falls below this, the screen is assumed to have
# missed the document's modal system (an unlisted language, or unusual
# drafting) and is disabled for that document.
SCREEN_FAIL_OPEN_RATE = 0.15


def is_institutional_candidate(text: str) -> bool:
    """True if the provision could contain an IG institutional statement."""
    if len(text.strip()) < _MIN_SCREEN_CHARS:
        return False
    return bool(_MODAL_RE.search(text))


def screen_document(provisions: list[Provision]) -> list[Provision]:
    """
    Apply the institutional screen to one document, failing open.

    A pass rate under SCREEN_FAIL_OPEN_RATE means the screen -- not the
    document -- is at fault, so everything long enough to be a provision is
    coded instead. Dropping a whole document silently would report it as
    having no institutions at all, which is a far worse error than spending
    extra inference on it.
    """
    long_enough = [p for p in provisions if len(p.text.strip()) >= _MIN_SCREEN_CHARS]
    if not long_enough:
        return []

    kept = [p for p in long_enough if is_institutional_candidate(p.text)]
    rate = len(kept) / len(long_enough)
    if rate < SCREEN_FAIL_OPEN_RATE:
        logger.warning(
            "Coder: screen kept only %d/%d provisions of %s (%.0f%%) — assuming an "
            "unrecognized modal system and coding all of them",
            len(kept), len(long_enough), long_enough[0].doc_id, rate * 100,
        )
        return long_enough
    return kept


# ── Prompt ───────────────────────────────────────────────────────────────────

_PROMPT = """You are an expert institutional-grammar coder applying the Institutional Grammar 2.0 codebook (Frantz, Siddiki & Rizo 2022) at the IG CORE level.

An institutional statement is one of:
  regulative       - prescribes action for an actor. Components:
                       A    Attributes       the actor who acts (NECESSARY)
                       D    Deontic          shall / must / may / shall not (NECESSARY)
                       I    Aim              the regulated action, main verb (NECESSARY)
                       Bdir Direct Object    entity the action targets
                       Bind Indirect Object  entity indirectly affected
                       Cac  Activation Cond. condition gating whether the statement applies at all
                       Cex  Execution Constr.qualifier on how the action is performed
                       O    Or else          consequence of non-compliance
  constitutive     - defines or parameterizes a feature of the institutional system. Components:
                       E    Constituted Entity    (NECESSARY)
                       F    Constitutive Function (NECESSARY)
                       P    Constituting Properties
                       M    Modal
                       Cac / Cex / O as above
  hybrid           - genuinely carries both forces in one statement
  non_institutional- no deontic/modal force and nothing regulated or constituted
                     (headings, page navigation, recitals of purpose, tables of
                     contents). Use this freely - do NOT invent a deontic to
                     force a fit.

CODING RULES

*** THE TWO RULES MOST OFTEN BROKEN — READ THESE FIRST ***

(1) EVERY component value must be a VERBATIM, CONTIGUOUS QUOTATION from the
    provision text. Copy the characters exactly. Do not paraphrase, do not
    normalise a verb to its infinitive, do not invent a phrase that captures
    the meaning. If the provision says "There are no fees payable by the
    Respondent", you may NOT write "are not obliged" — that phrase is not in
    the text. If no exact span fits a component, leave that component null.

(2) D (Deontic) is the OPERATOR ALONE — one or two words: shall / must / may /
    shall not / may not / must not. It is NOT the predicate and NOT a clause.
      WRONG: D = "must publish on its website"   RIGHT: D = "must", I = "publish on its website"
      WRONG: D = "is administered by"            RIGHT: D = null (no operator present)
      WRONG: D = "does not prevent either party from"   RIGHT: D = null
    If the sentence carries no modal operator, set D to null and reconsider
    whether the statement is really regulative.

*** END OF THE TWO CRITICAL RULES ***

- Extract component values as VERBATIM spans of the provision text. Never paraphrase.
- A provision may contain several atomic statements. Emit one entry per atomic
  statement. A lettered list of ALTERNATIVE CONDITIONS feeding one consequent is
  ONE statement whose Cac is the OR-combination, not several statements.
- Negation is decisive: "shall not" / "may not" / "is prohibited from" must be
  captured in D exactly as written. Never record it as "shall".
- A clause whose grammatical subject is a PROVISION ("sub-section (2) shall not
  apply where...") is constitutive: E = the referenced provision, F = the
  applicability function. A clause whose subject is an ACTOR stays regulative.
- Scan the WHOLE provision for a gating condition ("if", "where", "upon",
  "before", "after", "in the event") even mid-sentence, and put it in Cac.
- Use null for absent components.

PROVISIONS TO CODE:
{provisions}

Respond with valid JSON only:
{{
  "codings": [
    {{
      "provision_id": "<exact id given above>",
      "statements": [
        {{
          "statement_type": "regulative|constitutive|hybrid|non_institutional",
          "components": {{"A":null,"D":null,"I":null,"Bdir":null,"Bind":null,
                          "Cac":null,"Cex":null,"O":null,
                          "E":null,"F":null,"P":null,"M":null}},
          "notation": "",
          "confidence": "high|medium|low"
        }}
      ]
    }}
  ]
}}
Emit one "codings" entry for EVERY provision id listed above, in order."""


def _format_provisions(batch: list[Provision]) -> str:
    return "\n\n".join(
        f'--- provision_id: {p.provision_id} ---\n"""{p.text.strip()}"""' for p in batch
    )


# ── Normalization ────────────────────────────────────────────────────────────

_ARTICLE_RE = re.compile(r"^(the|a|an|any|each|every|all|such)\s+", re.IGNORECASE)


def normalize_actor(raw: Optional[str]) -> str:
    """
    Light normalization of an actor span: strip leading articles and
    trailing qualifiers, collapse whitespace, lowercase.

    Deliberately shallow -- cross-document actor identity ("Complainant" vs
    "the complaining party") is resolved by embedding similarity in
    agents/compare.py, not by a synonym list, which would be domain knowledge.
    """
    if not raw:
        return ""
    text = " ".join(str(raw).split()).strip(" .,;:\"'")
    text = _ARTICLE_RE.sub("", text)
    # Drop a trailing relative clause or appositive: "Provider, who is
    # appointed under paragraph 4" -> "Provider". Splitting on the comma
    # itself (not just " , ") matters, since the comma binds to the noun.
    text = re.split(r"\s*,\s*|\s+(?:who|which|that)\s", text, maxsplit=1)[0]
    return text.strip(" .,;:\"'").lower()


def _statement_deontic(components: dict, statement_type: str) -> str:
    """
    Normalized deontic force. Regulative statements carry it in D,
    constitutive in M; if the slot is empty, fall back to scanning the Aim /
    Function span, where coders sometimes absorb the modal ("shall ensure").
    """
    primary = components.get("M") if statement_type == "constitutive" else components.get("D")
    force = normalize_deontic(primary)
    if force != DEONTIC_NONE:
        return force
    fallback = components.get("I") or components.get("F")
    return normalize_deontic(fallback)


def _to_statements(
    provision: Provision, coding: dict, seq_start: int = 1
) -> list[Statement]:
    out: list[Statement] = []
    raw_list = coding.get("statements") or []
    if not isinstance(raw_list, list):
        raw_list = []
    raw_list = [r for r in raw_list if isinstance(r, dict)]
    for i, raw in enumerate(raw_list, start=seq_start):
        comps = raw.get("components") if isinstance(raw.get("components"), dict) else {}
        comps = {k: (v.strip() if isinstance(v, str) and v.strip() else None)
                 for k, v in comps.items()}
        stype = (raw.get("statement_type") or "non_institutional").strip().lower()
        if stype not in ("regulative", "constitutive", "hybrid", "non_institutional"):
            stype = "non_institutional"

        phrase = build_function_phrase(comps, stype)
        out.append(
            Statement(
                statement_id=f"{provision.provision_id}.s{i}",
                doc_id=provision.doc_id,
                provision_id=provision.provision_id,
                statement_type=stype,
                components=comps,
                deontic=_statement_deontic(comps, stype),
                # Constitutive statements get no actor: their E is the entity
                # being defined, not a party that acts, and it already carries
                # the clustering key (see schema.build_function_phrase). An
                # empty actor makes Comparator.actor_agreement neutral rather
                # than penalising definitions for naming different subjects.
                actor="" if stype == "constitutive" else normalize_actor(comps.get("A")),
                function_phrase=phrase,
                notation=(raw.get("notation") or "").strip(),
                confidence=(raw.get("confidence") or "medium").strip().lower(),
                source_text=provision.text,
            )
        )
    return out


# ── Agent ────────────────────────────────────────────────────────────────────

_RETRY_PROMPT = """Your previous IG 2.0 coding of this provision broke the coding rules.

PROVISION ({chunk_id}):
\"\"\"{clause_text}\"\"\"

YOUR PREVIOUS ANSWER:
{previous}

RULE VIOLATIONS THAT MUST BE FIXED:
{violations}

Re-code the provision. Remember:
- every component value must be a VERBATIM contiguous quotation from the
  provision above — copy the exact characters, never paraphrase;
- D is the bare operator only (shall / may / shall not), never a clause or a
  predicate; if no modal operator appears in the text, set D to null;
- a regulative statement needs A, D and I; a constitutive statement needs E
  and F. If you cannot fill them from exact spans, the statement type is
  probably wrong.

Respond with valid JSON only, in the same structure as before:
{{"codings": [{{"provision_id": "{chunk_id}", "statements": [...]}}]}}"""


class IGCoder:
    """Codes provisions into IG 2.0 statements, batched, validated and cached."""

    def __init__(
        self,
        client=None,
        cache: Optional[Cache] = None,
        prompt_version: str = CODER_PROMPT_VERSION,
    ):
        self._client = client
        self.cache = cache
        self.prompt_version = prompt_version
        self.stats = {
            "provisions_seen": 0,
            "provisions_screened_out": 0,
            "cache_hits": 0,
            "llm_calls": 0,
            "retries": 0,
            "failures": 0,
            # conformance gate
            "statements_repaired": 0,
            "conformance_retries": 0,
            "provisions_clean_first_try": 0,
            "provisions_clean_after_retry": 0,
            "provisions_with_residual_violations": 0,
            "residual_violations": 0,
            "retries_rejected_statement_loss": 0,
            "malformed_statements": 0,
        }

    @property
    def client(self):
        if self._client is None:
            from iggen.core.llmclient import get_client
            self._client = get_client()
        return self._client

    @property
    def _model_name(self) -> str:
        return getattr(self.client, "model", "unknown")

    # ── batching ─────────────────────────────────────────────────────────────

    @staticmethod
    def _batches(provisions: list[Provision]) -> Iterable[list[Provision]]:
        batch: list[Provision] = []
        size = 0
        for p in provisions:
            n = len(p.text)
            if batch and (size + n > CODING_BATCH_CHARS or len(batch) >= CODING_BATCH_MAX_PROVISIONS):
                yield batch
                batch, size = [], 0
            batch.append(p)
            size += n
        if batch:
            yield batch

    def _call(self, batch: list[Provision]) -> dict[str, dict]:
        """One LLM call. Returns {provision_id: coding_dict} for what came back."""
        prompt = _PROMPT.format(provisions=_format_provisions(batch))
        self.stats["llm_calls"] += 1
        result = self.client.generate_json(prompt)
        if not result:
            return {}

        codings = result.get("codings")
        if codings is None and "statements" in result and len(batch) == 1:
            # Model answered in single-provision form; accept it.
            codings = [{"provision_id": batch[0].provision_id, **result}]
        if not isinstance(codings, list):
            return {}

        valid_ids = {p.provision_id for p in batch}
        out: dict[str, dict] = {}
        for entry in codings:
            if not isinstance(entry, dict):
                continue
            pid = str(entry.get("provision_id", "")).strip()
            if pid in valid_ids:
                out[pid] = entry
        return out

    # ── main entry ───────────────────────────────────────────────────────────

    def _conform(self, provision: Provision, coding: dict,
                 count: bool = True) -> tuple[dict, list[str]]:
        """
        Enforce the mechanically-checkable IG 2.0 rules on one coding.

        Repairs what can be repaired without a model call (a clause-shaped
        Deontic is split, the operator kept, the remainder recovered into an
        empty Aim), then reports whatever violations remain. Nothing is ever
        dropped: a discarded statement becomes institutional ABSENCE
        downstream, which is the one signal this pipeline must not fabricate.
        """
        statements, violations = [], []
        raw = coding.get("statements") or []
        if not isinstance(raw, list):
            raw = []
        # The model occasionally returns a statement as a bare string or other
        # non-object. It carries no component structure, so it cannot be
        # repaired or coded; count it rather than crash the run on it.
        well_formed = [s for s in raw if isinstance(s, dict)]
        # Counted on the first pass only; a retry re-examines the same provision
        # and would otherwise double-count its malformed output.
        if count and len(well_formed) < len(raw):
            self.stats["malformed_statements"] += len(raw) - len(well_formed)
        for i, stmt in enumerate(well_formed):
            if not isinstance(stmt.get("components"), dict):
                stmt = {**stmt, "components": {}}
            fixed, repairs = repair_statement(stmt, provision.text)
            if repairs and count:
                self.stats["statements_repaired"] += 1
            result = check_statement(fixed, provision.text)
            if result["issues"]:
                violations.append(f"statement {i + 1}: " + "; ".join(result["issues"]))
            statements.append(fixed)
        return {**coding, "statements": statements}, violations

    def _recode_with_violations(
        self, provision: Provision, coding: dict, violations: list[str]
    ) -> Optional[dict]:
        """Re-ask for one provision, naming exactly what was wrong."""
        import json as _json

        prompt = _RETRY_PROMPT.format(
            chunk_id=provision.provision_id,
            clause_text=provision.text.strip(),
            previous=_json.dumps({"statements": coding.get("statements", [])},
                                 indent=2)[:2500],
            violations="\n".join(f"- {v}" for v in violations),
        )
        self.stats["llm_calls"] += 1
        self.stats["conformance_retries"] += 1
        result = self.client.generate_json(prompt)
        if not result:
            return None
        codings = result.get("codings")
        if isinstance(codings, list) and codings:
            for entry in codings:
                if isinstance(entry, dict) and entry.get("statements") is not None:
                    return entry
        if result.get("statements") is not None:
            return result
        return None

    def _gate(self, provision: Provision, coding: dict) -> dict:
        """
        Conformance gate: repair, check, and re-ask once if violations remain.

        The re-coded answer is accepted only if it is strictly better than the
        original -- a retry that introduces more violations than it fixes is
        discarded. Residual violations are counted, not hidden, so the true
        conformance rate stays measurable rather than assumed.
        """
        coding, violations = self._conform(provision, coding)
        if not violations:
            self.stats["provisions_clean_first_try"] += 1
            return coding

        retried = self._recode_with_violations(provision, coding, violations)
        if retried is not None:
            retried, new_violations = self._conform(provision, retried, count=False)
            n_before = len(coding.get("statements") or [])
            n_after = len(retried.get("statements") or [])

            # A retry is accepted only if it fixes violations WITHOUT losing
            # statements. Comparing violation counts alone is not enough: a
            # re-code that simply returns fewer statements trivially has fewer
            # violations, and would be accepted while silently deleting coded
            # institutions. That loss becomes institutional ABSENCE downstream,
            # which is the one signal this pipeline must never fabricate -- the
            # same failure the batch-retry guard exists to prevent, one level
            # further in.
            if n_after < n_before:
                self.stats["retries_rejected_statement_loss"] += 1
                logger.debug(
                    "Coder: %s retry dropped %d statement(s) — rejected",
                    provision.provision_id, n_before - n_after,
                )
            elif len(new_violations) < len(violations):
                coding, violations = retried, new_violations

        if violations:
            self.stats["provisions_with_residual_violations"] += 1
            self.stats["residual_violations"] += len(violations)
            logger.debug("Coder: %s still non-conformant: %s",
                         provision.provision_id, violations[0][:120])
        else:
            self.stats["provisions_clean_after_retry"] += 1
        return coding

    def code_document(self, provisions: list[Provision]) -> list[Statement]:
        """Code every provision of one document into IG statements."""
        statements: list[Statement] = []
        pending: list[Provision] = []

        self.stats["provisions_seen"] += len(provisions)
        screened = screen_document(provisions)
        self.stats["provisions_screened_out"] += len(provisions) - len(screened)

        for p in screened:
            cached = None
            if self.cache is not None:
                key = Cache.coding_key(self.prompt_version, self._model_name, p.text)
                cached = self.cache.get_coding(key)
            if cached is not None:
                self.stats["cache_hits"] += 1
                statements.extend(_to_statements(p, cached))
                continue

            pending.append(p)

        batches = list(self._batches(pending))
        for bi, batch in enumerate(batches, start=1):
            t0 = time.time()
            returned = self._call(batch)
            logger.info(
                "Coder: %s batch %d/%d (%d provisions, %d chars) — %.0fs",
                batch[0].doc_id, bi, len(batches), len(batch),
                sum(len(p.text) for p in batch), time.time() - t0,
            )

            missing = [p for p in batch if p.provision_id not in returned]
            if missing and len(batch) > 1:
                # The model dropped provisions from a batch. Re-issue those
                # singly rather than losing them -- silent provision loss would
                # register downstream as institutional ABSENCE, which is the
                # one signal this pipeline must never fabricate.
                logger.info(
                    "Coder: %d/%d provisions missing from batch — retrying singly",
                    len(missing), len(batch),
                )
                for p in missing:
                    self.stats["retries"] += 1
                    returned.update(self._call([p]))

            for p in batch:
                coding = returned.get(p.provision_id)
                if coding is None:
                    self.stats["failures"] += 1
                    logger.warning("Coder: no coding for %s", p.provision_id)
                    continue
                coding = self._gate(p, coding)
                if self.cache is not None:
                    # Cache the gated coding, so a re-run inherits the repairs
                    # rather than paying for them again.
                    self.cache.put_coding(
                        Cache.coding_key(self.prompt_version, self._model_name, p.text),
                        self.prompt_version,
                        self._model_name,
                        coding,
                    )
                statements.extend(_to_statements(p, coding))

        institutional = [s for s in statements if s.is_institutional and s.function_phrase]
        logger.info(
            "Coder: %s — %d provisions -> %d statements (%d institutional)",
            provisions[0].doc_id if provisions else "?",
            len(provisions), len(statements), len(institutional),
        )
        return statements

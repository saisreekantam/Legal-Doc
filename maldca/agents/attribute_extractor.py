# agents/attribute_extractor.py — Attribute Extractor Agent
#
# Extracts 44 structured legal attributes per document using 5-cluster
# few-shot prompting via Ollama (llama3.1:8b).
#
# Input:  section_matches (from section_mapper) + doc1/doc2 raw sections
# Output: doc1_attrs, doc2_attrs (44 attributes each), extraction_flags
#
# Attribute clusters and their MDCS dimension mapping:
#   Cluster A — Functional Equivalence Core   (→ fe dimension, weight 0.35)
#   Cluster B — Conceptual Coverage           (→ cc dimension, weight 0.10)
#   Cluster C — Panel Structure               (→ fe + ps dimensions)
#   Cluster D — Remedies & Outcomes           (→ os dimension, weight 0.20)
#   Cluster E — Process & Communication       (→ ps + nf dimensions)
#
# Each cluster is one LLM call.  Attributes absent from a document get
# null/false/None values and are flagged in extraction_flags.
#
# Graceful degradation: if Ollama is unavailable, returns keyword-heuristic
# fallback values and flags every attribute as "ollama_unavailable".
#
# LangGraph node: attribute_extractor_node(state) → partial state dict

import logging
import re
from typing import Any, Optional

from config import SECTION_LABELS, EXTRACTION_CONFIDENCE_THRESHOLD
from core.state import MALDCAState

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Attribute schema — 44 attributes across 5 clusters
#
# Each entry: {
#   "cluster": str,              # A–E
#   "type":    str,              # "bool" | "int_or_null" | "str_enum" | "str_list"
#   "options": list | None,      # for str_enum only
#   "desc":    str,              # one-line extraction instruction
# }
# ─────────────────────────────────────────────────────────────────────────────

ATTRIBUTES: dict[str, dict] = {

    # ── Cluster A — Functional Equivalence Core ──────────────────────────────

    "dispute_provider_type": {
        "cluster": "A",
        "type":    "str_enum",
        "options": ["administrative_body", "court", "hybrid"],
        "desc":    (
            "What type of body resolves the dispute? "
            "administrative_body = UDRP-style panel/arbitration, "
            "court = civil/judicial court, "
            "hybrid = either or both."
        ),
    },
    "arbitration_rules_apply": {
        "cluster": "A", "type": "bool",
        "desc": "Does the policy explicitly apply arbitration or administrative panel rules?",
    },
    "panel_decides": {
        "cluster": "A", "type": "bool",
        "desc": "Is the decision made by a panel or arbitrator (not a court judge)?",
    },
    "requires_identical_or_confusingly_similar": {
        "cluster": "A", "type": "bool",
        "desc": "Must the domain be identical or confusingly similar to complainant's mark?",
    },
    "requires_no_legitimate_interest": {
        "cluster": "A", "type": "bool",
        "desc": "Is showing the registrant has no legitimate interest a required element?",
    },
    "requires_bad_faith": {
        "cluster": "A", "type": "bool",
        "desc": "Is bad faith registration or use a required element for the complainant to succeed?",
    },
    "three_element_conjunctive_test": {
        "cluster": "A", "type": "bool",
        "desc": (
            "Must ALL three elements be proven (confusingly similar + no legit interest + bad faith)? "
            "True only if the policy explicitly requires all three together."
        ),
    },
    "complainant_must_have_trademark": {
        "cluster": "A", "type": "bool",
        "desc": "Must the complainant hold a registered trademark or service mark to file?",
    },
    "complainant_can_be_natural_person": {
        "cluster": "A", "type": "bool",
        "desc": "Can an individual natural person (not just a company) file a complaint?",
    },
    "binding_on_registrar": {
        "cluster": "A", "type": "bool",
        "desc": "Is the registrar contractually required to implement the panel's decision?",
    },
    "mandatory_submission_for_registrant": {
        "cluster": "A", "type": "bool",
        "desc": "By registering the domain, did the registrant agree to mandatory dispute submission?",
    },
    "scope_ccTLD_only": {
        "cluster": "A", "type": "bool",
        "desc": "Does the policy cover ONLY a specific country-code TLD (ccTLD) — not all domains?",
    },

    # ── Cluster B — Conceptual Coverage ──────────────────────────────────────

    "bad_faith_factors_enumerated": {
        "cluster": "B", "type": "bool",
        "desc": "Does the policy list specific factors or circumstances that constitute bad faith?",
    },
    "bad_faith_factor_count": {
        "cluster": "B", "type": "int_or_null",
        "desc": (
            "How many numbered/lettered bad faith factors are explicitly listed? "
            "Return the integer count, or null if not enumerated."
        ),
    },
    "legitimate_interest_defenses_listed": {
        "cluster": "B", "type": "bool",
        "desc": "Does the policy list specific defenses the respondent can use to show legitimate interest?",
    },
    "bona_fide_offering_defense": {
        "cluster": "B", "type": "bool",
        "desc": (
            "Is a bona fide offering of goods/services before notice of the dispute "
            "an explicit legitimate interest defense?"
        ),
    },
    "commonly_known_by_name_defense": {
        "cluster": "B", "type": "bool",
        "desc": "Is being commonly known by the domain name an explicit legitimate interest defense?",
    },
    "noncommercial_fair_use_defense": {
        "cluster": "B", "type": "bool",
        "desc": "Is non-commercial or fair use an explicit legitimate interest defense?",
    },
    "reverse_domain_hijacking_provision": {
        "cluster": "B", "type": "bool",
        "desc": "Does the policy mention or define reverse domain name hijacking (abuse of proceedings)?",
    },
    "abuse_of_process_provision": {
        "cluster": "B", "type": "bool",
        "desc": (
            "Is there any provision allowing sanctions or findings against a party "
            "for filing a complaint in bad faith or abusing the process?"
        ),
    },

    # ── Cluster C — Panel Structure ───────────────────────────────────────────

    "single_member_panel_available": {
        "cluster": "C", "type": "bool",
        "desc": "Can a single-member panel (one arbitrator/panelist) be appointed?",
    },
    "three_member_panel_available": {
        "cluster": "C", "type": "bool",
        "desc": "Can a three-member panel (three arbitrators/panelists) be appointed?",
    },
    "complainant_can_select_size": {
        "cluster": "C", "type": "bool",
        "desc": "Can the complainant choose between a 1-member and 3-member panel?",
    },
    "respondent_can_select_size": {
        "cluster": "C", "type": "bool",
        "desc": "Can the respondent upgrade to a 3-member panel even if complainant chose 1-member?",
    },
    "provider_assigns_if_no_selection": {
        "cluster": "C", "type": "bool",
        "desc": "Does the dispute provider assign panelists if neither party makes a selection?",
    },
    "panelist_qualifications_specified": {
        "cluster": "C", "type": "bool",
        "desc": "Does the policy state qualifications or requirements for panelists/arbitrators?",
    },
    "panelist_conflict_of_interest_rules": {
        "cluster": "C", "type": "bool",
        "desc": "Are there explicit conflict-of-interest or impartiality rules for panelists?",
    },
    "panel_nationality_restrictions": {
        "cluster": "C", "type": "bool",
        "desc": "Are there restrictions on the nationality of panelists (e.g., can't be same as a party)?",
    },
    "mediator_available": {
        "cluster": "C", "type": "bool",
        "desc": "Is formal mediation offered as an alternative or preliminary step before arbitration?",
    },

    # ── Cluster D — Remedies & Outcomes ──────────────────────────────────────

    "remedy_transfer": {
        "cluster": "D", "type": "bool",
        "desc": "Is transfer of the domain name to the complainant an available remedy?",
    },
    "remedy_cancellation": {
        "cluster": "D", "type": "bool",
        "desc": "Is cancellation of the domain name registration an available remedy?",
    },
    "remedy_financial_penalty": {
        "cluster": "D", "type": "bool",
        "desc": "Can the panel award financial damages, fines, or monetary penalties?",
    },
    "remedy_costs_awarded": {
        "cluster": "D", "type": "bool",
        "desc": "Can the panel order one party to pay the other's costs or fees?",
    },
    "default_decision_if_no_response": {
        "cluster": "D", "type": "bool",
        "desc": "If the respondent fails to respond, can the panel still decide (default proceedings)?",
    },
    "court_appeal_available": {
        "cluster": "D", "type": "bool",
        "desc": "Can either party challenge the panel decision in a court of law?",
    },
    "mutual_jurisdiction_clause": {
        "cluster": "D", "type": "bool",
        "desc": (
            "Is there a mutual jurisdiction clause requiring the complainant to submit to "
            "the same court jurisdiction as the registrar for any legal challenges?"
        ),
    },
    "implementation_waiting_period_days": {
        "cluster": "D", "type": "int_or_null",
        "desc": (
            "How many calendar days after the decision must the registrar wait before "
            "implementing it (to allow court challenge)? Return the number, or null if not specified."
        ),
    },

    # ── Cluster E — Process & Communication ───────────────────────────────────

    "response_deadline_days": {
        "cluster": "E", "type": "int_or_null",
        "desc": (
            "How many calendar days does the respondent have to file a response "
            "after receiving the complaint? Return the number, or null if not stated."
        ),
    },
    "panel_decision_days": {
        "cluster": "E", "type": "int_or_null",
        "desc": (
            "How many calendar days does the panel have to issue its decision "
            "after appointment? Return the number, or null if not stated."
        ),
    },
    "complaint_to_decision_days": {
        "cluster": "E", "type": "int_or_null",
        "desc": (
            "Total expected days from filing the complaint to the panel's decision. "
            "Return the number if an overall timeline is stated, or null if not stated."
        ),
    },
    "filing_method_online": {
        "cluster": "E", "type": "bool",
        "desc": "Is online or electronic filing of the complaint supported or required?",
    },
    "registrar_lockdown_during_proceeding": {
        "cluster": "E", "type": "bool",
        "desc": (
            "Is the registrar required to lock (freeze) the domain registration "
            "during the pendency of the dispute proceeding?"
        ),
    },
    "decision_published_publicly": {
        "cluster": "E", "type": "bool",
        "desc": "Are panel decisions published publicly (e.g., on a website or database)?",
    },
    "multilingual_proceedings_supported": {
        "cluster": "E", "type": "bool",
        "desc": "Can proceedings be conducted in a language other than the default/official language?",
    },
}

# Verify count
assert len(ATTRIBUTES) == 44, f"Expected 44 attributes, got {len(ATTRIBUTES)}"


# ─────────────────────────────────────────────────────────────────────────────
# Cluster → section label mapping
# Which parsed section labels feed each extraction cluster
# ─────────────────────────────────────────────────────────────────────────────

CLUSTER_SECTIONS: dict[str, list[str]] = {
    "A": [
        "dispute_mechanism_type",
        "eligibility_requirements",
        "procedural_steps",
        "communication_requirements",
    ],
    "B": [
        "bad_faith_criteria",
        "legitimate_interest_criteria",
        "eligibility_requirements",
    ],
    "C": [
        "panel_structure",
        "procedural_steps",
        "fee_structure",
    ],
    "D": [
        "available_remedies",
        "appeals_process",
        "fee_structure",
    ],
    "E": [
        "procedural_steps",
        "communication_requirements",
        "evidence_requirements",
    ],
}


# ─────────────────────────────────────────────────────────────────────────────
# Default values for each attribute type (used when absent/unavailable)
# ─────────────────────────────────────────────────────────────────────────────

ATTR_DEFAULTS: dict[str, Any] = {
    "dispute_provider_type": None,
    **{
        k: (False if v["type"] == "bool" else None)
        for k, v in ATTRIBUTES.items()
        if k != "dispute_provider_type"
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# Attribute Extractor
# ─────────────────────────────────────────────────────────────────────────────

class AttributeExtractor:
    """
    Extracts 44 structured legal attributes from a DRP document's sections.
    Uses 5 clustered LLM calls (one per cluster A–E).

    For each cluster:
      1. Collect the relevant section texts from section_matches
      2. Build a focused prompt with attribute definitions + JSON template
      3. Call Ollama and parse the response
      4. Validate types; flag out-of-range or null values

    Falls back to keyword heuristics when Ollama is unavailable.
    """

    # Max chars of context text to include per cluster call
    CONTEXT_CHARS = 20000   # qwen3:14b supports long context; give full policy text

    # Documents under this word count get an anti-hallucination guard in the prompt.
    # Dominica DMDRP is ~400 words — well below this threshold.
    SHORT_DOC_THRESHOLD = 600   # words

    def extract(
        self,
        doc_key: str,           # "doc1" or "doc2"
        section_matches: list[dict],
        country: str = "",
        doc_clean: str = "",    # full cleaned document text — used as fallback context
    ) -> tuple[dict[str, Any], list[str]]:
        """
        Extract all 44 attributes for one document.

        Parameters
        ----------
        doc_key          : "doc1" or "doc2" — which side of each match to use
        section_matches  : output from section_mapper_node
        country          : country name, for logging only
        doc_clean        : full cleaned document text (pre-translation English)
                           injected as fallback context so misassigned sections
                           don't cause the LLM to read the wrong text.

        Returns
        -------
        (attrs dict, flags list)
        attrs  — {attribute_name: value}, all 44 keys present
        flags  — list of "attr_name:reason" strings for low-confidence items
        """
        text_key = "text_a" if doc_key == "doc1" else "text_b"

        # Build per-label text lookup for this doc
        doc_texts: dict[str, str] = {}
        for match in section_matches:
            label = match.get("label_a") if doc_key == "doc1" else match.get("label_b")
            text  = match.get(text_key, "")
            if label and text:
                doc_texts[label] = text

        # Inject full doc text as a fallback key so _build_context() can append
        # it when section extraction produced sparse or misassigned text.
        # This ensures the LLM always has access to the correct full policy text.
        if doc_clean:
            doc_texts["__full_doc__"] = doc_clean

        # Word count used to trigger anti-hallucination guard for short documents
        doc_word_count = len(doc_clean.split()) if doc_clean else 9999

        # Try LLM extraction; fall back to heuristics on failure
        try:
            from core.llm import get_llm_client
            client = get_llm_client()
            attrs, flags = self._llm_extract_all(client, doc_texts, country, doc_word_count)
        except Exception as e:
            logger.warning(
                "AttributeExtractor: Ollama unavailable (%s) — using keyword heuristics for %s",
                e, country,

            )
            attrs = self._keyword_heuristics(doc_texts)
            flags = [f"{k}:ollama_unavailable" for k in ATTRIBUTES]

        # ── Post-processing: enforce internal consistency ─────────────────────
        # three_element_conjunctive_test must be True if all three sub-conditions
        # are True — LLMs sometimes say False despite extracting all three True,
        # because they don't see the explicit word "conjunctive" in the text.
        if (
            attrs.get("requires_identical_or_confusingly_similar")
            and attrs.get("requires_no_legitimate_interest")
            and attrs.get("requires_bad_faith")
        ):
            attrs["three_element_conjunctive_test"] = True

        # NOTE: a previous "consistency correction" forcibly set
        # arbitration_rules_apply=True whenever panel_decides and
        # dispute_provider_type=="administrative_body" — on the assumption that
        # "administrative panel = arbitral in effect". That assumption is legally
        # wrong and contradicted by source text (e.g. Malaysia's MYDRP §1.3 states
        # verbatim "These Proceedings are not arbitration"). Removed — the LLM's
        # direct extraction (with the anti-hallucination guard) is more reliable
        # than a blanket override that manufactures false convergence on this attribute.

        return attrs, flags

    # ── LLM extraction ────────────────────────────────────────────────────────

    def _llm_extract_all(
        self,
        client,
        doc_texts: dict[str, str],
        country: str,
        doc_word_count: int = 9999,
    ) -> tuple[dict[str, Any], list[str]]:
        """Run one LLM call per cluster; merge results into a single attr dict."""
        attrs: dict[str, Any] = dict(ATTR_DEFAULTS)
        flags: list[str] = []
        is_short = doc_word_count < self.SHORT_DOC_THRESHOLD

        if is_short:
            logger.info(
                "AttributeExtractor: short doc detected (%d words) for %s — "
                "anti-hallucination guard active",
                doc_word_count, country,
            )

        for cluster_id in ["A", "B", "C", "D", "E"]:
            cluster_attrs = {
                k: v for k, v in ATTRIBUTES.items()
                if v["cluster"] == cluster_id
            }
            context = self._build_context(cluster_id, doc_texts)

            if not context.strip():
                for attr_name in cluster_attrs:
                    flags.append(f"{attr_name}:no_section_text")
                logger.debug(
                    "Cluster %s: no context for %s — skipping LLM, defaulting",
                    cluster_id, country,
                )
                continue

            extracted = self._llm_extract_cluster(
                client, cluster_id, cluster_attrs, context,
                doc_word_count=doc_word_count, is_short_doc=is_short,
            )
            validated, cluster_flags = self._validate_cluster(
                extracted, cluster_attrs, cluster_id, country
            )
            attrs.update(validated)
            flags.extend(cluster_flags)

        return attrs, flags

    def _build_context(self, cluster_id: str, doc_texts: dict[str, str]) -> str:
        """
        Build extraction context for one cluster.

        Strategy:
          1. Include section texts matched to this cluster's labels (from parser/mapper).
          2. If sections cover less than SECTION_COVERAGE_THRESHOLD chars, or if
             the full doc text is available (__full_doc__), append the full doc
             as the authoritative fallback.  This protects against parser
             misassignment — even if a section label got the wrong paragraph,
             the LLM still sees the correct complete policy text.
        """
        SECTION_COVERAGE_THRESHOLD = 800   # chars — below this, sections are sparse

        section_labels = CLUSTER_SECTIONS[cluster_id]
        parts = []
        section_char_count = 0
        for label in section_labels:
            if label == "__full_doc__":
                continue
            text = doc_texts.get(label, "")
            if text:
                parts.append(f"=== {label.upper().replace('_', ' ')} ===\n{text}")
                section_char_count += len(text)

        # Full doc fallback: append when sections are sparse OR always when available.
        # Since parser mislabeling is a known issue for UDRP-family documents,
        # always include the full text so the LLM can find the right provisions.
        full_doc = doc_texts.get("__full_doc__", "")
        if full_doc:
            # Reserve half the budget for full doc; sections get the other half
            section_budget = self.CONTEXT_CHARS // 2
            full_doc_budget = self.CONTEXT_CHARS - min(section_char_count, section_budget)
            parts.append(
                f"=== FULL POLICY TEXT (use this if section texts above are incomplete) ===\n"
                f"{full_doc[:full_doc_budget]}"
            )
        elif not parts:
            return ""

        combined = "\n\n".join(parts)
        if len(combined) > self.CONTEXT_CHARS * 2:   # hard cap with full doc included
            combined = combined[:self.CONTEXT_CHARS * 2] + "\n[... truncated ...]"
        return combined

    def _llm_extract_cluster(
        self,
        client,
        cluster_id: str,
        cluster_attrs: dict[str, dict],
        context: str,
        doc_word_count: int = 9999,
        is_short_doc: bool = False,
    ) -> dict[str, Any]:
        """
        Build and send one LLM call for a cluster. Returns raw dict from model.

        For short documents (< SHORT_DOC_THRESHOLD words), injects an explicit
        anti-hallucination guard into the prompt.  Short policies (e.g. Dominica's
        4-page dispute policy) do not contain panels, bad faith criteria, or
        legitimate interest defenses — the LLM must return false for these rather
        than inferring them from general legal domain knowledge.
        """
        # Build attribute instruction lines
        attr_lines = []
        for attr_name, attr_meta in cluster_attrs.items():
            type_hint = self._type_hint(attr_meta)
            attr_lines.append(f'  "{attr_name}": {type_hint}  // {attr_meta["desc"]}')

        json_template_lines = []
        for attr_name, attr_meta in cluster_attrs.items():
            placeholder = self._placeholder(attr_meta)
            json_template_lines.append(f'  "{attr_name}": {placeholder}')

        # Short-document anti-hallucination guard
        if is_short_doc:
            short_doc_warning = (
                f"\nCRITICAL — SHORT DOCUMENT WARNING ({doc_word_count} words):\n"
                "This is an unusually short policy document. Many standard DRP features "
                "are ABSENT from this document. You MUST follow these rules strictly:\n"
                "- Return false for ANY bool attribute not explicitly mentioned in the text above.\n"
                "- Do NOT infer or assume provisions exist because they are common in other policies.\n"
                "- If no panel is described, set panel_decides=false, single_member_panel_available=false, "
                "three_member_panel_available=false.\n"
                "- If no bad faith criteria are listed, set bad_faith_factors_enumerated=false.\n"
                "- If no legitimate interest defenses are listed, set bona_fide_offering_defense=false, "
                "commonly_known_by_name_defense=false, noncommercial_fair_use_defense=false, "
                "legitimate_interest_defenses_listed=false.\n"
                "- If no arbitration rules are referenced, set arbitration_rules_apply=false.\n"
                "- Absence of text = false. Do not hallucinate.\n"
            )
        else:
            short_doc_warning = ""

        prompt = (
            "You are a legal analyst extracting structured data from a domain name dispute policy.\n\n"
            "TASK: Read the full policy text and extract each attribute based on what the document says.\n\n"
            "RULES:\n"
            "- bool: return true if clearly stated OR strongly implied by the text.\n"
            "- int_or_null: return the integer if stated, or null if not found.\n"
            "- str_enum: return exactly one of the listed options, or null if unclear.\n"
            "- When text is absent or ambiguous, default to false (for bool) or null.\n"
            "- Use the FULL POLICY TEXT section as your primary reference — "
            "section excerpts above it may be incomplete.\n"
            "- Respond with valid JSON ONLY. No markdown, no explanation.\n"
            + short_doc_warning
            + "\nPOLICY SECTIONS AND FULL TEXT:\n"
            f"{context}\n\n"
            "ATTRIBUTES TO EXTRACT:\n"
            + "\n".join(attr_lines)
            + "\n\nRespond with this exact JSON:\n"
            "{\n"
            + "\n".join(json_template_lines)
            + "\n}"
        )

        result = client.generate_json(prompt)
        if result is None:
            logger.warning("Cluster %s: LLM returned no parseable JSON", cluster_id)
            return {}
        return result

    def _validate_cluster(
        self,
        raw: dict,
        cluster_attrs: dict[str, dict],
        cluster_id: str,
        country: str,
    ) -> tuple[dict[str, Any], list[str]]:
        """
        Coerce raw LLM values to expected Python types.
        Flags attributes that couldn't be coerced or are null when unexpected.
        """
        validated: dict[str, Any] = {}
        flags: list[str] = []

        for attr_name, attr_meta in cluster_attrs.items():
            raw_val = raw.get(attr_name)
            attr_type = attr_meta["type"]

            coerced, ok = self._coerce(raw_val, attr_type, attr_meta.get("options"))

            if not ok:
                flags.append(f"{attr_name}:coercion_failed(raw={raw_val!r})")
                coerced = False if attr_type == "bool" else None
                logger.debug(
                    "Cluster %s: '%s' coercion failed for %s — raw=%r",
                    cluster_id, attr_name, country, raw_val,
                )

            validated[attr_name] = coerced

        return validated, flags

    @staticmethod
    def _coerce(
        raw: Any, attr_type: str, options: Optional[list]
    ) -> tuple[Any, bool]:
        """
        Coerce a raw LLM value to the expected Python type.
        Returns (coerced_value, success_bool).
        """
        if raw is None:
            return (False if attr_type == "bool" else None), True

        if attr_type == "bool":
            if isinstance(raw, bool):
                return raw, True
            if isinstance(raw, str):
                return raw.lower() in ("true", "yes", "1"), True
            if isinstance(raw, int):
                return bool(raw), True
            return False, False

        if attr_type == "int_or_null":
            if isinstance(raw, int):
                return raw, True
            if isinstance(raw, float) and raw == int(raw):
                return int(raw), True
            if isinstance(raw, str):
                m = re.search(r"\d+", raw)
                if m:
                    return int(m.group()), True
            # Explicitly null / NOT_FOUND
            if isinstance(raw, str) and raw.upper() in ("NULL", "NOT_FOUND", "N/A", "NONE"):
                return None, True
            return None, False

        if attr_type == "str_enum":
            if raw is None:
                return None, True
            if isinstance(raw, str) and options and raw in options:
                return raw, True
            # Try case-insensitive match
            if isinstance(raw, str) and options:
                lower = raw.lower()
                for opt in options:
                    if opt.lower() == lower or lower in opt.lower():
                        return opt, True
            return None, False

        if attr_type == "str_list":
            if isinstance(raw, list):
                return [str(x) for x in raw], True
            if isinstance(raw, str):
                return [raw], True
            return [], True

        return raw, True

    # ── Keyword heuristic fallback ─────────────────────────────────────────────

    def _keyword_heuristics(self, doc_texts: dict[str, str]) -> dict[str, Any]:
        """
        Simple keyword scan when Ollama is unavailable.
        Returns conservative (mostly False/None) values with best-effort detection
        for the most recognisable UDRP markers.
        """
        all_text = " ".join(doc_texts.values()).lower()

        def has(*keywords) -> bool:
            return any(kw in all_text for kw in keywords)

        attrs = dict(ATTR_DEFAULTS)

        # A-cluster heuristics
        if has("administrative panel", "arbitration panel", "panel decision"):
            attrs["dispute_provider_type"] = "administrative_body"
            attrs["panel_decides"] = True
            attrs["arbitration_rules_apply"] = has(
                "arbitration rules", "rules of arbitration", "arbitral tribunal"
            )
        elif has("court of law", "civil court", "judicial proceeding"):
            attrs["dispute_provider_type"] = "court"
            attrs["panel_decides"] = False
        else:
            attrs["dispute_provider_type"] = "administrative_body"

        attrs["requires_identical_or_confusingly_similar"] = has(
            "identical or confusingly similar", "confusingly similar"
        )
        attrs["requires_no_legitimate_interest"] = has(
            "legitimate interest", "no right or legitimate", "rights or legitimate"
        )
        attrs["requires_bad_faith"] = has("bad faith", "mala fede", "zła wiara")
        attrs["three_element_conjunctive_test"] = (
            attrs["requires_identical_or_confusingly_similar"]
            and attrs["requires_no_legitimate_interest"]
            and attrs["requires_bad_faith"]
        )
        attrs["binding_on_registrar"] = has("registrar", "cancel, transfer", "shall cancel")
        attrs["mandatory_submission_for_registrant"] = has(
            "mandatory administrative", "required to submit", "agree to submit"
        )

        # B-cluster heuristics
        attrs["bad_faith_factors_enumerated"] = has("registered in bad faith", "bad faith if")
        attrs["legitimate_interest_defenses_listed"] = has(
            "bona fide", "commonly known", "non-commercial"
        )
        attrs["bona_fide_offering_defense"] = has("bona fide")
        attrs["commonly_known_by_name_defense"] = has("commonly known")
        attrs["noncommercial_fair_use_defense"] = has("non-commercial", "noncommercial", "fair use")

        # C-cluster heuristics
        attrs["single_member_panel_available"] = has("single member", "one member")
        attrs["three_member_panel_available"]  = has("three member", "three-member", "three arbitrators")
        attrs["mediator_available"] = has("mediation", "mediator")

        # D-cluster heuristics
        attrs["remedy_transfer"]     = has("transfer", "transferred to")
        attrs["remedy_cancellation"] = has("cancel", "cancellation")
        attrs["court_appeal_available"] = has("court", "appeal", "judicial review")

        # E-cluster: leave as defaults (specific numbers hard to extract with keywords)

        return attrs

    # ── Prompt helpers ─────────────────────────────────────────────────────────

    @staticmethod
    def _type_hint(attr_meta: dict) -> str:
        t = attr_meta["type"]
        if t == "bool":
            return "(bool: true/false)"
        if t == "int_or_null":
            return "(integer or null)"
        if t == "str_enum":
            opts = ", ".join(f'"{o}"' for o in attr_meta["options"])
            return f"(one of: {opts}, or null)"
        if t == "str_list":
            return "(list of strings)"
        return "(value)"

    @staticmethod
    def _placeholder(attr_meta: dict) -> str:
        t = attr_meta["type"]
        if t == "bool":
            return "true"
        if t == "int_or_null":
            return "null"
        if t == "str_enum":
            return f'"{attr_meta["options"][0]}"'
        if t == "str_list":
            return "[]"
        return "null"


# ─────────────────────────────────────────────────────────────────────────────
# Flag analysis helper — used by comparison agent
# ─────────────────────────────────────────────────────────────────────────────

def get_flag_summary(flags: list[str]) -> dict:
    """
    Summarise extraction flags into counts by reason.

    Returns
    -------
    {
        "total_flags":         int,
        "no_section_text":     int,    # section absent from document
        "coercion_failed":     int,    # LLM returned unexpected type
        "ollama_unavailable":  int,    # entire extraction was heuristic
    }
    """
    counts = {
        "total_flags":        len(flags),
        "no_section_text":    sum(1 for f in flags if "no_section_text"   in f),
        "coercion_failed":    sum(1 for f in flags if "coercion_failed"   in f),
        "ollama_unavailable": sum(1 for f in flags if "ollama_unavailable" in f),
    }
    return counts


# ─────────────────────────────────────────────────────────────────────────────
# LangGraph node
# ─────────────────────────────────────────────────────────────────────────────

_extractor = AttributeExtractor()


def attribute_extractor_node(state: MALDCAState) -> dict:
    """
    LangGraph node: extract 44 attributes from each document.
    Replaces the stub in orchestrator.py.
    """
    country1 = state.get("country1", "doc1")
    country2 = state.get("country2", "doc2")
    logger.info("=== Attribute Extractor Agent (%s, %s) ===", country1, country2)

    section_matches = state.get("section_matches") or []

    if not section_matches:
        logger.error("attribute_extractor: no section_matches available")
        return {
            "doc1_attrs":       dict(ATTR_DEFAULTS),
            "doc2_attrs":       dict(ATTR_DEFAULTS),
            "extraction_flags": ["all:no_section_matches"],
            "current_agent":    "attribute_extractor",
            "errors":           ["attribute_extractor: section_matches is empty"],
        }

    # Pass full cleaned text so the extractor can fall back to it when
    # parser section assignment is wrong (known issue with UDRP-family docs)
    doc1_clean = state.get("doc1_clean") or ""
    doc2_clean = state.get("doc2_clean") or ""

    # Extract for each document in parallel (same call structure, different doc_key)
    doc1_attrs, flags1 = _extractor.extract("doc1", section_matches, country1, doc1_clean)
    doc2_attrs, flags2 = _extractor.extract("doc2", section_matches, country2, doc2_clean)

    # Prefix flags with doc key for clarity
    all_flags = (
        [f"doc1:{f}" for f in flags1] +
        [f"doc2:{f}" for f in flags2]
    )

    high_flag_count = len([f for f in all_flags if "no_section_text" not in f])
    if high_flag_count > 0:
        logger.warning(
            "attribute_extractor: %d quality flags (doc1=%d, doc2=%d)",
            len(all_flags), len(flags1), len(flags2),
        )

    logger.info(
        "Attribute extractor done: %d doc1 attrs, %d doc2 attrs, %d flags",
        len(doc1_attrs), len(doc2_attrs), len(all_flags),
    )

    return {
        "doc1_attrs":       doc1_attrs,
        "doc2_attrs":       doc2_attrs,
        "extraction_flags": all_flags,
        "current_agent":    "attribute_extractor",
    }

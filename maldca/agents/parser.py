# agents/parser.py — Document Parser Agent
#
# Extracts labelled sections from a cleaned legal document.
# Two instances run in parallel (parse_doc1_node, parse_doc2_node) via LangGraph Send.
#
# Strategy (three-pass):
#   Pass 1 — Regex + keyword matching     (fast, structured docs)
#   Pass 2 — Sliding window classifier    (catches unlabelled sections)
#   Pass 3 — LLaMA 3.1 8B fallback       (anything still missing after P1+P2)
#
# Pass 3 only fires for labels not found by P1/P2 and only if Ollama is running.
# If Ollama is unavailable the parser degrades gracefully to P1+P2 results.
#
# Output: {section_label: text_content}
# Labels come from config.SECTION_LABELS

import re
import logging
from typing import Optional
from dataclasses import dataclass, field

from config import SECTION_LABELS
from core.state import MALDCAState

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Section label → keyword patterns
# Covers English + common legal translations for Dutch/Italian/Polish/Arabic/Malay/Turkish
# ─────────────────────────────────────────────────────────────────────────────

SECTION_PATTERNS: dict[str, list[str]] = {
    "eligibility_requirements": [
        # English
        r"eligib", r"who\s+may\s+(file|submit|bring)", r"standing",
        r"complaint(?:ant)?\s+requirement", r"right\s+to\s+file",
        r"applicable\s+dispute", r"scope\s+of\s+(the\s+)?policy",
        r"domain\s+name.*holder", r"registrant.*right",
        # English body-text markers (complainant/applicant identity, who can file)
        r"applicant", r"complainant", r"right\s+to\s+initiat",
        r"may\s+(file|submit|bring)\s+a\s+complaint",
        r"any\s+(person|party|entity)\s+(who|that|with)",
        # Italian
        r"requisiti", r"legittimazione", r"chi\s+può", r"soggetti\s+legittimati",
        r"ambito\s+di\s+applicazione", r"campo\s+di\s+applicazione",
        r"titolar", r"richiedente", r"soggetti?\s+che",
        r"introduzione.*opposizione", r"procedura\s+di\s+opposizione",
        r"chi\s+ha\s+diritto", r"aventi\s+diritto",
        # Dutch
        r"wie\s+kan", r"bevoegd", r"vereisten", r"toepassingsgebied",
        # Polish
        r"kto\s+może", r"uprawnieni", r"wymagania", r"zakres\s+stosowania",
    ],
    "bad_faith_criteria": [
        # Anchored on the EVIDENCE/FACTORS section — not just "bad faith" (fires on 3-element test)
        r"evidence\s+of\s+(registration.*use|use.*registration).*bad\s+faith",
        r"evidence\s+of.*bad\s+faith",
        r"following\s+circumstances.*bad\s+faith",
        r"shall\s+be\s+evidence\s+of.*bad\s+faith",
        r"indicate.*bad\s+faith",
        r"constitut.*bad\s+faith",
        r"bad\s+faith.*factor",
        r"bad.*faith.*circumstance",
        r"circumstance.*indicat.*bad",
        r"bad\s+faith.*register",
        r"bad\s+faith.*use",
        r"for\s+(the\s+)?purpose\s+of.*bad\s+faith",     # UDRP §4(b) "for purposes of §4(a)(iii)"
        r"registered.*primarily\s+for\s+the\s+purpose",   # classic bad faith factor
        r"prevent.*owner.*trademark.*reflect",             # bad faith factor ii
        r"disrupt.*business.*competitor",                  # bad faith factor iii
        r"commercial\s+gain.*confusion",                   # bad faith factor iv
        r"sale.*renting.*transferring.*registration",      # bad faith factor i
        r"mala\s+fede",   # Italian
        r"سوء\s+النية",   # Arabic
        r"itikatsızlık",  # Turkish
        r"zła\s+wiara", r"działanie.*złej", r"przesłanki.*naruszenia",  # Polish
        r"kwade\s+trouw",  # Dutch
    ],
    "legitimate_interest_criteria": [
        # Anchored on the DEFENSES section header, not the three-element test
        # "no rights or legitimate interests" is in the three-element test — do NOT match it
        r"how\s+to\s+demonstrate.*right",
        r"demonstrate.*rights?\s+(or|and)\s+legitimate",
        r"rights?\s+to\s+and\s+legitimate\s+interest",   # UDRP §4(c) exact heading
        r"bona\s+fide\s+offering",                        # UDRP §4(c)(i)
        r"bona\s+fide\s+use",
        r"commonly\s+known\s+by",                         # UDRP §4(c)(ii)
        r"noncommercial.*fair\s+use",                     # UDRP §4(c)(iii)
        r"legitimate\s+noncommercial",
        r"fair\s+use\s+of\s+the\s+domain",
        r"circumstances.*demonstrate.*rights?",
        r"following\s+circumstances.*legitimate",
        r"legitimate\s+interest.*defens",
        r"defens.*legitimate\s+interest",
        # Italian
        r"interesse\s+legittimo", r"diritti\s+o\s+interessi", r"legittim",
        r"bona\s+fide.*offerta", r"uso\s+non\s+commerciale",
        # Dutch
        r"legitiem\s+belang", r"rechtmatig\s+belang",
        # Polish
        r"uzasadniony\s+interes", r"prawa\s+lub\s+uzasadnione",
    ],
    "panel_structure": [
        r"panel", r"arbitrat", r"panelist", r"member\s+of\s+the\s+panel",
        r"single\s+member", r"three.?member", r"appointment\s+of",
        r"panel\s+composition", r"appointment.*panelist", r"selection.*panel",
        r"nomina.*panel", r"nomina.*esperto",  # Italian
        r"collegio\s+arbitrale", r"esperto\s+unico", r"tre\s+esperti",
        r"skład\s+(arbitrów|orzekający)", r"arbitr",  # Polish
        r"nr\s+arbiters", r"samenstelling",  # Dutch
        r"اللجنة", r"تعيين",  # Arabic
    ],
    "procedural_steps": [
        r"procedure", r"procedur", r"proceeding", r"process",
        r"filing\s+a\s+complaint", r"submission\s+of\s+complaint",
        r"how\s+to\s+(file|submit|initiate)", r"initiat",
        r"complaint\s+shall\s+be\s+(submitted|filed)",
        r"response\s+shall\s+be\s+(filed|submitted)",
        # Italian
        r"presentazione\s+del\s+reclamo", r"presentazione\s+della\s+domanda",
        r"procedimento", r"svolgimento\s+del\s+procedimento",
        r"deposito\s+del\s+reclamo", r"istruzione",
        # Polish
        r"postępowanie", r"złożenie\s+wniosku", r"tryb\s+postępowania",
        # Arabic
        r"إجراءات", r"تقديم\s+الشكوى",
    ],
    "evidence_requirements": [
        r"evidence", r"proof", r"exhibit", r"document.*submitted",
        r"supporting\s+material", r"annex", r"attachment",
        r"burden\s+of\s+proof", r"standard\s+of\s+proof",
        # Italian
        r"prove", r"prova", r"onere\s+della\s+prova", r"documentazione",
        r"allegat", r"elementi\s+di\s+prova",
        # Dutch
        r"bewijs", r"bewijslast", r"bijlage",
        # Polish
        r"dowód", r"dowody", r"ciężar\s+dowodu",
        # Arabic
        r"الأدلة", r"الإثبات",
    ],
    "available_remedies": [
        # Anchored on PANEL remedy scope — avoid "cancell" alone (fires on §3 registrar ops)
        r"remedies?\s+available",                          # exact match
        r"available\s+to\s+a\s+complainant",               # UDRP §4(i) phrasing
        r"remedies?\s+shall\s+be\s+limited",
        r"limited\s+to\s+requir\w+.*cancel",
        r"limited\s+to\s+requir\w+.*transfer",
        r"panel.*order.*transfer",
        r"panel.*order.*cancel",
        r"complainant.*may\s+(request|obtain)\s+(cancel|transfer)",
        r"may\s+not\s+request.*money\s+damages",           # UDRP §4(i) explicit
        r"award.*money\s+damages",
        r"outcome\s+of\s+(the\s+)?proceeding",
        r"decision\s+of\s+(the\s+)?panel.*order",
        r"remed", r"relief",
        # Italian
        r"rimedi", r"provvediment", r"trasferimento\s+del\s+domain",
        r"cancellazione\s+del\s+domain", r"sanzioni",
        # Dutch
        r"remedie", r"overdracht", r"annulering",
        # Polish
        r"środki\s+(prawne|naprawcze)", r"przeniesienie\s+domeny", r"unieważnienie",
        # Arabic
        r"الإنصاف", r"نقل\s+النطاق", r"إلغاء",
    ],
    "appeals_process": [
        r"appeal", r"review", r"court\s+proceeding", r"mutual\s+jurisdiction",
        r"independent\s+legal\s+action", r"de\s+novo",
        r"judicial\s+(review|proceeding|action)", r"court\s+action",
        r"legal\s+proceeding", r"competent\s+court",
        # Italian
        r"appello", r"ricorso", r"impugnazione", r"giurisdizione",
        r"tribunale\s+competente", r"autorità\s+giudiziaria",
        # Dutch
        r"hoger\s+beroep", r"rechtbank", r"beroep",
        # Polish
        r"odwołanie", r"apelacja", r"sąd\s+powszechny",
        # Arabic
        r"الاستئناف", r"الطعن",
        # Turkish
        r"itiraz", r"mahkeme",
    ],
    "fee_structure": [
        r"fee", r"fees", r"cost", r"payment", r"tariff",
        r"schedule\s+of\s+fees", r"fee.*schedule", r"fee.*amount",
        r"complainant.*pay", r"respondent.*pay", r"administration.*fee",
        # Italian
        r"spese", r"tariffa", r"costi", r"oneri", r"contributo",
        # Dutch
        r"kosten", r"tarief", r"vergoeding",
        # Polish
        r"opłata", r"koszty", r"wynagrodzenie",
        # Arabic
        r"الرسوم", r"التكاليف",
        # Turkish
        r"ücret", r"masraf",
    ],
    "communication_requirements": [
        r"communicat", r"notif", r"service\s+of", r"deadline",
        r"time\s+limit", r"days?\s+of\s+receipt", r"within\s+\d+\s+days",
        r"response.*deadline", r"response.*period", r"time.*respond",
        r"shall\s+notify", r"electronic.*communication",
        # Italian
        r"comunicazione", r"notifica", r"termini", r"scadenza",
        r"giorni", r"invio.*reclamo", r"trasmissione",
        # Dutch
        r"kennisgeving", r"mededeling", r"termijn", r"dagen",
        # Polish
        r"powiadomienie", r"termin", r"dni",
        # Arabic
        r"الإخطار", r"التبليغ", r"المهلة",
        # Turkish
        r"tebligat", r"bildirim", r"süre",
    ],
    "dispute_mechanism_type": [
        # Require specific mechanism-defining phrases — avoid standalone "court" (fires on §5)
        r"mandatory\s+administrative\s+proceeding",        # UDRP §4 exact
        r"required\s+to\s+submit\s+to\s+(a\s+)?mandatory",
        r"disputes\s+for\s+which\s+you\s+are\s+required\s+to\s+submit",
        r"submit\s+to\s+(a\s+)?mandatory",
        r"administrative\s+dispute.{0,30}resolution\s+(provider|service|process)",
        r"arbitration\s+panel",
        r"dispute\s+resolution\s+provider",
        r"dispute\s+resolution\s+service",
        r"panel\s+decision",
        r"binding\s+decision\s+of\s+the\s+panel",
        # Court-based mechanisms — require explicit judicial context, not just "court"
        r"court\s+of\s+(law|competent\s+jurisdiction)",
        r"civil\s+court\s+proceedings?",
        r"judicial\s+proceedings?\s+(shall|will|must)",
        r"litigation\s+(proceeding|process|mechanism)",
        r"resort\s+to\s+(the\s+)?court",
        r"commence\s+legal\s+proceedings?\s+in\s+a\s+court",  # Dominica §5 exact
        r"disputes?\s+(shall|will)\s+be\s+resolved\s+by\s+(the\s+)?court",
        # Italian
        r"procedimento\s+amministrativo", r"procedura\s+arbitrale",
        r"camera\s+arbitrale", r"collegio\s+arbitrale",
        r"autorità\s+giudiziaria",
        # Polish
        r"sąd\s+arbitrażowy", r"sąd\s+powszechny",
        r"postępowanie\s+sądowe", r"postępowanie\s+arbitrażowe",
        # Dutch
        r"arbitragecommissie", r"civiele\s+procedure", r"rechtbank",
        # Arabic
        r"الإجراءات\s+القضائية", r"لجنة\s+التحكيم",
    ],
}

# ─────────────────────────────────────────────────────────────────────────────
# Human-readable descriptions for each label
# Used in Pass 3 LLM prompts so the model knows exactly what to look for
# ─────────────────────────────────────────────────────────────────────────────

LABEL_DESCRIPTIONS: dict[str, str] = {
    "eligibility_requirements": (
        "Who is allowed to file a complaint — requirements for the complainant, "
        "what domain names are covered, and the scope/applicability of the policy."
    ),
    "bad_faith_criteria": (
        "What counts as bad faith registration or use of a domain name — "
        "specific circumstances, factors, or examples that indicate bad faith."
    ),
    "legitimate_interest_criteria": (
        "How a respondent can demonstrate rights or legitimate interests in the "
        "domain name — bona fide use, being commonly known by the name, "
        "non-commercial fair use, etc."
    ),
    "panel_structure": (
        "How the decision-making panel or arbitration body is composed — "
        "single vs three-member panels, how panelists/arbitrators are appointed "
        "or selected, and qualification requirements."
    ),
    "procedural_steps": (
        "The step-by-step process for filing and conducting a dispute — "
        "how to submit a complaint, the response process, timelines, "
        "and how the proceeding is conducted."
    ),
    "evidence_requirements": (
        "What evidence or documentation must be submitted with a complaint or "
        "response — annexes, supporting materials, burden of proof, "
        "and how evidence is evaluated."
    ),
    "available_remedies": (
        "What outcomes or remedies are available if the complainant wins — "
        "domain transfer, cancellation, changes to registration, "
        "financial penalties, or other orders."
    ),
    "appeals_process": (
        "How a party can challenge or appeal the panel decision — "
        "court proceedings, mutual jurisdiction clauses, "
        "independent legal actions, or de novo review."
    ),
    "fee_structure": (
        "The fees involved in filing and conducting a dispute — "
        "who pays, how much, payment schedules, "
        "and how costs are allocated between parties."
    ),
    "communication_requirements": (
        "How communications between parties and the panel are conducted — "
        "notification methods, deadlines for responses, "
        "service of documents, and electronic communication rules."
    ),
    "dispute_mechanism_type": (
        "The fundamental type of dispute resolution mechanism used — "
        "administrative panel (UDRP-style arbitration) vs court litigation "
        "vs hybrid, and which institution administers the process."
    ),
}

# LLM batch groupings — labels with related legal concepts are asked together
# to reduce total Ollama calls and give the model shared context
LLM_BATCHES: list[list[str]] = [
    # The three UDRP conjunctive conditions — always asked together
    ["eligibility_requirements", "bad_faith_criteria", "legitimate_interest_criteria"],
    # Decision-maker structure and costs
    ["panel_structure", "fee_structure"],
    # Process and communication
    ["procedural_steps", "communication_requirements", "evidence_requirements"],
    # Outcomes and appeals
    ["available_remedies", "appeals_process", "dispute_mechanism_type"],
]

# ─────────────────────────────────────────────────────────────────────────────
# Data class for a detected section
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class DetectedSection:
    label:      str
    start:      int            # char offset in document
    end:        int
    heading:    str            # the heading text that triggered detection
    text:       str            # full section content
    confidence: float = 1.0   # 1.0 = regex match, 0.5–0.9 = sliding window


# ─────────────────────────────────────────────────────────────────────────────
# Parser
# ─────────────────────────────────────────────────────────────────────────────

class LegalDocumentParser:
    """
    Two-pass section extractor for NDRP/UDRP legal documents.

    Pass 1 — Heading regex:
      Finds numbered/titled headings (e.g. "3. Eligibility Requirements")
      and labels them by keyword match.

    Pass 2 — Sliding window:
      For any SECTION_LABELS not yet found, slides a window of N sentences
      over the document and scores each window against the label's keywords.
      Takes the highest-scoring window above threshold.

    If neither pass finds a section, it is absent (structural divergence).
    """

    # Heading patterns — numbered, lettered, roman numeral, or bold-style caps
    HEADING_RE = re.compile(
        r"(?m)^(?:"
        r"\d+(?:\.\d+)*\.?\s+"         # 1. or 1.2. or 1.2.3.
        r"|[IVXLCDM]+\.\s+"            # Roman numerals: IV.
        r"|[A-Z]\.\s+"                 # A. B. C.
        r"|§\s*\d+"                    # § 1
        r"|Article\s+\d+"             # Article 4
        r"|Clause\s+\d+"              # Clause 5
        r"|Section\s+\d+"             # Section 6
        r"|ARTICLE\s+[IVXLCDM\d]+"   # ARTICLE IV
        r")"
        r"(.{5,120})"                  # heading text (5–120 chars)
        r"$"
    )

    # Minimum section text length (chars) to be kept
    # Short sections are almost always TOC entries captured between two TOC headings
    MIN_SECTION_LEN = 250

    # Sliding window config
    WINDOW_SENTENCES = 8
    SLIDE_STEP       = 3
    WINDOW_THRESHOLD = 0.15    # fraction of keywords that must match

    def parse(self, text: str, use_llm_fallback: bool = True) -> dict[str, str]:
        """
        Main entry point. Returns {section_label: text}.

        Pass 1 (regex) and Pass 2 (sliding window) always run.
        Pass 3 (LLaMA fallback) runs only if use_llm_fallback=True and
        there are still missing labels after P1+P2.
        """
        if not text or len(text.strip()) < 100:
            logger.warning("Parser: document too short (%d chars)", len(text))
            return {}

        text       = self._strip_toc(text)
        paragraphs = self._split_paragraphs(text)
        sections   = self._pass1_heading_match(paragraphs, text)
        sections   = self._pass2_sliding_window(sections, text)
        sections   = self._deduplicate(sections)

        result = {s.label: s.text for s in sections if len(s.text) > self.MIN_SECTION_LEN}

        # ── Pass 3: LLaMA fallback for anything still missing ─────────────
        missing = [l for l in SECTION_LABELS if l not in result]
        if missing and use_llm_fallback:
            logger.info(
                "Pass3 (LLM): %d labels still missing after P1+P2: %s", len(missing), missing
            )
            llm_results = self._pass3_llm_fallback(text, missing)
            result.update(llm_results)
            if llm_results:
                logger.info(
                    "Pass3 (LLM): recovered %d sections: %s",
                    len(llm_results), list(llm_results.keys())
                )

        logger.info(
            "Parser final: %d/%d sections found: %s",
            len(result), len(SECTION_LABELS), sorted(result.keys())
        )
        return result

    @staticmethod
    def _strip_toc(text: str) -> str:
        """
        Detect and remove Table of Contents pages.
        TOC heuristic: a block where >40% of lines end with page numbers (digits).
        Operates paragraph by paragraph — removes TOC block, keeps the rest.
        """
        paras = re.split(r"\n{2,}", text)
        clean = []
        for para in paras:
            lines = [l.strip() for l in para.split("\n") if l.strip()]
            if not lines:
                continue
            # Count lines ending in a number (page references: "... 12" or "......12")
            page_ref_lines = sum(
                1 for l in lines if re.search(r"\.{2,}\s*\d+$|\s+\d+$", l)
            )
            toc_ratio = page_ref_lines / len(lines)
            if toc_ratio >= 0.40 and len(lines) >= 4:
                logger.debug("TOC block stripped (%d lines, ratio=%.2f)", len(lines), toc_ratio)
                continue
            clean.append(para)
        return "\n\n".join(clean)

    # ── Pass 3: LLaMA 3.1 8B fallback ────────────────────────────────────

    # Max chars of document to send to LLM per batch call.
    # LLaMA 3.1 8B context = ~128K tokens but Ollama default is 4K.
    # 15000 chars (~11K tokens) leaves room for prompt + response within most
    # context limits while covering substantially more of large policy docs.
    LLM_DOC_CHARS = 15000

    def _pass3_llm_fallback(self, full_text: str, missing_labels: list[str]) -> dict[str, str]:
        """
        Ask LLaMA 3.1 8B to extract sections the regex/window passes missed.

        - Tries to import and use the Ollama client from core/llm.py
        - Gracefully returns {} if Ollama is not running
        - Batches related labels together (see LLM_BATCHES) — 1 call per batch
        - Only sends batches that contain at least one missing label
        - Asks the model to return actual quoted text from the document,
          NOT a summary or paraphrase
        - Marks results with confidence = 0.7 (LLM extraction)
        """
        try:
            from core.llm import get_llm_client
            client = get_llm_client()
        except Exception as e:
            logger.warning("Pass3: Ollama not available (%s) — skipping LLM fallback", e)
            return {}

        missing_set = set(missing_labels)
        doc_excerpt  = self._select_doc_excerpt(full_text)
        recovered: dict[str, str] = {}

        for batch in LLM_BATCHES:
            # Only run this batch if it contains at least one still-missing label
            batch_needed = [l for l in batch if l in missing_set]
            if not batch_needed:
                continue

            extracted = self._llm_extract_batch(client, doc_excerpt, batch_needed, full_text)
            for label, text in extracted.items():
                if text and label in missing_set:
                    recovered[label] = text
                    missing_set.discard(label)

            if not missing_set:
                break  # all recovered — stop early

        return recovered

    def _select_doc_excerpt(self, full_text: str) -> str:
        """
        Select the most informative portion of the document for the LLM.

        Strategy:
          - If doc fits within LLM_DOC_CHARS → send the whole thing
          - Otherwise → send first 40% + last 20% of the budget
            (policy docs front-load definitions and eligibility,
             back-load fees, appeals, and communication rules)
        """
        if len(full_text) <= self.LLM_DOC_CHARS:
            return full_text

        front = int(self.LLM_DOC_CHARS * 0.60)
        back  = self.LLM_DOC_CHARS - front
        excerpt = (
            full_text[:front]
            + "\n\n[... middle portion omitted for brevity ...]\n\n"
            + full_text[-back:]
        )
        return excerpt

    @staticmethod
    def _text_in_document(extracted: str, document: str) -> bool:
        """
        Guard against LLM hallucination: verify that at least one 8-word
        consecutive chunk from the extracted text appears verbatim in the
        document (whitespace-normalised, case-insensitive).

        Returns True if the extracted text looks like a real quote from the
        document, False if it looks fabricated (e.g. the model returned the
        label description instead of actual document text).
        """
        words = extracted.split()
        if len(words) < 8:
            # Too short to test reliably — accept if non-trivially long
            return len(extracted.strip()) > 30

        doc_norm = re.sub(r"\s+", " ", document.lower())
        chunk_size = 8
        for i in range(0, len(words) - chunk_size + 1, 4):
            chunk = re.sub(r"\s+", " ", " ".join(words[i : i + chunk_size]).lower())
            if chunk in doc_norm:
                return True
        return False

    def _llm_extract_batch(
        self,
        client,
        doc_excerpt: str,
        labels: list[str],
        full_text: str = "",
    ) -> dict[str, str]:
        """
        Send one Ollama call asking for all labels in this batch.
        Returns {label: extracted_text} for labels where text was found.
        Returns {} on any failure.
        """
        # Build the per-label instruction block
        label_instructions = "\n".join(
            f'  "{label}": {LABEL_DESCRIPTIONS[label]}'
            for label in labels
        )

        prompt = f"""You are a legal document analyst specializing in domain name dispute resolution policies.

TASK: Extract verbatim text passages from the policy document below that cover each of the following topics.

IMPORTANT RULES:
- Copy the ACTUAL text from the document word-for-word. Do NOT paraphrase or summarize.
- If a topic is genuinely not covered in the document, use the value "NOT_FOUND".
- Keep each extracted passage under 600 words.
- Respond with valid JSON only. No markdown fences, no explanation outside the JSON.

TOPICS TO EXTRACT:
{label_instructions}

POLICY DOCUMENT:
{doc_excerpt}

Respond with this exact JSON structure:
{{
{chr(10).join(f'  "{l}": "extracted text or NOT_FOUND"' for l in labels)}
}}"""

        result = client.generate_json(prompt)
        if not result:
            logger.warning("Pass3: LLM returned no parseable JSON for batch %s", labels)
            return {}

        # Clean and validate the response
        validate_against = full_text or doc_excerpt
        extracted = {}
        for label in labels:
            val = result.get(label, "")
            if not val or val.strip().upper() == "NOT_FOUND" or len(val.strip()) < 30:
                logger.debug("Pass3: label '%s' returned NOT_FOUND or too short", label)
                continue
            val = val.strip()
            # Hallucination guard: reject if no 8-word chunk appears in the document
            if validate_against and not self._text_in_document(val, validate_against):
                logger.warning(
                    "Pass3: label '%s' looks hallucinated (no verbatim chunk found in doc) — discarding",
                    label,
                )
                continue
            extracted[label] = val
            logger.debug(
                "Pass3: recovered '%s' (%d chars) via LLM", label, len(val)
            )

        return extracted

    # ── Pass 1: Heading-based extraction ─────────────────────────────────

    def _pass1_heading_match(
        self, paragraphs: list[str], full_text: str
    ) -> list[DetectedSection]:
        """
        Find headings, label them, then capture text until the next heading.
        """
        heading_positions = []
        for match in self.HEADING_RE.finditer(full_text):
            heading_text = match.group(1).strip()
            label = self._classify_heading(heading_text)
            if label:
                heading_positions.append((match.start(), match.end(), heading_text, label))

        sections = []
        for i, (start, end, heading, label) in enumerate(heading_positions):
            # Text runs from end of this heading to start of next
            next_start = heading_positions[i + 1][0] if i + 1 < len(heading_positions) else len(full_text)
            section_text = full_text[end:next_start].strip()
            sections.append(DetectedSection(
                label=label, start=start, end=next_start,
                heading=heading, text=section_text, confidence=1.0,
            ))
        return sections

    # Pattern to detect TOC entry headings:
    #   "Section title ............. 12"  or  "Section title 12"  or  "Section title  12"
    TOC_ENTRY_RE = re.compile(
        r"(?:\.{3,}\s*\d+\s*$|[\s]{2,}\d+\s*$|\s\d{1,3}\s*$)"
    )

    def _classify_heading(self, heading: str) -> Optional[str]:
        """
        Match a heading string against all section patterns.
        Returns the first matching label, or None.
        Skips headings that look like TOC entries (end with page numbers/dot leaders).
        """
        # Skip TOC entry headings
        if self.TOC_ENTRY_RE.search(heading):
            return None

        heading_lower = heading.lower()
        for label, patterns in SECTION_PATTERNS.items():
            for pat in patterns:
                if re.search(pat, heading_lower, re.IGNORECASE):
                    return label
        return None

    # ── Pass 2: Sliding window for unlabelled sections ────────────────────

    def _pass2_sliding_window(
        self, found: list[DetectedSection], full_text: str
    ) -> list[DetectedSection]:
        """
        For any SECTION_LABEL not already found in Pass 1,
        slide a sentence window over the document and find the best match.
        """
        found_labels = {s.label for s in found}
        missing = [l for l in SECTION_LABELS if l not in found_labels]
        if not missing:
            return found

        sentences = self._split_sentences(full_text)
        if len(sentences) < self.WINDOW_SENTENCES:
            return found

        for label in missing:
            best_score   = 0.0
            best_window  = ""
            best_start   = 0

            patterns = SECTION_PATTERNS[label]

            for i in range(0, len(sentences) - self.WINDOW_SENTENCES + 1, self.SLIDE_STEP):
                window_sents = sentences[i: i + self.WINDOW_SENTENCES]
                window_text  = " ".join(window_sents).lower()

                matched = sum(
                    1 for pat in patterns
                    if re.search(pat, window_text, re.IGNORECASE)
                )
                score = matched / max(len(patterns), 1)

                if score > best_score:
                    best_score  = score
                    best_window = " ".join(window_sents)
                    best_start  = i

            if best_score >= self.WINDOW_THRESHOLD:
                found.append(DetectedSection(
                    label=label, start=best_start, end=best_start + self.WINDOW_SENTENCES,
                    heading=f"[sliding-window:{label}]",
                    text=best_window,
                    confidence=round(best_score, 2),
                ))
                logger.debug(
                    "Pass2 found '%s' via sliding window (score=%.2f)", label, best_score
                )

        return found

    # ── Deduplication ─────────────────────────────────────────────────────

    def _deduplicate(self, sections: list[DetectedSection]) -> list[DetectedSection]:
        """
        If the same label was detected multiple times:
          - Prefer the section with the most text (captures full content, not TOC entry)
          - On tie, prefer higher confidence
        This is critical for documents with a TOC followed by actual content
        (both match the same heading, but the real section has far more text).
        """
        best: dict[str, DetectedSection] = {}
        for s in sections:
            if s.label not in best:
                best[s.label] = s
            else:
                existing = best[s.label]
                # Prefer more text; on tie, prefer higher confidence
                if len(s.text) > len(existing.text) or (
                    len(s.text) == len(existing.text) and s.confidence > existing.confidence
                ):
                    best[s.label] = s
        return list(best.values())

    # ── Text utilities ────────────────────────────────────────────────────

    @staticmethod
    def _split_paragraphs(text: str) -> list[str]:
        paras = re.split(r"\n{2,}", text)
        return [p.strip() for p in paras if p.strip()]

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        sents = re.split(r"(?<=[.!?])\s+|\n", text)
        return [s.strip() for s in sents if len(s.strip()) > 15]


# ─────────────────────────────────────────────────────────────────────────────
# LangGraph node functions — one for each parallel parser
# Delegates to LegalDocumentParser
# ─────────────────────────────────────────────────────────────────────────────

_parser = LegalDocumentParser()


def _run_parser(doc_key: str, state: MALDCAState) -> dict:
    from core.cache import get_cache
    from config import PARSER_VERSION

    url  = state.get(f"{doc_key}_url") or ""
    text = state.get(f"{doc_key}_clean") or ""

    if not text:
        raw = state.get(f"{doc_key}_raw") or ""
        if raw:
            logger.warning("%s: clean text missing, falling back to raw text", doc_key)
            text = raw
        else:
            logger.error("%s: no text available for parsing", doc_key)
            return {
                f"{doc_key}_sections":       {},
                f"{doc_key}_total_sections": 0,
                "errors": [f"{doc_key}: no text to parse"],
            }

    # ── Section cache check ───────────────────────────────────────────────
    if url:
        cache = get_cache()
        cached_sections = cache.get_sections(url, PARSER_VERSION)
        if cached_sections is not None:
            logger.info(
                "%s: section cache hit (%d sections) — skipping parse",
                doc_key, len(cached_sections),
            )
            return {
                f"{doc_key}_sections":       cached_sections,
                f"{doc_key}_total_sections": len(cached_sections),
                "current_agent": f"parser_{doc_key}",
            }

    # ── Full parse ────────────────────────────────────────────────────────
    sections = _parser.parse(text)

    # ── Store in cache ────────────────────────────────────────────────────
    if url:
        get_cache().set_sections(url, PARSER_VERSION, sections)
        logger.debug("%s: sections stored in cache (version=%s)", doc_key, PARSER_VERSION)

    return {
        f"{doc_key}_sections":       sections,
        f"{doc_key}_total_sections": len(sections),
        "current_agent": f"parser_{doc_key}",
    }


def parse_doc1_node(state: MALDCAState) -> dict:
    logger.info("=== Parser Agent — doc1 (%s) ===", state.get("country1"))
    return _run_parser("doc1", state)


def parse_doc2_node(state: MALDCAState) -> dict:
    logger.info("=== Parser Agent — doc2 (%s) ===", state.get("country2"))
    return _run_parser("doc2", state)

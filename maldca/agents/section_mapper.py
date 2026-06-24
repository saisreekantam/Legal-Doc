# agents/section_mapper.py — Section Mapper Agent
#
# Aligns sections between two parsed DRP documents using LaBSE cosine similarity.
# This is the ONLY agent in the MALDCA pipeline that uses cosine similarity —
# it is valid here because LaBSE is a cross-lingual model trained for semantic
# equivalence across 109 languages, which is exactly what section alignment needs.
#
# Two-pass alignment strategy:
#   Pass 1 — Direct label match:
#     Sections with the same parser label are paired and verified with LaBSE.
#     Pairs above SECTION_MATCH_THRESHOLD (0.45) → "direct" match.
#     Pairs in [SECTION_FALLBACK_THRESHOLD, SECTION_MATCH_THRESHOLD) → "direct_weak".
#     Pairs below fallback → left unmatched (label coincidence, content divergence).
#
#   Pass 2 — Cross-label match:
#     For sections not matched in Pass 1, try all cross-label pairs.
#     Best scoring pair above SECTION_FALLBACK_THRESHOLD (0.35) → "cross_label".
#     Handles cases like Italy's "procedural_steps" containing UDRP "eligibility" content.
#
#   Pass 3 — Structural divergence:
#     Remaining unmatched sections are recorded as "unmatched_a" or "unmatched_b".
#     These are genuine policy divergences (e.g., "bad_faith_criteria" absent in
#     judicial docs) and are used by the comparison agent for structural scoring.
#
# Output: section_matches — list of match dicts, one per aligned or unmatched section:
#   {
#     "label_a":    str | None,   # parser label from doc1 (None if only in doc2)
#     "label_b":    str | None,   # parser label from doc2 (None if only in doc1)
#     "text_a":     str,          # section text from doc1 (empty if unmatched_b)
#     "text_b":     str,          # section text from doc2 (empty if unmatched_a)
#     "score":      float,        # LaBSE cosine similarity [0, 1]
#     "match_type": str,          # "direct" | "direct_weak" | "cross_label" |
#                                 # "unmatched_a" | "unmatched_b"
#   }
#
# LangGraph node: section_mapper_node(state) → partial state dict

import logging
from typing import Optional

import numpy as np

from config import (
    MODELS,
    SECTION_MATCH_THRESHOLD,
    SECTION_FALLBACK_THRESHOLD,
    SECTION_LABELS,
)
from core.state import MALDCAState

logger = logging.getLogger(__name__)

# Max chars of section text passed to LaBSE.
# LaBSE tokenises to 512 tokens (~350–400 words). 1500 chars ≈ 250 words —
# enough to cover the semantic content of any single policy section.
LABSE_TEXT_CHARS = 1500


# ─────────────────────────────────────────────────────────────────────────────
# LaBSE model — lazy-loaded singleton
# ─────────────────────────────────────────────────────────────────────────────

_labse_model = None


def _get_labse():
    """
    Lazy-load the LaBSE model.  Caches the instance in module scope so it is
    only loaded once per process (model is ~1.8 GB).
    Returns the model or None if sentence-transformers is unavailable.
    """
    global _labse_model
    if _labse_model is not None:
        return _labse_model

    try:
        from sentence_transformers import SentenceTransformer
        logger.info("Loading LaBSE model (first load may take a minute) …")
        _labse_model = SentenceTransformer(MODELS["labse"])
        logger.info("LaBSE model loaded.")
        return _labse_model
    except Exception as e:
        logger.error("Failed to load LaBSE model: %s", e)
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Section Mapper
# ─────────────────────────────────────────────────────────────────────────────

class SectionMapper:
    """
    Aligns sections from two DRP documents via LaBSE cosine similarity.
    Falls back to label-only matching when the model is unavailable.
    """

    def map(
        self,
        sections_a: dict[str, str],
        sections_b: dict[str, str],
        country_a: str = "doc1",
        country_b: str = "doc2",
        url_a: str = "",
        url_b: str = "",
    ) -> list[dict]:
        """
        Main entry point.

        Parameters
        ----------
        sections_a, sections_b : {section_label: text} from each parsed document
        country_a, country_b   : country names for logging
        url_a, url_b           : document URLs — used as cache keys for embeddings

        Returns
        -------
        List of match dicts (see module docstring for schema).
        """
        if not sections_a and not sections_b:
            logger.warning("SectionMapper: both documents have no sections")
            return []

        if not sections_a:
            logger.warning("SectionMapper: %s has no sections — all unmatched_b", country_a)
            return [self._unmatched_b(lb, sections_b[lb]) for lb in sections_b]

        if not sections_b:
            logger.warning("SectionMapper: %s has no sections — all unmatched_a", country_b)
            return [self._unmatched_a(la, sections_a[la]) for la in sections_a]

        model = _get_labse()
        if model is None:
            logger.warning(
                "SectionMapper: LaBSE unavailable — falling back to label-only matching"
            )
            return self._label_only_fallback(sections_a, sections_b)

        return self._labse_align(
            model, sections_a, sections_b, country_a, country_b, url_a, url_b
        )

    # ── LaBSE alignment ───────────────────────────────────────────────────────

    def _encode_sections(
        self,
        model,
        sections: dict[str, str],
        url: str,
        country: str,
    ) -> tuple[list[str], np.ndarray]:
        """
        Encode section texts with LaBSE. Returns (labels, embedding_matrix).
        Checks and populates the document_embeddings cache keyed by
        (url, "labse_" + PARSER_VERSION) so the same document is never
        re-encoded across multiple pairs in a batch run.
        """
        from core.cache import get_cache
        from config import PARSER_VERSION

        labels = list(sections.keys())
        model_key = f"labse_{PARSER_VERSION}"

        # Cache check — stored as {label: vector} dict
        if url:
            cached = get_cache().get_embedding(url, model_key)
            if cached is not None:
                # Retrieve only the labels present in current sections (order matters)
                cached_labels = [l for l in labels if l in cached]
                if len(cached_labels) == len(labels):
                    logger.info(
                        "SectionMapper: embedding cache hit for %s (%d sections)",
                        country, len(labels),
                    )
                    emb_matrix = np.stack([cached[l] for l in labels])
                    return labels, emb_matrix

        # Encode fresh
        texts = [sections[l][:LABSE_TEXT_CHARS] for l in labels]
        emb_matrix = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

        # Store in cache
        if url:
            emb_dict = {label: emb_matrix[i] for i, label in enumerate(labels)}
            get_cache().set_embedding(url, model_key, emb_dict)
            logger.debug("SectionMapper: embeddings cached for %s", country)

        return labels, emb_matrix

    def _labse_align(
        self,
        model,
        sections_a: dict[str, str],
        sections_b: dict[str, str],
        country_a: str,
        country_b: str,
        url_a: str = "",
        url_b: str = "",
    ) -> list[dict]:
        # Encode both documents — uses cache when available
        logger.info(
            "SectionMapper: encoding %d (%s) + %d (%s) sections with LaBSE",
            len(sections_a), country_a, len(sections_b), country_b,
        )
        labels_a, emb_a = self._encode_sections(model, sections_a, url_a, country_a)
        labels_b, emb_b = self._encode_sections(model, sections_b, url_b, country_b)

        # Similarity matrix: shape (|A|, |B|)
        sim = np.dot(emb_a, emb_b.T)

        matches: list[dict]  = []
        matched_a: set[str] = set()
        matched_b: set[str] = set()

        # ── Pass 1: Direct label match ─────────────────────────────────────
        for i, la in enumerate(labels_a):
            if la not in labels_b:
                continue
            j = labels_b.index(la)
            score = float(sim[i, j])

            if score >= SECTION_MATCH_THRESHOLD:
                match_type = "direct"
            elif score >= SECTION_FALLBACK_THRESHOLD:
                match_type = "direct_weak"
            else:
                # Same label but semantically divergent — leave for cross-label pass
                logger.debug(
                    "Pass1: label '%s' same but score %.3f < fallback — skipping", la, score
                )
                continue

            matches.append({
                "label_a":    la,
                "label_b":    la,
                "text_a":     sections_a[la],
                "text_b":     sections_b[la],
                "score":      round(score, 4),
                "match_type": match_type,
            })
            matched_a.add(la)
            matched_b.add(la)
            logger.debug("Pass1 [%s]: %s ↔ %s  score=%.3f", match_type, la, la, score)

        # ── Pass 2: Cross-label match for remaining sections ───────────────
        unmatched_i = [i for i, la in enumerate(labels_a) if la not in matched_a]
        unmatched_j = [j for j, lb in enumerate(labels_b) if lb not in matched_b]

        # Greedy: for each unmatched A section, find the best unmatched B section
        # O(|unmatched_a| × |unmatched_b|) — at most 11×11 = 121 comparisons
        remaining_j = list(unmatched_j)
        for i in unmatched_i:
            la = labels_a[i]
            best_score = SECTION_FALLBACK_THRESHOLD - 1e-9   # must exceed threshold
            best_j_idx = -1

            for idx, j in enumerate(remaining_j):
                score = float(sim[i, j])
                if score > best_score:
                    best_score = score
                    best_j_idx = idx

            if best_j_idx >= 0 and best_score >= SECTION_FALLBACK_THRESHOLD:
                j = remaining_j[best_j_idx]
                lb = labels_b[j]
                matches.append({
                    "label_a":    la,
                    "label_b":    lb,
                    "text_a":     sections_a[la],
                    "text_b":     sections_b[lb],
                    "score":      round(best_score, 4),
                    "match_type": "cross_label",
                })
                matched_a.add(la)
                matched_b.add(lb)
                remaining_j.pop(best_j_idx)
                logger.debug(
                    "Pass2 [cross_label]: %s (%s) ↔ %s (%s)  score=%.3f",
                    la, country_a, lb, country_b, best_score,
                )

        # ── Pass 3: Structural divergence — record unmatched sections ──────
        for la in labels_a:
            if la not in matched_a:
                matches.append(self._unmatched_a(la, sections_a[la]))
                logger.debug("Pass3 [unmatched_a]: %s absent in %s", la, country_b)

        for lb in labels_b:
            if lb not in matched_b:
                matches.append(self._unmatched_b(lb, sections_b[lb]))
                logger.debug("Pass3 [unmatched_b]: %s absent in %s", lb, country_a)

        self._log_summary(matches, country_a, country_b)
        return matches

    # ── Label-only fallback (no LaBSE) ────────────────────────────────────────

    def _label_only_fallback(
        self,
        sections_a: dict[str, str],
        sections_b: dict[str, str],
    ) -> list[dict]:
        """
        When LaBSE is unavailable: match by label identity only.
        Score is 0.5 (neutral) for all matches — no semantic verification.
        """
        logger.warning(
            "SectionMapper: label-only fallback active — scores are not LaBSE-verified"
        )
        matches = []
        for la in sections_a:
            if la in sections_b:
                matches.append({
                    "label_a": la, "label_b": la,
                    "text_a":  sections_a[la], "text_b": sections_b[la],
                    "score":   0.5,
                    "match_type": "label_only_fallback",
                })
            else:
                matches.append(self._unmatched_a(la, sections_a[la]))

        for lb in sections_b:
            if lb not in sections_a:
                matches.append(self._unmatched_b(lb, sections_b[lb]))

        return matches

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _unmatched_a(label: str, text: str) -> dict:
        return {
            "label_a": label, "label_b": None,
            "text_a":  text,  "text_b":  "",
            "score":   0.0,
            "match_type": "unmatched_a",
        }

    @staticmethod
    def _unmatched_b(label: str, text: str) -> dict:
        return {
            "label_a": None,  "label_b": label,
            "text_a":  "",    "text_b":  text,
            "score":   0.0,
            "match_type": "unmatched_b",
        }

    @staticmethod
    def _log_summary(matches: list[dict], country_a: str, country_b: str) -> None:
        counts = {}
        for m in matches:
            counts[m["match_type"]] = counts.get(m["match_type"], 0) + 1

        direct      = counts.get("direct", 0)
        direct_weak = counts.get("direct_weak", 0)
        cross       = counts.get("cross_label", 0)
        ua          = counts.get("unmatched_a", 0)
        ub          = counts.get("unmatched_b", 0)

        logger.info(
            "SectionMapper (%s ↔ %s): %d direct, %d direct_weak, %d cross_label, "
            "%d unmatched_a, %d unmatched_b  (total=%d)",
            country_a, country_b,
            direct, direct_weak, cross, ua, ub, len(matches),
        )


# ─────────────────────────────────────────────────────────────────────────────
# Match summary helpers — used by comparison agent
# ─────────────────────────────────────────────────────────────────────────────

def get_matched_pairs(section_matches: list[dict]) -> list[dict]:
    """Return only matches where both sides have content (score > 0)."""
    return [m for m in section_matches if m["score"] > 0]


def get_structural_coverage(section_matches: list[dict]) -> dict:
    """
    Compute structural coverage metrics from a section_matches list.

    Returns
    -------
    {
        "total_canonical":   int,   # len(SECTION_LABELS)
        "matched":           int,   # sections with score > 0 in both docs
        "unmatched_a":       int,   # in doc1 only
        "unmatched_b":       int,   # in doc2 only
        "coverage_ratio":    float, # matched / total_canonical
        "direct_mean_score": float, # mean LaBSE score for direct matches
    }
    """
    matched = [m for m in section_matches if m["score"] >= SECTION_FALLBACK_THRESHOLD]
    ua      = [m for m in section_matches if m["match_type"] == "unmatched_a"]
    ub      = [m for m in section_matches if m["match_type"] == "unmatched_b"]

    direct_scores = [
        m["score"] for m in section_matches
        if m["match_type"] in ("direct", "direct_weak")
    ]
    direct_mean = round(float(np.mean(direct_scores)), 4) if direct_scores else 0.0

    total = len(SECTION_LABELS)
    return {
        "total_canonical":   total,
        "matched":           len(matched),
        "unmatched_a":       len(ua),
        "unmatched_b":       len(ub),
        "coverage_ratio":    round(len(matched) / total, 4) if total else 0.0,
        "direct_mean_score": direct_mean,
    }


# ─────────────────────────────────────────────────────────────────────────────
# LangGraph node
# ─────────────────────────────────────────────────────────────────────────────

_mapper = SectionMapper()


def section_mapper_node(state: MALDCAState) -> dict:
    """
    LangGraph node: align sections from doc1 and doc2.
    Replaces the stub in orchestrator.py.
    """
    country1 = state.get("country1", "doc1")
    country2 = state.get("country2", "doc2")
    logger.info("=== Section Mapper Agent (%s ↔ %s) ===", country1, country2)

    sections1 = state.get("doc1_sections") or {}
    sections2 = state.get("doc2_sections") or {}

    if not sections1 and not sections2:
        logger.error("section_mapper: both doc1_sections and doc2_sections are empty")
        return {
            "section_matches": [],
            "current_agent":   "section_mapper",
            "errors":          ["section_mapper: no sections available from either document"],
        }

    matches = _mapper.map(
        sections1, sections2, country1, country2,
        url_a=state.get("doc1_url", ""),
        url_b=state.get("doc2_url", ""),
    )
    coverage = get_structural_coverage(matches)

    logger.info(
        "section_mapper: coverage=%s", coverage
    )

    return {
        "section_matches": matches,
        "current_agent":   "section_mapper",
    }

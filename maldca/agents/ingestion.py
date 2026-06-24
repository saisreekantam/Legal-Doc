# agents/ingestion.py — Ingestion Agent
# Merged: Document Retrieval + Multilingual Preprocessing + Context Enrichment
#
# Responsibilities per document:
#   1. Fetch raw text from URL (PDF → pdfplumber, HTML → BeautifulSoup)
#   2. Detect original language
#   3. Extract deontic profile from ORIGINAL language text (before translation)
#   4. Translate to English if needed (Helsinki-NLP opus-mt models)
#   5. Enrich with country metadata (mechanism_type, legal_system, etc.)
#
# LangGraph signature: (state) → partial state dict

import io
import logging
import re
import time
from typing import Optional

import requests
from langdetect import detect, LangDetectException

from config import (
    KNOWN_MECHANISMS,
    KNOWN_LEGAL_SYSTEMS,
    KNOWN_LANGUAGES,
    DEONTIC_KEYWORDS,
    TRANSLATION_MODELS,
    ENGLISH_VARIANTS,
    MIN_TEXT_LENGTH_FOR_LANGDETECT,
    CORPUS_DIR,
)
from core.state import MALDCAState

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Document Retrieval
# ─────────────────────────────────────────────────────────────────────────────

class DocumentRetriever:
    HEADERS = {
        "User-Agent": (
            "Mozilla/5.0 (compatible; MALDCA-Research/2.0; "
            "+https://iiitb.ac.in/research)"
        )
    }
    TIMEOUT  = 30   # seconds
    MAX_RETRIES = 3

    def fetch(self, url: str) -> Optional[str]:
        """
        Fetch a document from URL. Supports:
          - Local file paths  (file:// or absolute path)
          - PDF URLs          (detected by Content-Type or .pdf extension)
          - HTML/text URLs
        Returns raw text or None on failure.
        """
        if url.startswith("file://") or url.startswith("/"):
            return self._read_local(url.replace("file://", ""))

        for attempt in range(1, self.MAX_RETRIES + 1):
            try:
                resp = requests.get(
                    url, headers=self.HEADERS, timeout=self.TIMEOUT,
                    allow_redirects=True,
                )
                resp.raise_for_status()

                content_type = resp.headers.get("Content-Type", "")
                if "pdf" in content_type or url.lower().endswith(".pdf"):
                    return self._extract_pdf(resp.content)
                else:
                    return self._extract_html(resp.text)

            except requests.exceptions.HTTPError as e:
                if e.response.status_code == 404:
                    logger.error("404 Not Found: %s", url)
                    return None
                logger.warning("HTTP %s on attempt %d: %s", e.response.status_code, attempt, url)

            except requests.exceptions.Timeout:
                logger.warning("Timeout on attempt %d: %s", attempt, url)

            except requests.exceptions.RequestException as e:
                logger.error("Request error: %s — %s", url, e)
                return None

            if attempt < self.MAX_RETRIES:
                time.sleep(2 ** attempt)

        logger.error("Failed to fetch after %d attempts: %s", self.MAX_RETRIES, url)
        return None

    def _read_local(self, path: str) -> Optional[str]:
        try:
            with open(path, "rb") as f:
                content = f.read()
            if path.lower().endswith(".pdf"):
                return self._extract_pdf(content)
            return content.decode("utf-8", errors="replace")
        except FileNotFoundError:
            logger.error("Local file not found: %s", path)
            return None

    def _extract_pdf(self, content: bytes) -> Optional[str]:
        try:
            import pdfplumber
            with pdfplumber.open(io.BytesIO(content)) as pdf:
                pages = [p.extract_text() or "" for p in pdf.pages]
            text = "\n".join(pages)
            return self._clean_whitespace(text)
        except Exception as e:
            logger.error("PDF extraction failed: %s", e)
            return None

    def _extract_html(self, html: str) -> str:
        try:
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(html, "html.parser")
            # Remove nav, script, style, header, footer
            for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
                tag.decompose()
            text = soup.get_text(separator="\n")
            return self._clean_whitespace(text)
        except Exception as e:
            logger.error("HTML extraction failed: %s", e)
            return html  # return raw if parsing fails

    @staticmethod
    def _clean_whitespace(text: str) -> str:
        # Collapse 3+ blank lines to 2, normalize spaces
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"[ \t]+", " ", text)
        return text.strip()


# ─────────────────────────────────────────────────────────────────────────────
# Language Detection
# ─────────────────────────────────────────────────────────────────────────────

def detect_language(text: str) -> str:
    """
    Detect the primary language of the document.
    Returns ISO 639-1 code (e.g. "en", "pl", "ar").
    Falls back to "en" if text is too short or detection fails.
    """
    sample = text[:3000]   # langdetect is fast; 3k chars is sufficient
    if len(sample.strip()) < MIN_TEXT_LENGTH_FOR_LANGDETECT:
        logger.warning("Text too short for language detection — defaulting to 'en'")
        return "en"
    try:
        lang = detect(sample)
        logger.debug("Detected language: %s", lang)
        return lang
    except LangDetectException:
        logger.warning("Language detection failed — defaulting to 'en'")
        return "en"


# ─────────────────────────────────────────────────────────────────────────────
# Deontic Profile Extraction
# MUST run on ORIGINAL language text before translation
# ─────────────────────────────────────────────────────────────────────────────

def extract_deontic_profile(text: str, lang: str) -> dict:
    """
    Compute deontic profile vector δ(d) = (φ_SHALL, φ_MAY, φ_MUST_NOT).
    Each φ = count of sentences containing that modal class / total sentences.

    Run on ORIGINAL language text to avoid translation artifacts flattening
    modal distinctions (mBART / opus-mt sometimes collapses "may" and "shall").
    """
    # Fallback to English keywords if language not in dict
    keywords = DEONTIC_KEYWORDS.get(lang, DEONTIC_KEYWORDS["en"])

    # Sentence splitting — simple but sufficient for legal text
    sentences = re.split(r"(?<=[.!?])\s+|\n", text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
    total = max(len(sentences), 1)

    def count_sentences(kw_list: list[str]) -> int:
        return sum(
            1 for s in sentences
            if any(kw in s.lower() for kw in kw_list)
        )

    shall    = count_sentences(keywords["SHALL"])
    may      = count_sentences(keywords["MAY"])
    must_not = count_sentences(keywords["MUST_NOT"])

    profile = {
        "SHALL":           round(shall    / total, 4),
        "MAY":             round(may      / total, 4),
        "MUST_NOT":        round(must_not / total, 4),
        "total_sentences": len(sentences),
        "lang":            lang,
    }
    logger.debug("Deontic profile (%s): %s", lang, profile)
    return profile


# ─────────────────────────────────────────────────────────────────────────────
# Translation — Helsinki-NLP opus-mt models
# Loaded lazily and cached in memory per language pair
# ─────────────────────────────────────────────────────────────────────────────

_translation_pipelines: dict = {}


def _get_translation_pipeline(src_lang: str):
    """
    Lazy-load the Helsinki-NLP translation pipeline for src_lang → English.
    Caches the pipeline so it's only loaded once per language.
    """
    if src_lang in _translation_pipelines:
        return _translation_pipelines[src_lang]

    model_name = TRANSLATION_MODELS.get(src_lang)
    if not model_name:
        logger.warning(
            "No translation model for lang '%s' — returning text untranslated.", src_lang
        )
        return None

    try:
        from transformers import pipeline as hf_pipeline
        logger.info("Loading translation model: %s (first load may take a minute)", model_name)
        pipe = hf_pipeline(
            "translation",
            model=model_name,
            device=-1,       # CPU; set to 0 for GPU if available
            max_length=512,
        )
        _translation_pipelines[src_lang] = pipe
        logger.info("Translation model loaded: %s", model_name)
        return pipe
    except Exception as e:
        logger.error("Failed to load translation model %s: %s", model_name, e)
        return None


def translate_to_english(text: str, src_lang: str) -> str:
    """
    Translate text from src_lang to English.
    - Splits long documents into 400-word chunks (model max_length constraint).
    - Returns original text if translation model unavailable.
    """
    if src_lang in ENGLISH_VARIANTS or src_lang == "en":
        return text   # no translation needed

    pipe = _get_translation_pipeline(src_lang)
    if pipe is None:
        logger.warning("Returning untranslated text for lang '%s'", src_lang)
        return text

    # Chunk text into ~400-word segments (opus-mt has 512 token limit)
    words  = text.split()
    chunks = [" ".join(words[i:i+400]) for i in range(0, len(words), 400)]

    translated_chunks = []
    for i, chunk in enumerate(chunks):
        try:
            result = pipe(chunk)
            translated_chunks.append(result[0]["translation_text"])
        except Exception as e:
            logger.warning("Translation failed on chunk %d: %s", i, e)
            translated_chunks.append(chunk)   # keep original chunk on failure

    translated = " ".join(translated_chunks)
    logger.debug(
        "Translated %d words (%s → en), result: %d words",
        len(words), src_lang, len(translated.split()),
    )
    return translated


# ─────────────────────────────────────────────────────────────────────────────
# Context Enrichment
# ─────────────────────────────────────────────────────────────────────────────

def enrich_context(country: str, url: str) -> dict:
    """
    Build metadata dict for a country/document.
    Primary source: KNOWN_* dicts in config.py (derived from Wang et al. corpus CSV).
    """
    mechanism = KNOWN_MECHANISMS.get(country)
    if mechanism is None:
        # Try to infer from URL — crude but better than None
        url_lower = url.lower()
        if any(k in url_lower for k in ["court", "judicial", "tribunal"]):
            mechanism = "judicial"
        elif any(k in url_lower for k in ["wipo", "forum", "nat", "panel"]):
            mechanism = "administrative"
        else:
            mechanism = "administrative"   # UDRP-aligned default
        logger.warning(
            "Unknown mechanism for '%s' — inferred '%s' from URL", country, mechanism
        )

    return {
        "country":        country,
        "mechanism_type": mechanism,
        "legal_system":   KNOWN_LEGAL_SYSTEMS.get(country, "unknown"),
        "language":       KNOWN_LANGUAGES.get(country, "en"),
        "url":            url,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Ingestion Agent — LangGraph node function
# ─────────────────────────────────────────────────────────────────────────────

def ingestion_agent(state: MALDCAState) -> dict:
    """
    LangGraph node: processes both documents sequentially.
    Returns a partial state dict with all ingestion outputs populated.

    Document-level cache (document_texts table):
      On cache hit  — skip PDF fetch, language detection, translation, deontic.
      On cache miss — run full pipeline then store result for future pairs.
    """
    logger.info("=== Ingestion Agent ===")
    from core.cache import get_cache
    cache     = get_cache()
    retriever = DocumentRetriever()
    updates: dict = {}
    errors: list[str] = []

    for doc_key, url_key, country_key in [
        ("doc1", "doc1_url", "country1"),
        ("doc2", "doc2_url", "country2"),
    ]:
        url     = state[url_key]
        country = state[country_key]

        # ── Cache check ───────────────────────────────────────────────────
        cached = cache.get_document(url)
        if cached:
            logger.info("[%s] Document cache hit — skipping fetch/translate", doc_key)
            # meta is always recomputed so country name is always fresh in state
            meta = enrich_context(country, url)
            updates.update({
                f"{doc_key}_raw":      cached["raw_text"],
                f"{doc_key}_clean":    cached["clean_text"],
                f"{doc_key}_language": cached["language"],
                f"{doc_key}_deontic":  cached["deontic"] or _empty_deontic(),
                f"{doc_key}_meta":     meta,
            })
            continue

        logger.info("[%s] Fetching: %s", doc_key, url[:80])

        # ── Step 1: Retrieve ──────────────────────────────────────────────
        raw_text = retriever.fetch(url)
        if raw_text is None or len(raw_text.strip()) < 100:
            err = f"{doc_key}: retrieval failed or empty document — {url}"
            logger.error(err)
            errors.append(err)
            updates.update({
                f"{doc_key}_raw":      "",
                f"{doc_key}_clean":    "",
                f"{doc_key}_language": "en",
                f"{doc_key}_deontic":  _empty_deontic(),
                f"{doc_key}_meta":     enrich_context(country, url),
            })
            continue

        logger.info("[%s] Fetched %d chars", doc_key, len(raw_text))

        # ── Step 2: Language detection ─────────────────────────────────────
        lang = detect_language(raw_text)
        updates[f"{doc_key}_language"] = lang
        logger.info("[%s] Language: %s", doc_key, lang)

        # ── Step 3: Deontic extraction on ORIGINAL text ────────────────────
        deontic = extract_deontic_profile(raw_text, lang)
        updates[f"{doc_key}_deontic"] = deontic
        logger.info(
            "[%s] Deontic — SHALL: %.3f, MAY: %.3f, MUST_NOT: %.3f (%d sentences)",
            doc_key, deontic["SHALL"], deontic["MAY"], deontic["MUST_NOT"],
            deontic["total_sentences"],
        )

        # ── Step 4: Translate if needed ────────────────────────────────────
        if lang not in ENGLISH_VARIANTS and lang != "en":
            logger.info("[%s] Translating %s → en …", doc_key, lang)
            clean_text = translate_to_english(raw_text, lang)
        else:
            clean_text = DocumentRetriever._clean_whitespace(raw_text)
        updates[f"{doc_key}_raw"]   = raw_text
        updates[f"{doc_key}_clean"] = clean_text

        # ── Step 5: Context enrichment ─────────────────────────────────────
        meta = enrich_context(country, url)
        updates[f"{doc_key}_meta"] = meta
        logger.info("[%s] Mechanism: %s, Legal system: %s", doc_key,
                    meta["mechanism_type"], meta["legal_system"])

        # ── Store in cache ────────────────────────────────────────────────
        cache.set_document(url, raw_text, clean_text, lang, deontic, meta)
        logger.debug("[%s] Stored in document cache", doc_key)

    updates["current_agent"] = "ingestion_done"
    if errors:
        updates["errors"] = errors

    return updates


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _empty_deontic() -> dict:
    return {"SHALL": 0.0, "MAY": 0.0, "MUST_NOT": 0.0, "total_sentences": 0, "lang": "en"}

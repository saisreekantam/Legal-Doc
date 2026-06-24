# config.py — MALDCA Central Configuration

import os
from pathlib import Path

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent
DATA_DIR    = BASE_DIR / "data"
CORPUS_DIR  = DATA_DIR / "corpus"
CACHE_DB    = DATA_DIR / "cache.db"
RESULTS_DIR = BASE_DIR / "results"
PDF_DIR     = DATA_DIR / "wang_10_countries"

# ─────────────────────────────────────────────
# Model version — increment when weights/models change
# ─────────────────────────────────────────────
MODEL_VERSION  = "v2.7"   # removed false arbitration_rules_apply override; +5 countries (IoM/EE/IS/SI/KW)
PARSER_VERSION = "v1.2"   # bump when parser logic/patterns change to invalidate section cache

# ─────────────────────────────────────────────
# Open-source LLM via Ollama
# Primary model for attribute extraction + reasoning
# Run: ollama pull llama3.1:8b  (or mistral:7b as fallback)
# ─────────────────────────────────────────────
OLLAMA_BASE_URL    = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_PRIMARY_MODEL  = os.getenv("OLLAMA_MODEL", "qwen3:14b")
OLLAMA_FALLBACK_MODEL = "llama3.1:8b"
OLLAMA_TIMEOUT     = 240   # seconds — increased for qwen3 thinking mode

# ─────────────────────────────────────────────
# LLM backend selection
#   "ollama"         — default, uses Ollama HTTP API (grammar-constrained JSON)
#   "hf_transformers" — loads Qwen3-14B in-process via transformers
#                       (used on hosts where Ollama can't store/pull models,
#                       e.g. shared servers with full system partitions)
# ─────────────────────────────────────────────
LLM_BACKEND   = os.getenv("MALDCA_LLM_BACKEND", "ollama")
HF_MODEL_PATH = os.getenv(
    "MALDCA_HF_MODEL_PATH",
    os.path.expanduser(
        "~/.cache/huggingface/models--Qwen--Qwen3-14B/snapshots/"
        "40c069824f4251a91eefaf281ebe4c544efd3e18"
    ),
)
HF_DEVICE = os.getenv("MALDCA_HF_DEVICE", "cuda:1")

# ─────────────────────────────────────────────
# Embedding models (HuggingFace — local)
# ─────────────────────────────────────────────
MODELS = {
    "legal_bert": "nlpaueb/legal-bert-base-uncased",      # section classification
    "labse":      "sentence-transformers/LaBSE",           # cross-lingual section matching
    "mpnet":      "paraphrase-multilingual-mpnet-base-v2", # CC dimension scoring
}

# ─────────────────────────────────────────────
# Translation — Helsinki-NLP opus-mt (lightweight, ~300 MB each)
# Loaded lazily — only when the source language is detected
# ─────────────────────────────────────────────
TRANSLATION_MODELS = {
    "pl": "Helsinki-NLP/opus-mt-pl-en",
    "nl": "Helsinki-NLP/opus-mt-nl-en",
    "tr": "Helsinki-NLP/opus-mt-tr-en",
    "ar": "Helsinki-NLP/opus-mt-ar-en",
    "ms": "Helsinki-NLP/opus-mt-ms-en",
    "it": "Helsinki-NLP/opus-mt-it-en",
    "fr": "Helsinki-NLP/opus-mt-fr-en",
    "de": "Helsinki-NLP/opus-mt-de-en",
}
# Languages that don't need translation
ENGLISH_VARIANTS = {"en", "en-gb", "en-us"}

# ─────────────────────────────────────────────
# MDCS Weights (v2 — justified in Implementation_v2.md §2)
# ─────────────────────────────────────────────
MDCS_WEIGHTS = {
    "functional_equivalence": 0.35,
    "procedural_similarity":  0.25,
    "outcome_similarity":     0.20,
    "conceptual_coverage":    0.10,
    "normative_force":        0.10,
}

WEIGHT_SENSITIVITY_BOUNDS = {
    "functional_equivalence": (0.30, 0.40),
    "procedural_similarity":  (0.20, 0.30),
    "outcome_similarity":     (0.15, 0.25),
    "conceptual_coverage":    (0.05, 0.15),
    "normative_force":        (0.05, 0.15),
}

# ─────────────────────────────────────────────
# Thresholds
# ─────────────────────────────────────────────
MECHANISM_GUARD_ALPHA         = 0.15   # penalty scalar for cross-mechanism pairs
FPR_THRESHOLD                 = 0.20   # above this = semantic false positive
SECTION_MATCH_THRESHOLD       = 0.45   # LaBSE cosine — standard section alignment
SECTION_FALLBACK_THRESHOLD    = 0.35   # LaBSE cosine — sliding window fallback
MIN_SENTENCES_FOR_NF          = 10     # below this → NF = 0.5 (neutral)
EXTRACTION_CONFIDENCE_THRESHOLD = 0.6  # below this → flag attribute for review
MIN_TEXT_LENGTH_FOR_LANGDETECT = 50    # chars — below this, default to "en"

# ─────────────────────────────────────────────
# Known dispute mechanisms for Wang et al. 10 countries
# Source: combined_ndrp_corpus_with_enhanced_urls.csv Dispute_Mechanism column
# ─────────────────────────────────────────────
KNOWN_MECHANISMS = {
    "USA":         "administrative",
    "Canada":      "administrative",
    "UAE":         "administrative",
    "Australia":   "administrative",
    "Ireland":     "administrative",
    "UK":          "administrative",
    "India":       "administrative",
    "Netherlands": "administrative",
    "Malaysia":    "administrative",
    "Turkey":      "administrative",
    "Italy":       "administrative",  # ITDRP administered by Registro.it commission
    "Poland":      "judicial",        # key contrast case
    "Dominica":    "judicial",        # canonical false positive case
    "UK":          "administrative",  # Nominet DRS — administrative panel
    "Netherlands": "administrative",  # SIDN — administrative proceedings
    "Taiwan":      "administrative",  # TWNIC — administrative panel
    "UDRP":        "administrative",  # ICANN reference document
    "SouthAfrica": "administrative",  # ZADNA — SAIIPL/AFSA accredited ADR providers
    "HongKong":    "administrative",  # HKIRC DNDRP — mirrors UDRP Paragraph 4 structure
    "SaudiArabia": "administrative",  # CST/SaudiNIC SDRP — administrative proceedings (Art. 7)
    "Switzerland": "administrative",  # SWITCH Verfahrensreglement — arbitration-like proceedings
    "Serbia":      "administrative",  # RNIDS Pravilnik — Committee + Arbitration Panel
    "Vietnam":     "judicial",        # VNNIC — no administrative mechanism, routes to courts/arbitration (Decree 72/2013)
    "Kazakhstan":  "judicial",        # KazNIC explicitly neither arbitrates nor resolves disputes
    "IsleOfMan":   "administrative",  # .IM DRP — Designated Official panel, 15-day response window
    "Estonia":     "administrative",  # EIF Domain Disputes Committee — administrative, not arbitration
    "Iceland":     "administrative",  # ISNIC Board of Appeals — district-court-qualified member
    "Slovenia":    "administrative",  # Register.si ADR — five independent arbiters
    "Kuwait":      "judicial",        # CITRA Complaints Policy explicitly excludes trademark/legitimate-interest disputes
}

KNOWN_LEGAL_SYSTEMS = {
    "USA":         "common_law",
    "Canada":      "mixed",
    "UAE":         "mixed",
    "Australia":   "common_law",
    "Ireland":     "common_law",
    "UK":          "common_law",
    "India":       "common_law",
    "Netherlands": "civil_law",
    "Malaysia":    "mixed",
    "Turkey":      "civil_law",
    "Italy":       "civil_law",
    "Poland":      "civil_law",
    "Dominica":    "common_law",
    "UK":          "common_law",
    "Netherlands": "civil_law",
    "Taiwan":      "civil_law",
    "UDRP":        "administrative",
    "SouthAfrica": "mixed",
    "HongKong":    "common_law",
    "SaudiArabia": "civil_law",      # Sharia-influenced
    "Switzerland": "civil_law",
    "Serbia":      "civil_law",
    "Vietnam":     "civil_law",      # socialist/civil mix
    "Kazakhstan":  "civil_law",
    "IsleOfMan":   "common_law",     # British Crown dependency
    "Estonia":     "civil_law",      # Nordic civil law
    "Iceland":     "civil_law",      # Scandinavian civil law
    "Slovenia":    "civil_law",      # post-socialist civil law
    "Kuwait":      "civil_law",      # Kuwaiti civil/sharia-influenced
}

KNOWN_LANGUAGES = {
    "USA":         "en",
    "Canada":      "en",
    "UAE":         "ar",
    "Australia":   "en",
    "Ireland":     "en",
    "UK":          "en",
    "India":       "en",
    "Netherlands": "nl",
    "Malaysia":    "ms",
    "Turkey":      "tr",
    "Italy":       "it",
    "Poland":      "pl",
    "Dominica":    "en",
    "UK":          "en",
    "Netherlands": "nl",
    "Taiwan":      "en",   # English translation provided
    "UDRP":        "en",
    "SouthAfrica": "en",
    "HongKong":    "en",
    "SaudiArabia": "ar",
    "Switzerland": "de",   # sourced doc is the German Verfahrensreglement
    "Serbia":      "sr",   # sourced doc is the Cyrillic Pravilnik
    "Vietnam":     "en",   # VNNIC official English-language policy statement
    "Kazakhstan":  "en",   # sourced doc is KazNIC's English-language policy text
    "IsleOfMan":   "en",   # .IM DRP official English document
    "Estonia":     "en",   # EIF rules available in English
    "Iceland":     "en",   # ISNIC naming policy English version
    "Slovenia":    "en",   # Register.si ADR guidelines English version
    "Kuwait":      "en",   # CITRA Complaints Policy English PDF
}

# ─────────────────────────────────────────────
# Deontic keywords — multilingual
# Applied to ORIGINAL language text before translation
# ─────────────────────────────────────────────
DEONTIC_KEYWORDS = {
    "en": {
        "SHALL":    ["shall", "must", "is required to", "is obligated to",
                     "are required", "is mandatory", "shall be required"],
        "MAY":      ["may", "can", "is permitted to", "is allowed to",
                     "is entitled to", "may be", "is authorized to"],
        "MUST_NOT": ["shall not", "must not", "may not", "is prohibited",
                     "cannot", "is not permitted", "are prohibited"],
    },
    "pl": {
        "SHALL":    ["musi", "jest zobowiązany", "powinien", "należy",
                     "jest wymagane", "jest obowiązany"],
        "MAY":      ["może", "jest uprawniony", "wolno", "ma prawo",
                     "jest dozwolone"],
        "MUST_NOT": ["nie może", "jest zabronione", "nie wolno",
                     "nie jest dozwolone", "jest zakazane"],
    },
    "nl": {
        "SHALL":    ["moet", "dient", "is verplicht", "zal", "dienen te",
                     "zijn verplicht"],
        "MAY":      ["mag", "kan", "is bevoegd", "is toegestaan",
                     "mogen", "kunnen"],
        "MUST_NOT": ["mag niet", "is verboden", "niet toegestaan",
                     "mogen niet", "is niet toegestaan"],
    },
    "tr": {
        "SHALL":    ["gerekir", "zorunludur", "yükümlüdür", "şarttır",
                     "mecburidir", "yapmak zorundadır"],
        "MAY":      ["olabilir", "yapabilir", "yetkilidir", "caizdir",
                     "mümkündür"],
        "MUST_NOT": ["yapamaz", "yasaktır", "izin verilmez", "olamaz",
                     "mümkün değildir"],
    },
    "ar": {
        "SHALL":    ["يجب", "ينبغي", "يلتزم", "يتعين", "يستوجب", "يتعين عليه"],
        "MAY":      ["يجوز", "يمكن", "يحق", "مسموح", "له الحق"],
        "MUST_NOT": ["لا يجوز", "يُحظر", "ممنوع", "لا يمكن", "محظور"],
    },
    "ms": {
        "SHALL":    ["hendaklah", "mestilah", "wajib", "perlu",
                     "dikehendaki", "diwajibkan"],
        "MAY":      ["boleh", "dibenarkan", "diizinkan", "harus",
                     "diperbolehkan"],
        "MUST_NOT": ["tidak boleh", "dilarang", "tidak dibenarkan",
                     "tidak diizinkan", "adalah dilarang"],
    },
    "it": {
        "SHALL":    ["deve", "è obbligato", "è tenuto", "dovrà",
                     "è necessario", "è obbligatorio"],
        "MAY":      ["può", "è autorizzato", "è consentito", "è permesso",
                     "è possibile"],
        "MUST_NOT": ["non può", "è vietato", "non è consentito",
                     "non è permesso", "è proibito"],
    },
    "de": {
        "SHALL":    ["muss", "hat zu", "ist verpflichtet", "ist erforderlich",
                     "sind verpflichtet", "muss erfolgen"],
        "MAY":      ["kann", "darf", "ist berechtigt", "ist befugt",
                     "ist gestattet", "können"],
        "MUST_NOT": ["darf nicht", "ist verboten", "ist untersagt",
                     "dürfen nicht", "nicht zulässig"],
    },
    "sr": {
        "SHALL":    ["мора", "дужан је", "обавезан је", "потребно је",
                     "неопходно је", "у обавези"],
        "MAY":      ["може", "има право", "овлашћен је", "дозвољено је", "сме"],
        "MUST_NOT": ["не може", "забрањено је", "није дозвољено",
                     "не сме", "забрањује се"],
    },
}

# ─────────────────────────────────────────────
# Mechanism classifier keywords
# Used by core/mechanism_guard.py
# ─────────────────────────────────────────────
MECHANISM_KEYWORDS = {
    "administrative": [
        "administrative proceeding", "arbitration panel", "arbitrator",
        "panel decision", "dispute resolution provider", "wipo", "forum",
        "nat", "administrative body", "dispute resolution service",
        "administrative panel", "panelist", "panel of", "single panelist",
    ],
    "judicial": [
        "court", "judge", "civil court", "judicial proceeding",
        "court of law", "litigation", "civil litigation", "tribunal",
        "judicial authority", "competent court", "court proceedings",
        "civil procedure",
    ],
    "hybrid": [
        "administrative or judicial", "court or panel",
        "either court or arbitration", "court or administrative",
        "judicial or administrative",
    ],
}

# ─────────────────────────────────────────────
# Section labels to extract (Parser Agent)
# ─────────────────────────────────────────────
SECTION_LABELS = [
    "eligibility_requirements",
    "bad_faith_criteria",
    "legitimate_interest_criteria",
    "panel_structure",
    "procedural_steps",
    "evidence_requirements",
    "available_remedies",
    "appeals_process",
    "fee_structure",
    "communication_requirements",
    "dispute_mechanism_type",
]

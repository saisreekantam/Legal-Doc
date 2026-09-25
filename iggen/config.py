# iggen/config.py — configuration for the schema-induction pipeline.
#
# iggen is MALDCA's Tier 1+2+3 generalization: instead of comparing documents
# over a hand-authored attribute list (maldca/agents/attribute_extractor.py's
# 44 ATTRIBUTES), it induces the comparison dimensions from the corpus itself.
# Nothing in this package names a domain concept — no "panel", no "trademark".

import os
from pathlib import Path

PKG_DIR     = Path(__file__).parent
PROJECT_DIR = PKG_DIR.parent

DATA_DIR    = Path(os.getenv("IGGEN_DATA_DIR", PKG_DIR / "data"))
RESULTS_DIR = Path(os.getenv("IGGEN_RESULTS_DIR", PKG_DIR / "results"))
CACHE_PATH  = Path(os.getenv("IGGEN_CACHE", DATA_DIR / "iggen_cache.db"))

# ── LLM ──────────────────────────────────────────────────────────────────────
# Reuses MALDCA's Ollama/HF client (maldca/core/llm.py) via sys.path injection
# in core/llmclient.py, so both pipelines share one backend + one model.
CODER_PROMPT_VERSION = "igcode_v4"   # v4: conformance gate (verbatim + deontic-operator)

# Max characters of clause text sent in a single coding call. Provisions are
# packed up to this budget; the coder then verifies every provision id it sent
# came back, and re-issues singly for any the model dropped.
CODING_BATCH_CHARS = 2600
CODING_BATCH_MAX_PROVISIONS = 4

# ── Segmentation ─────────────────────────────────────────────────────────────
# Target provision size. Legal provisions below MIN are merged forward, above
# MAX are split on sentence boundaries.
#
# MIN is deliberately low: genuine operative provisions are often very short
# ("(iii) your domain name has been registered in bad faith."), and merging
# one into its neighbour would fuse two institutional statements into a single
# coding unit. Fragments that survive are removed later by the coder's
# institutional screen, which is the safer place to drop them.
PROVISION_MIN_CHARS = 60
PROVISION_MAX_CHARS = 1400

# ── Embeddings ───────────────────────────────────────────────────────────────
# LaBSE is used here ONLY on short institutional-function phrases (typically
# 5-25 tokens), which is the use its training objective actually supports.
# The critique in ATTENTION_FAILURE_LEGAL_STRUCTURE.md is of pooled *document*
# similarity, not of sentence similarity on short spans.
EMBED_MODEL = os.getenv("IGGEN_EMBED_MODEL", "sentence-transformers/LaBSE")
EMBED_MAX_CHARS = 400          # well inside LaBSE's 256-token limit

# ── Induction (Tier 2) ───────────────────────────────────────────────────────
# Agglomerative clustering over institutional-function phrases.
#
# 0.45 (cosine DISTANCE) is the measured optimum on the 27-document NDRP
# corpus -- see iggen/results/ndrp27_sweep2.md. Mechanism-detection AUC is
# flat at 0.77-0.81 across 0.35-0.75, i.e. the result is not a threshold
# artifact; 0.45 is chosen because it maximises AUC (0.812) while leaving
# almost every document with dimensions to be compared on. Sweep it with
# `python -m iggen.eval.sweep` before trusting it on a new corpus.
CLUSTER_DISTANCE_THRESHOLD = float(os.getenv("IGGEN_CLUSTER_DIST", "0.45"))
CLUSTER_LINKAGE = "average"

# A dimension is DISCRIMINATIVE if some documents have it and others do not.
# Fractions of corpus size; a cluster present in every document (or in one
# only) carries no comparative signal.
MIN_DOC_FREQ_FRAC = 0.10
MAX_DOC_FREQ_FRAC = 0.92
MIN_DOC_FREQ_ABS  = 2

# ── Comparison (Tier 3) ──────────────────────────────────────────────────────
# Deontic agreement scores when a dimension is present in both documents.
DEONTIC_MATCH_SCORE    = 1.00   # same deontic force
DEONTIC_DIVERGE_SCORE  = 0.50   # both bind, different strength (must vs may)
DEONTIC_OPPOSITE_SCORE = 0.00   # opposite polarity (must vs must_not)

# Actor agreement multiplies the deontic score. Same institutional actor => 1.0.
ACTOR_MIN_FACTOR = 0.60
ACTOR_SIM_FLOOR  = 0.55

# Activation-condition agreement, applied the same way. Off by default so the
# baseline stays comparable to earlier runs; enable with
# Comparator(use_condition_agreement=True). Measured at F1 0.88 / precision
# 1.00 in the annotation pilot, so a recorded condition is trustworthy.
CONDITION_MIN_FACTOR = 0.60        # floor when one side gates and the other does not
CONDITION_SIM_FLOOR  = 0.55        # cosine below this counts as a different condition
CONDITION_MAX_CHARS  = 300         # condition spans are truncated before embedding

# Tier 3 domain weights. Empty = uniform (fully automatic, zero domain input).
# A domain expert may supply {dimension_id: weight} to reweight; this is the
# only place domain knowledge is permitted to enter the pipeline.
DIMENSION_WEIGHTS: dict[str, float] = {}

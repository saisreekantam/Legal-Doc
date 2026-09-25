# iggen/core/schema.py — data model for the induction pipeline.
#
# The whole pipeline is a chain of transforms over these types:
#
#   Provision      (segmented text)
#     -> Statement   (IG 2.0 coded, Tier 1)
#       -> InducedDimension  (clustered across corpus, Tier 2)
#         -> DocumentProfile (doc x dimension matrix)
#           -> PairScore     (Tier 3)
#
# Nothing here encodes a domain concept.

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Optional

# Normalized deontic force. IG 2.0's D (regulative) and M (constitutive) both
# map into this space so the two statement types stay comparable.
DEONTIC_MUST     = "must"
DEONTIC_MAY      = "may"
DEONTIC_MUST_NOT = "must_not"
DEONTIC_NONE     = "none"

DEONTIC_VALUES = (DEONTIC_MUST, DEONTIC_MAY, DEONTIC_MUST_NOT, DEONTIC_NONE)

# Surface forms -> normalized force. Checked longest-first on lowercased text.
DEONTIC_LEXICON: dict[str, str] = {
    "shall not": DEONTIC_MUST_NOT,
    "must not": DEONTIC_MUST_NOT,
    "may not": DEONTIC_MUST_NOT,
    "cannot": DEONTIC_MUST_NOT,
    "shall in no": DEONTIC_MUST_NOT,
    "is prohibited": DEONTIC_MUST_NOT,
    "are prohibited": DEONTIC_MUST_NOT,
    "is not permitted": DEONTIC_MUST_NOT,
    "no ... shall": DEONTIC_MUST_NOT,
    "shall": DEONTIC_MUST,
    "must": DEONTIC_MUST,
    "is required": DEONTIC_MUST,
    "are required": DEONTIC_MUST,
    "has a duty": DEONTIC_MUST,
    "is obliged": DEONTIC_MUST,
    "will": DEONTIC_MUST,
    "may": DEONTIC_MAY,
    "can": DEONTIC_MAY,
    "is entitled": DEONTIC_MAY,
    "is permitted": DEONTIC_MAY,
    "at its discretion": DEONTIC_MAY,
    "is free to": DEONTIC_MAY,
}

# Polarity classes used by the deontic agreement rule in agents/compare.py.
_POLARITY = {
    DEONTIC_MUST: "positive",
    DEONTIC_MAY: "positive",
    DEONTIC_MUST_NOT: "negative",
    DEONTIC_NONE: "neutral",
}


def normalize_deontic(raw: Optional[str]) -> str:
    """
    Map a raw deontic/modal span ("shall", "may not", "is entitled to") onto
    the normalized force space. Returns DEONTIC_NONE for empty/unrecognized.

    Negations are checked before their positive stems so that "shall not"
    never normalizes to "must" -- the single most consequential one-token
    distinction in regulatory text.
    """
    if not raw:
        return DEONTIC_NONE
    text = " ".join(str(raw).lower().split())
    if not text:
        return DEONTIC_NONE
    for surface in sorted(DEONTIC_LEXICON, key=len, reverse=True):
        if surface in text:
            return DEONTIC_LEXICON[surface]
    return DEONTIC_NONE


def deontic_polarity(deontic: str) -> str:
    return _POLARITY.get(deontic, "neutral")


@dataclass
class Provision:
    """A segmented unit of document text, pre-coding."""
    provision_id: str          # "<doc_id>::<ordinal>" or a detected marker path
    doc_id: str
    text: str
    marker: Optional[str] = None   # detected enumeration marker, e.g. "4(b)(iii)"
    char_start: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Statement:
    """
    One atomic institutional statement in IG 2.0 Core, plus the normalized
    fields the induction stage needs.
    """
    statement_id: str
    doc_id: str
    provision_id: str
    statement_type: str                  # regulative | constitutive | hybrid | non_institutional
    components: dict[str, Optional[str]] # A D I Bdir Bind Cac Cex O / E F P M
    deontic: str = DEONTIC_NONE          # normalized force
    actor: str = ""                      # normalized A (or E for constitutive)
    function_phrase: str = ""            # the clustering key
    notation: str = ""
    confidence: str = "medium"
    source_text: str = ""

    # ── derived views ────────────────────────────────────────────────────────

    @property
    def is_institutional(self) -> bool:
        return self.statement_type in ("regulative", "constitutive", "hybrid")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Statement":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


# Object spans are truncated in the clustering key: long verbatim Bdir/P text
# is document-specific and comes to dominate the embedding, pulling apart
# statements that perform the same function in differently-worded policies.
FUNCTION_OBJECT_CHARS = 60


def build_function_phrase(components: dict[str, Optional[str]], statement_type: str) -> str:
    """
    The clustering key: a short rendering of *what institutional work this
    statement does*. Both the DEONTIC and the ACTOR are deliberately excluded.

    Excluding the deontic is the point of the whole design. Two documents that
    both address "transfer of the disputed name" -- one obliging it, one
    merely permitting it -- must land in the SAME dimension so the comparison
    stage can score their deontic DISagreement. Folding the deontic into the
    key would split them apart and the divergence would silently vanish.

    Excluding the ACTOR (regulative A) is a measured correction, not a guess.
    It was originally in this key, and it is also a comparison field in
    agents/compare.py, so it was double-counted -- and worse, actor wording is
    the most document-specific part of a statement: the UDRP binds "you" and
    "we" where other policies bind "the Respondent" and "the Registrar". Two
    documents performing the same function under differently-named actors
    never merged, so the shared function was invisible. Measured on the
    27-document corpus (iggen/results/ndrp27_sweep2.md), dropping the actor
    from the key raised mean dimensions per document from 25.7 to 31.3 and
    mechanism-detection AUC from 0.770 to 0.812 at the same threshold, and cut
    the number of documents with zero dimensions. The actor still constrains
    the score -- in agents/compare.py, where it belongs.

    Constitutive statements are NOT treated the same way. Their E is the
    entity being defined -- the statement's subject matter, not a party that
    acts -- so dropping it would leave a contentless key ("means an
    administrative body"). E therefore stays here, and correspondingly
    agents/ig_coder.py assigns no actor to constitutive statements, so it is
    never double-counted either.
    """
    if statement_type == "constitutive":
        head, obj = components.get("E"), components.get("P")
        mid = components.get("F")
    else:
        head, mid, obj = None, components.get("I"), components.get("Bdir")

    parts = [head, mid, str(obj)[:FUNCTION_OBJECT_CHARS] if obj else None]
    return " ".join(str(p).strip() for p in parts if p and str(p).strip())


@dataclass
class InducedDimension:
    """
    A comparison dimension discovered from the corpus -- the automatic
    counterpart of one hand-written MALDCA attribute.
    """
    dimension_id: str
    label: str                        # medoid function phrase (human-readable)
    member_statement_ids: list[str] = field(default_factory=list)
    doc_ids: list[str] = field(default_factory=list)   # docs containing >=1 member
    doc_freq: int = 0
    discriminativeness: float = 0.0   # df * (N - df) / (N/2)^2, in [0, 1]
    centroid: Optional[list[float]] = None
    llm_name: Optional[str] = None    # optional short name from the naming pass

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("centroid", None)       # centroids are bulky; kept in memory only
        return d


@dataclass
class DimensionInstance:
    """How one document instantiates one induced dimension."""
    dimension_id: str
    present: bool
    deontic: str = DEONTIC_NONE
    actor: str = ""
    # Activation condition. Carried on the instance so the comparison stage can
    # score it: the annotation pilot measured Cac at F1 0.88 with precision
    # 1.00, and "the panel shall order transfer IF X" is a different
    # institution from "the panel shall order transfer" even though presence,
    # deontic and actor all agree.
    condition: str = ""
    statement_ids: list[str] = field(default_factory=list)
    evidence: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DocumentProfile:
    """A document's institutional profile over the induced dimension space."""
    doc_id: str
    instances: dict[str, DimensionInstance] = field(default_factory=dict)
    n_statements: int = 0
    n_provisions: int = 0

    def present_dimensions(self) -> set[str]:
        return {d for d, inst in self.instances.items() if inst.present}

    def to_dict(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "n_statements": self.n_statements,
            "n_provisions": self.n_provisions,
            "instances": {k: v.to_dict() for k, v in self.instances.items()},
        }


@dataclass
class PairScore:
    """Tier 3 output for one document pair."""
    doc_a: str
    doc_b: str
    convergence: float                 # symmetric, reference-free
    n_union: int                       # dimensions present in A or B
    n_shared: int                      # present in both
    n_only_a: int
    n_only_b: int
    deontic_conflicts: list[str] = field(default_factory=list)
    per_dimension: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ConformityScore:
    """
    Asymmetric, reference-anchored score: how much of the reference
    document's institutional profile does the target implement?

    This is the analogue of MALDCA's expert structural-convergence rubric
    (which credits only shared POSITIVE features against the UDRP), and it is
    a genuinely different quantity from `PairScore.convergence` -- two
    documents can be highly convergent with each other while both being
    non-conformant to a reference.
    """
    doc: str
    reference: str
    conformity: float
    n_reference_dimensions: int
    n_implemented: int
    missing_dimensions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

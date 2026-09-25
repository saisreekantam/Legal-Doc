# iggen/agents/compare.py — Agent 6 (TIER 3): profiles -> convergence scores.
#
# Comparison happens SYMBOLICALLY, outside any neural network, over discrete
# typed values: presence/absence, deontic force, and actor identity. This is
# the step no attention layer can perform -- softmax always distributes mass
# over tokens that exist, so a pooled encoder has no way to represent that a
# document lacks an institution (see ATTENTION_FAILURE_LEGAL_STRUCTURE.md).
#
# Two DIFFERENT quantities are computed, and conflating them is what produced
# MALDCA's worst published failure (judicial x judicial pairs scored 0.521
# against an expert value of 0.000):
#
#   convergence(A, B)  symmetric, reference-free. How alike are these two
#                      institutions? Two judicial policies that both route
#                      disputes to court ARE mutually convergent -- correctly
#                      scoring high.
#   conformity(A, R)   asymmetric, reference-anchored. How much of R's
#                      institutional profile does A implement? Those same two
#                      judicial policies conform to the UDRP at ~0.
#
# MALDCA's expert rubric measures conformity (it credits only shared POSITIVE
# features against the UDRP) while MDCS measures something closer to
# convergence. The +0.521 "error" is therefore partly a category mismatch, not
# purely a system defect. Reporting both quantities separately dissolves it.

from __future__ import annotations

import logging
from itertools import combinations
from typing import Optional, Sequence

import numpy as np

from iggen.config import (
    ACTOR_MIN_FACTOR,
    ACTOR_SIM_FLOOR,
    CONDITION_MAX_CHARS,
    CONDITION_MIN_FACTOR,
    CONDITION_SIM_FLOOR,
    DEONTIC_DIVERGE_SCORE,
    DEONTIC_MATCH_SCORE,
    DEONTIC_OPPOSITE_SCORE,
    DIMENSION_WEIGHTS,
)
from iggen.core.embed import Embedder
from iggen.core.schema import (
    ConformityScore,
    DEONTIC_NONE,
    DimensionInstance,
    DocumentProfile,
    InducedDimension,
    PairScore,
    deontic_polarity,
)

logger = logging.getLogger(__name__)


def deontic_agreement(a: str, b: str) -> float:
    """
    Score agreement between two deontic forces present on the same dimension.

    must vs must      -> 1.00  same force
    must vs may       -> 0.50  both bind, different strength
    must vs must_not  -> 0.00  opposite polarity: the institutions conflict
    """
    if a == b:
        return DEONTIC_MATCH_SCORE
    pa, pb = deontic_polarity(a), deontic_polarity(b)
    if "negative" in (pa, pb) and "positive" in (pa, pb):
        return DEONTIC_OPPOSITE_SCORE
    if DEONTIC_NONE in (a, b):
        # One side records no modal at all: partial credit, since the coder may
        # simply have left D empty on a statement that does bind.
        return DEONTIC_DIVERGE_SCORE
    return DEONTIC_DIVERGE_SCORE


class Comparator:
    """Scores document pairs over the induced dimension space."""

    def __init__(
        self,
        dimensions: Sequence[InducedDimension],
        embedder: Optional[Embedder] = None,
        weights: Optional[dict[str, float]] = None,
        use_actor_agreement: bool = True,
        use_condition_agreement: bool = False,
        condition_min_factor: float = CONDITION_MIN_FACTOR,
    ):
        self.dimensions = list(dimensions)
        self.dim_ids = [d.dimension_id for d in self.dimensions]
        self.embedder = embedder or Embedder()
        # TIER 3: the only place domain knowledge may enter. Empty => uniform.
        self.weights = dict(weights or DIMENSION_WEIGHTS)
        self.use_actor_agreement = use_actor_agreement
        self.use_condition_agreement = use_condition_agreement
        self.condition_min_factor = condition_min_factor
        self._actor_cache: dict[str, np.ndarray] = {}
        self._condition_cache: dict[str, np.ndarray] = {}

    # ── actor agreement ──────────────────────────────────────────────────────

    def _actor_vec(self, actor: str) -> Optional[np.ndarray]:
        if not actor:
            return None
        if actor not in self._actor_cache:
            self._actor_cache[actor] = self.embedder.encode_one(actor)
        return self._actor_cache[actor]

    def actor_agreement(self, a: str, b: str) -> float:
        """
        Multiplier in [ACTOR_MIN_FACTOR, 1.0].

        Two documents can address the same institutional function while binding
        different actors -- "the registrar shall transfer" vs "the court shall
        order transfer" is a real structural divergence that presence and
        deontic alone would score as agreement. Actor identity is resolved by
        embedding similarity rather than a synonym table, so "complainant" and
        "the complaining party" match without anyone listing them.
        """
        if not self.use_actor_agreement:
            return 1.0
        if not a or not b:
            return 1.0            # missing actor is not evidence of divergence
        if a == b:
            return 1.0
        va, vb = self._actor_vec(a), self._actor_vec(b)
        if va is None or vb is None:
            return 1.0
        sim = float(np.clip(va @ vb, -1.0, 1.0))
        if sim >= ACTOR_SIM_FLOOR:
            return 1.0
        # Below the floor: scale down toward ACTOR_MIN_FACTOR as similarity
        # falls to zero.
        frac = max(sim, 0.0) / ACTOR_SIM_FLOOR
        return ACTOR_MIN_FACTOR + (1.0 - ACTOR_MIN_FACTOR) * frac

    def condition_agreement(self, a: str, b: str) -> float:
        """
        Multiplier in [condition_min_factor, 1.0] on activation-condition
        agreement.

        Two documents can perform the same function, bind the same actor with
        the same deontic force, and still differ institutionally in WHEN the
        obligation fires: "the panel shall order transfer if the complainant
        establishes bad faith" is not "the panel shall order transfer". The
        pilot measured Cac at F1 0.88 with precision 1.00, so when a condition
        is recorded it is trustworthy.

        Asymmetry is deliberate. One side gating a function and the other not
        is a real divergence and is penalised; BOTH sides ungated is agreement,
        not missing data.
        """
        if not self.use_condition_agreement:
            return 1.0
        ga, gb = bool(a and a.strip()), bool(b and b.strip())
        if not ga and not gb:
            return 1.0                       # both unconditional: agreement
        if ga != gb:
            return self.condition_min_factor  # one gated, one not: divergence

        va, vb = self._condition_vec(a), self._condition_vec(b)
        if va is None or vb is None:
            return 1.0
        sim = float(np.clip(va @ vb, -1.0, 1.0))
        if sim >= CONDITION_SIM_FLOOR:
            return 1.0
        frac = max(sim, 0.0) / CONDITION_SIM_FLOOR
        return self.condition_min_factor + (1.0 - self.condition_min_factor) * frac

    def _condition_vec(self, text: str) -> Optional[np.ndarray]:
        if not text:
            return None
        key = text[:CONDITION_MAX_CHARS]
        if key not in self._condition_cache:
            self._condition_cache[key] = self.embedder.encode_one(key)
        return self._condition_cache[key]

    # ── pair scoring ─────────────────────────────────────────────────────────

    def _weight(self, dim_id: str) -> float:
        return self.weights.get(dim_id, 1.0)

    def score_pair(self, pa: DocumentProfile, pb: DocumentProfile) -> PairScore:
        """
        Symmetric, reference-free convergence.

        Only dimensions present in AT LEAST ONE document enter the average.
        Shared absence earns no credit -- two documents are not alike because
        they both fail to regulate something the rest of the corpus does. This
        mirrors the min() in MALDCA's expert rubric, which likewise credits
        only shared positive features.
        """
        per_dim: dict[str, float] = {}
        conflicts: list[str] = []
        n_shared = n_only_a = n_only_b = 0
        num = den = 0.0

        for dim_id in self.dim_ids:
            ia = pa.instances.get(dim_id, DimensionInstance(dim_id, False))
            ib = pb.instances.get(dim_id, DimensionInstance(dim_id, False))

            if not ia.present and not ib.present:
                continue                       # shared absence: excluded entirely

            w = self._weight(dim_id)
            den += w

            if ia.present and ib.present:
                n_shared += 1
                score = deontic_agreement(ia.deontic, ib.deontic)
                score *= self.actor_agreement(ia.actor, ib.actor)
                score *= self.condition_agreement(ia.condition, ib.condition)
                if score <= DEONTIC_OPPOSITE_SCORE:
                    conflicts.append(dim_id)
            else:
                n_only_a += int(ia.present and not ib.present)
                n_only_b += int(ib.present and not ia.present)
                score = 0.0                    # absence in one: full divergence

            per_dim[dim_id] = round(score, 4)
            num += w * score

        convergence = (num / den) if den > 0 else 0.0
        return PairScore(
            doc_a=pa.doc_id,
            doc_b=pb.doc_id,
            convergence=round(convergence, 4),
            n_union=n_shared + n_only_a + n_only_b,
            n_shared=n_shared,
            n_only_a=n_only_a,
            n_only_b=n_only_b,
            deontic_conflicts=conflicts,
            per_dimension=per_dim,
        )

    def score_pair_fixed_slot(self, pa: DocumentProfile, pb: DocumentProfile) -> float:
        """
        ABLATION ONLY -- the shared-absence counterfactual. Never use this to
        score results.

        Treats the induced dimensions as a FIXED vector and credits
        both-absent as agreement (1.0), which is structurally what MDCS does
        over its 44 hand-written attributes. Provided as a first-class scorer
        because the contrast with `score_pair` is one of the project's core
        experiments, not a side diagnostic.

        On the 27-document corpus this scores cross-mechanism pairs HIGHER
        than same-mechanism pairs (AUC 0.332, below chance): with ~160
        dimensions and only ~15-31 present per document, ~130 slots are
        absent-in-both for every pair and each earns full credit, so sparse
        documents collect the most. Sparse x sparse is exactly the judicial x
        judicial case that MALDCA over-scores by +0.521. See
        iggen/results/DIAGNOSIS.md.
        """
        if not self.dim_ids:
            return 0.0
        num = den = 0.0
        for dim_id in self.dim_ids:
            ia = pa.instances.get(dim_id, DimensionInstance(dim_id, False))
            ib = pb.instances.get(dim_id, DimensionInstance(dim_id, False))
            w = self._weight(dim_id)
            den += w
            if not ia.present and not ib.present:
                num += w                      # shared absence credited
            elif ia.present and ib.present:
                num += w * deontic_agreement(ia.deontic, ib.deontic) * self.actor_agreement(
                    ia.actor, ib.actor
                )
        return num / den if den else 0.0

    def score_all_pairs(self, profiles: dict[str, DocumentProfile]) -> list[PairScore]:
        doc_ids = sorted(profiles)
        return [
            self.score_pair(profiles[a], profiles[b])
            for a, b in combinations(doc_ids, 2)
        ]

    # ── conformity ───────────────────────────────────────────────────────────

    def score_conformity(
        self, target: DocumentProfile, reference: DocumentProfile
    ) -> ConformityScore:
        """
        Asymmetric: of the dimensions the REFERENCE instantiates, how many does
        the target implement, and with matching deontic force and actor?

        Dimensions the target has but the reference does not are ignored --
        national elaboration beyond the template is not non-conformity.
        """
        ref_dims = [d for d in self.dim_ids
                    if reference.instances.get(d, DimensionInstance(d, False)).present]
        if not ref_dims:
            return ConformityScore(
                doc=target.doc_id, reference=reference.doc_id,
                conformity=0.0, n_reference_dimensions=0, n_implemented=0,
            )

        num = den = 0.0
        implemented = 0
        missing: list[str] = []

        for dim_id in ref_dims:
            ir = reference.instances[dim_id]
            it = target.instances.get(dim_id, DimensionInstance(dim_id, False))
            w = self._weight(dim_id)
            den += w
            if not it.present:
                missing.append(dim_id)
                continue
            implemented += 1
            score = (
                deontic_agreement(it.deontic, ir.deontic)
                * self.actor_agreement(it.actor, ir.actor)
                * self.condition_agreement(it.condition, ir.condition)
            )
            num += w * score

        return ConformityScore(
            doc=target.doc_id,
            reference=reference.doc_id,
            conformity=round(num / den, 4) if den > 0 else 0.0,
            n_reference_dimensions=len(ref_dims),
            n_implemented=implemented,
            missing_dimensions=missing,
        )

    def score_all_conformity(
        self, profiles: dict[str, DocumentProfile], reference_id: str
    ) -> list[ConformityScore]:
        if reference_id not in profiles:
            raise KeyError(
                f"reference document {reference_id!r} not in profiles "
                f"({sorted(profiles)})"
            )
        ref = profiles[reference_id]
        return [
            self.score_conformity(profiles[d], ref)
            for d in sorted(profiles) if d != reference_id
        ]

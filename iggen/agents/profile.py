# iggen/agents/profile.py — Agent 5: statements + dimensions -> document profiles.
#
# Turns each document into a vector over the INDUCED dimension space -- the
# automatic counterpart of MALDCA's 44-slot attribute vector, except the slots
# were discovered rather than authored.
#
# Every dimension gets an explicit instance for every document, including the
# ones the document does NOT instantiate. That is deliberate: absence is the
# dominant signal in institutional comparison (a policy without a dispute
# panel is not a policy with a slightly different one), and it must be a
# first-class value in the representation rather than a gap in it.

from __future__ import annotations

import logging
from collections import Counter
from typing import Optional, Sequence

from iggen.core.schema import (
    DEONTIC_MAY,
    DEONTIC_MUST,
    DEONTIC_MUST_NOT,
    DEONTIC_NONE,
    DimensionInstance,
    DocumentProfile,
    InducedDimension,
    Statement,
)

logger = logging.getLogger(__name__)

# When a document's statements within one dimension disagree on deontic force,
# the most frequent value wins; ties break toward the more constraining force.
# A prohibition is the most institutionally consequential stance a document can
# take, so it outranks an obligation, which outranks a permission.
_DEONTIC_RANK = {
    DEONTIC_MUST_NOT: 3,
    DEONTIC_MUST: 2,
    DEONTIC_MAY: 1,
    DEONTIC_NONE: 0,
}


def resolve_deontic(values: Sequence[str]) -> str:
    """Aggregate several deontic forces into one stance for a document."""
    real = [v for v in values if v and v != DEONTIC_NONE]
    if not real:
        return DEONTIC_NONE
    counts = Counter(real)
    top = max(counts.values())
    tied = [v for v, n in counts.items() if n == top]
    return max(tied, key=lambda v: _DEONTIC_RANK.get(v, 0))


class Profiler:
    """Builds per-document institutional profiles over induced dimensions."""

    def build(
        self,
        doc_ids: Sequence[str],
        statements: Sequence[Statement],
        dimensions: Sequence[InducedDimension],
        provisions_per_doc: Optional[dict[str, int]] = None,
    ) -> dict[str, DocumentProfile]:
        stmt_by_id = {s.statement_id: s for s in statements}
        provisions_per_doc = provisions_per_doc or {}

        # dimension -> doc -> member statements
        members: dict[str, dict[str, list[Statement]]] = {}
        for dim in dimensions:
            per_doc: dict[str, list[Statement]] = {}
            for sid in dim.member_statement_ids:
                s = stmt_by_id.get(sid)
                if s is not None:
                    per_doc.setdefault(s.doc_id, []).append(s)
            members[dim.dimension_id] = per_doc

        profiles: dict[str, DocumentProfile] = {}
        for doc_id in doc_ids:
            doc_statements = [s for s in statements if s.doc_id == doc_id]
            profile = DocumentProfile(
                doc_id=doc_id,
                n_statements=len([s for s in doc_statements if s.is_institutional]),
                n_provisions=provisions_per_doc.get(doc_id, 0),
            )

            for dim in dimensions:
                hits = members[dim.dimension_id].get(doc_id, [])
                if not hits:
                    profile.instances[dim.dimension_id] = DimensionInstance(
                        dimension_id=dim.dimension_id, present=False
                    )
                    continue

                # Representative = highest-confidence member, for evidence.
                order = {"high": 0, "medium": 1, "low": 2}
                rep = min(hits, key=lambda s: order.get(s.confidence, 3))
                # Longest activation condition among the document's statements
                # on this dimension: a document that gates a function at all is
                # institutionally distinct from one that does not, and the
                # fullest statement of the gate is the most informative.
                conditions = [
                    (s.components or {}).get("Cac") or "" for s in hits
                ]
                condition = max(conditions, key=len) if conditions else ""
                profile.instances[dim.dimension_id] = DimensionInstance(
                    dimension_id=dim.dimension_id,
                    present=True,
                    deontic=resolve_deontic([s.deontic for s in hits]),
                    actor=rep.actor,
                    condition=condition.strip(),
                    statement_ids=[s.statement_id for s in hits],
                    evidence=(rep.notation or rep.function_phrase)[:300],
                )

            profiles[doc_id] = profile
            logger.info(
                "Profile: %s — %d/%d dimensions present, %d institutional statements",
                doc_id, len(profile.present_dimensions()), len(dimensions),
                profile.n_statements,
            )

        return profiles


def profile_matrix(
    profiles: dict[str, DocumentProfile], dimensions: Sequence[InducedDimension]
) -> tuple[list[str], list[str], list[list[int]]]:
    """Binary presence matrix — (doc_ids, dimension_ids, rows)."""
    doc_ids = sorted(profiles)
    dim_ids = [d.dimension_id for d in dimensions]
    rows = [
        [int(profiles[doc].instances.get(dim, DimensionInstance(dim, False)).present)
         for dim in dim_ids]
        for doc in doc_ids
    ]
    return doc_ids, dim_ids, rows

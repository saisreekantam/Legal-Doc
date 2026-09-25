# iggen/agents/induce.py — Agent 4 (TIER 2): statements -> induced dimensions.
#
# THE GENERALIZATION STEP.
#
# MALDCA compares documents over 44 attributes a human wrote by reading the
# UDRP (maldca/agents/attribute_extractor.py). That list is the domain
# knowledge, and it is why the system cannot move to another corpus: two
# non-UDRP policies score 0.521 against an expert value of 0.000 simply
# because 44 UDRP-shaped questions have nothing to ask about them.
#
# This module derives the comparison dimensions from the corpus instead:
#
#   1. embed each institutional statement's FUNCTION PHRASE (actor + aim +
#      object, deontic deliberately excluded -- see schema.build_function_phrase)
#   2. cluster them across all documents; each cluster is a candidate
#      institutional dimension ("panel decides the dispute", "complainant must
#      show bad faith") discovered, not authored
#   3. keep only DISCRIMINATIVE clusters -- present in some documents and
#      absent from others. A function every document performs carries no
#      comparative signal; nor does one only a single document performs.
#
# The procedure is universal; the schema it produces is local to the corpus,
# which is the correct behaviour: a data-protection corpus should be compared
# on consent and transfer dimensions, not on panel composition.

from __future__ import annotations

import logging
from typing import Optional, Sequence

import numpy as np

from iggen.config import (
    CLUSTER_DISTANCE_THRESHOLD,
    CLUSTER_LINKAGE,
    MAX_DOC_FREQ_FRAC,
    MIN_DOC_FREQ_ABS,
    MIN_DOC_FREQ_FRAC,
)
from iggen.core.embed import Embedder
from iggen.core.schema import InducedDimension, Statement

logger = logging.getLogger(__name__)


def discriminativeness(doc_freq: int, n_docs: int) -> float:
    """
    Bernoulli-variance score, normalized to [0, 1] and maximal at df = N/2.

    A dimension present in half the corpus splits it most informatively; one
    present everywhere (or nowhere but a single document) cannot separate any
    pair. This is the induction analogue of feature variance -- and it is the
    reason a hand-written attribute like `scope_ccTLD_only`, which paper 1
    found had been "universally dropped" by every jurisdiction, would be
    filtered out automatically here rather than diluting the score.
    """
    if n_docs <= 1:
        return 0.0
    return (doc_freq * (n_docs - doc_freq)) / ((n_docs / 2.0) ** 2)


class DimensionInducer:
    """Clusters institutional statements into induced comparison dimensions."""

    def __init__(
        self,
        embedder: Optional[Embedder] = None,
        distance_threshold: float = CLUSTER_DISTANCE_THRESHOLD,
        linkage: str = CLUSTER_LINKAGE,
        min_doc_freq_frac: float = MIN_DOC_FREQ_FRAC,
        max_doc_freq_frac: float = MAX_DOC_FREQ_FRAC,
        min_doc_freq_abs: int = MIN_DOC_FREQ_ABS,
    ):
        self.embedder = embedder or Embedder()
        self.distance_threshold = distance_threshold
        self.linkage = linkage
        self.min_doc_freq_frac = min_doc_freq_frac
        self.max_doc_freq_frac = max_doc_freq_frac
        self.min_doc_freq_abs = min_doc_freq_abs
        self.all_dimensions: list[InducedDimension] = []   # pre-filter, for analysis

    # ── clustering ───────────────────────────────────────────────────────────

    def _cluster(self, vectors: np.ndarray) -> np.ndarray:
        """Agglomerative clustering with no preset k. Returns labels."""
        n = vectors.shape[0]
        if n == 0:
            return np.zeros(0, dtype=int)
        if n == 1:
            return np.zeros(1, dtype=int)

        from sklearn.cluster import AgglomerativeClustering

        model = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=self.distance_threshold,
            metric="cosine",
            linkage=self.linkage,
        )
        return model.fit_predict(vectors)

    # ── main entry ───────────────────────────────────────────────────────────

    def induce(
        self,
        statements: Sequence[Statement],
        n_docs: Optional[int] = None,
    ) -> list[InducedDimension]:
        """
        Induce discriminative dimensions from the corpus's institutional
        statements. Returns them sorted by discriminativeness, descending.
        """
        pool = [s for s in statements if s.is_institutional and s.function_phrase.strip()]
        if not pool:
            logger.warning("Induce: no institutional statements to cluster")
            self.all_dimensions = []
            return []

        doc_ids = {s.doc_id for s in pool}
        n_docs = n_docs or len(doc_ids)

        logger.info(
            "Induce: clustering %d institutional statements from %d documents "
            "(threshold=%.2f, linkage=%s)",
            len(pool), n_docs, self.distance_threshold, self.linkage,
        )

        vectors = self.embedder.encode([s.function_phrase for s in pool])
        labels = self._cluster(vectors)

        dimensions: list[InducedDimension] = []
        for label in sorted(set(labels.tolist())):
            idx = np.flatnonzero(labels == label)
            members = [pool[i] for i in idx]
            member_vecs = vectors[idx]

            centroid = member_vecs.mean(axis=0)
            norm = np.linalg.norm(centroid)
            centroid = centroid / norm if norm > 1e-9 else centroid

            # Medoid: the member closest to the centroid gives the dimension a
            # human-readable label taken from real corpus text, not a paraphrase.
            medoid_i = int(np.argmax(member_vecs @ centroid))
            member_docs = sorted({m.doc_id for m in members})
            df = len(member_docs)

            dimensions.append(
                InducedDimension(
                    dimension_id=f"D{label:04d}",
                    label=members[medoid_i].function_phrase,
                    member_statement_ids=[m.statement_id for m in members],
                    doc_ids=member_docs,
                    doc_freq=df,
                    discriminativeness=discriminativeness(df, n_docs),
                    centroid=centroid.tolist(),
                )
            )

        self.all_dimensions = dimensions
        kept = self.filter_discriminative(dimensions, n_docs)

        logger.info(
            "Induce: %d raw clusters -> %d discriminative dimensions "
            "(doc_freq in [%d, %d] of %d docs)",
            len(dimensions), len(kept),
            self._min_df(n_docs), self._max_df(n_docs), n_docs,
        )
        return kept

    # ── discriminativeness filter ────────────────────────────────────────────

    def _min_df(self, n_docs: int) -> int:
        return max(self.min_doc_freq_abs, int(round(self.min_doc_freq_frac * n_docs)))

    def _max_df(self, n_docs: int) -> int:
        # A dimension in every document cannot separate anything; cap strictly
        # below N unless the corpus is tiny.
        return max(self._min_df(n_docs), int(self.max_doc_freq_frac * n_docs))

    def filter_discriminative(
        self, dimensions: Sequence[InducedDimension], n_docs: int
    ) -> list[InducedDimension]:
        lo, hi = self._min_df(n_docs), self._max_df(n_docs)
        kept = [d for d in dimensions if lo <= d.doc_freq <= hi]
        kept.sort(key=lambda d: (-d.discriminativeness, -d.doc_freq, d.dimension_id))
        return kept


# ── Optional naming pass ─────────────────────────────────────────────────────

_NAME_PROMPT = """You are labelling institutional dimensions discovered in a corpus of regulatory documents.

Each dimension is a cluster of institutional statements that perform the same function across different documents. Give each one a SHORT canonical name (3-8 words) describing the institutional function, in the style of a codebook variable label.

Do not include deontic force (shall/may) in the name - documents differ on that within a dimension.

DIMENSIONS:
{items}

Respond with valid JSON only:
{{"names": [{{"dimension_id": "...", "name": "..."}}]}}"""


def name_dimensions(
    dimensions: Sequence[InducedDimension],
    statements_by_id: dict[str, Statement],
    client=None,
    batch_size: int = 12,
    max_examples: int = 3,
) -> None:
    """
    Attach a short human-readable name to each dimension (sets `llm_name`).

    Cosmetic only -- nothing downstream depends on it. Induction, profiling
    and scoring all run on cluster identity, so a failed or skipped naming
    pass costs nothing but readability.
    """
    if not dimensions:
        return
    if client is None:
        from iggen.core.llmclient import get_client
        client = get_client()

    for start in range(0, len(dimensions), batch_size):
        batch = list(dimensions[start:start + batch_size])
        items = []
        for d in batch:
            examples = []
            for sid in d.member_statement_ids[:max_examples]:
                s = statements_by_id.get(sid)
                if s and s.function_phrase:
                    examples.append(f'    - "{s.function_phrase[:160]}"')
            items.append(f"  {d.dimension_id} (in {d.doc_freq} docs):\n" + "\n".join(examples))

        result = client.generate_json(_NAME_PROMPT.format(items="\n".join(items)))
        if not result:
            logger.warning("Naming pass returned nothing for batch at %d", start)
            continue

        by_id = {d.dimension_id: d for d in batch}
        for entry in result.get("names") or []:
            if not isinstance(entry, dict):
                continue
            dim = by_id.get(str(entry.get("dimension_id", "")).strip())
            name = str(entry.get("name", "")).strip()
            if dim is not None and name:
                dim.llm_name = name

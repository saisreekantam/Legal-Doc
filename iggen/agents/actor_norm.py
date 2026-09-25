# iggen/agents/actor_norm.py — canonical institutional roles, induced.
#
# Experiment 1 found the signature of a component that is informative but
# surface-variable: every clustering key containing `A` gained sharply in
# reference-anchored conformity (up to 1.000) while LOSING on symmetric
# convergence. The actor tells you a lot about whether a document instantiates
# a particular institutional configuration, but the surface strings do not
# match across documents, so it fragments clusters.
#
# The reason is deixis and drafting convention. The UDRP binds `you` (x22) and
# `we` (x13); other policies bind `the Respondent`, `the Registrar`, `the
# Complainant`. These are the same institutional roles under different names,
# and no embedding of the surface string will ever match `you` to
# `the Respondent` -- they are not semantically similar, they are
# *functionally* identical.
#
# THE CONSTRAINT: normalization must be INDUCED, not authored. A hand-written
# map {you -> registrant, we -> registrar} would reintroduce exactly the
# domain knowledge this package exists to remove, and would not transfer to a
# data-protection or procurement corpus.
#
# THE METHOD: normalize actors by their FUNCTIONAL PROFILE rather than their
# surface form. Two actors are the same institutional role if they perform the
# same set of institutional functions. `you` in the UDRP and `the Respondent`
# in the .nl regulations both respond to complaints, submit responses, and are
# bound by registration agreements -- so their aim-distributions coincide even
# though their names share no tokens.
#
# Three modes are provided so the contribution of each signal is separable:
#   lexical     cluster the actor surface strings          (baseline)
#   functional  cluster the aim-profiles                   (deixis-resistant)
#   hybrid      concatenate both, functional weighted      (default)

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from iggen.core.embed import Embedder
from iggen.core.schema import Statement

logger = logging.getLogger(__name__)

MODES = ("lexical", "functional", "hybrid")

# An actor seen fewer times than this in a document has too thin a functional
# profile to place reliably, and is left un-normalized rather than guessed at.
MIN_ACTOR_SUPPORT = 1

# Relative weight of the functional signal when mode="hybrid". Above 1.0
# because the surface signal is the one known to fail on deixis.
FUNCTIONAL_WEIGHT = 2.0


@dataclass
class Role:
    """A canonical institutional role induced from the corpus."""
    role_id: str
    label: str                                   # medoid surface form
    members: list[tuple[str, str]] = field(default_factory=list)  # (doc_id, actor)
    doc_ids: list[str] = field(default_factory=list)
    n_statements: int = 0
    surface_forms: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "role_id": self.role_id,
            "label": self.label,
            "n_docs": len(self.doc_ids),
            "n_statements": self.n_statements,
            "doc_ids": self.doc_ids,
            "surface_forms": self.surface_forms[:25],
        }


class ActorNormalizer:
    """Induces canonical institutional roles from (document, actor) pairs."""

    def __init__(
        self,
        embedder: Optional[Embedder] = None,
        mode: str = "hybrid",
        distance_threshold: float = 0.45,
        linkage: str = "average",
        min_support: int = MIN_ACTOR_SUPPORT,
        functional_weight: float = FUNCTIONAL_WEIGHT,
        cannot_link_same_doc: bool = True,
    ):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.embedder = embedder or Embedder()
        self.mode = mode
        self.distance_threshold = distance_threshold
        self.linkage = linkage
        self.min_support = min_support
        self.functional_weight = functional_weight
        self.cannot_link_same_doc = cannot_link_same_doc
        self.roles: list[Role] = []
        self.mapping: dict[tuple[str, str], str] = {}   # (doc_id, actor) -> role_id

    # ── profiles ─────────────────────────────────────────────────────────────

    def _actor_units(
        self, statements: Sequence[Statement]
    ) -> tuple[list[tuple[str, str]], list[list[Statement]]]:
        """Group statements by (document, surface actor)."""
        groups: dict[tuple[str, str], list[Statement]] = defaultdict(list)
        for s in statements:
            if s.is_institutional and s.actor:
                groups[(s.doc_id, s.actor)].append(s)
        units = [k for k, v in groups.items() if len(v) >= self.min_support]
        return units, [groups[k] for k in units]

    def _profiles(
        self, units: Sequence[tuple[str, str]], grouped: Sequence[list[Statement]]
    ) -> np.ndarray:
        """
        Build one vector per (document, actor).

        The functional half is the mean embedding of the aim+object phrases the
        actor appears with -- what this actor DOES. The lexical half is the
        embedding of the surface string itself.
        """
        lexical = None
        functional = None

        if self.mode in ("lexical", "hybrid"):
            lexical = self.embedder.encode([actor for _doc, actor in units])

        if self.mode in ("functional", "hybrid"):
            rows: list[Optional[np.ndarray]] = []
            for group in grouped:
                phrases = [s.function_phrase for s in group if s.function_phrase.strip()]
                if not phrases:
                    rows.append(None)
                    continue
                vecs = self.embedder.encode(phrases)
                mean = vecs.mean(axis=0)
                norm = np.linalg.norm(mean)
                rows.append(mean / norm if norm > 1e-9 else None)
            dim = next((r.shape[0] for r in rows if r is not None), 0)
            functional = np.vstack([
                r if r is not None else np.zeros(dim, dtype=np.float32) for r in rows
            ]).astype(np.float32)

        if self.mode == "lexical":
            return lexical
        if self.mode == "functional":
            return functional

        combined = np.hstack([lexical, functional * self.functional_weight])
        norms = np.linalg.norm(combined, axis=1, keepdims=True)
        return (combined / np.maximum(norms, 1e-9)).astype(np.float32)

    def _cluster_constrained(
        self, units: Sequence[tuple[str, str]], vectors: np.ndarray
    ) -> np.ndarray:
        """
        Cluster actors under a CANNOT-LINK constraint: two distinct actors
        named in the SAME document are, by construction, different
        institutional roles and may never merge.

        This is a domain-general structural fact about legal drafting, not
        domain knowledge: a policy that names both `registrant` and
        `registrar`, or both `complainant` and `respondent`, is distinguishing
        two parties. Unconstrained clustering gets this exactly backwards --
        the most lexically confusable strings in legal text are precisely the
        ones denoting OPPOSITE roles.

        Enforced by setting forbidden pairs to the maximum cosine distance and
        using complete linkage, under which any cluster containing a forbidden
        pair would have linkage distance 2.0 and so can never form below
        threshold.
        """
        from sklearn.cluster import AgglomerativeClustering

        sim = np.clip(vectors @ vectors.T, -1.0, 1.0)
        dist = (1.0 - sim).astype(np.float64)
        np.fill_diagonal(dist, 0.0)

        docs = np.array([d for d, _a in units])
        same_doc = docs[:, None] == docs[None, :]
        np.fill_diagonal(same_doc, False)
        dist[same_doc] = 2.0                      # forbidden: unreachable
        dist = np.minimum(dist, dist.T)           # keep it symmetric

        return AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=self.distance_threshold,
            metric="precomputed",
            linkage="complete",
        ).fit_predict(dist)

    # ── fit ──────────────────────────────────────────────────────────────────

    def fit(self, statements: Sequence[Statement]) -> "ActorNormalizer":
        units, grouped = self._actor_units(statements)
        if not units:
            logger.warning("ActorNormalizer: no actors to normalize")
            return self

        vectors = self._profiles(units, grouped)

        # An actor whose statements carry no usable function phrase has an
        # all-zero profile in functional/hybrid mode. Cosine clustering is
        # undefined on zero vectors, and more importantly such an actor cannot
        # be placed on evidence -- so it is dropped from clustering and left
        # un-normalized, which `role_of` handles by falling back to the surface
        # string. Guessing would be worse than declining.
        keep = np.flatnonzero(np.linalg.norm(vectors, axis=1) > 1e-9)
        if len(keep) < len(units):
            logger.info(
                "ActorNormalizer[%s]: %d/%d (doc, actor) units have no usable "
                "profile — left un-normalized",
                self.mode, len(units) - len(keep), len(units),
            )
            units = [units[i] for i in keep]
            grouped = [grouped[i] for i in keep]
            vectors = vectors[keep]

        if not units:
            logger.warning("ActorNormalizer[%s]: no usable actor profiles", self.mode)
            return self

        if len(units) == 1:
            labels = np.zeros(1, dtype=int)
        elif self.cannot_link_same_doc:
            labels = self._cluster_constrained(units, vectors)
        else:
            from sklearn.cluster import AgglomerativeClustering
            labels = AgglomerativeClustering(
                n_clusters=None,
                distance_threshold=self.distance_threshold,
                metric="cosine",
                linkage=self.linkage,
            ).fit_predict(vectors)

        self.roles = []
        self.mapping = {}
        for label in sorted(set(labels.tolist())):
            idx = np.flatnonzero(labels == label)
            member_units = [units[i] for i in idx]
            member_vecs = vectors[idx]

            centroid = member_vecs.mean(axis=0)
            norm = np.linalg.norm(centroid)
            centroid = centroid / norm if norm > 1e-9 else centroid
            medoid = member_units[int(np.argmax(member_vecs @ centroid))]

            role_id = f"R{label:04d}"
            surface = Counter(actor for _doc, actor in member_units)
            role = Role(
                role_id=role_id,
                label=medoid[1],
                members=member_units,
                doc_ids=sorted({doc for doc, _actor in member_units}),
                n_statements=sum(len(grouped[i]) for i in idx),
                surface_forms=[a for a, _n in surface.most_common()],
            )
            self.roles.append(role)
            for unit in member_units:
                self.mapping[unit] = role_id

        cross_doc = sum(1 for r in self.roles if len(r.doc_ids) > 1)
        logger.info(
            "ActorNormalizer[%s]: %d (doc, actor) units -> %d roles (%d span >1 document)",
            self.mode, len(units), len(self.roles), cross_doc,
        )
        return self

    # ── apply ────────────────────────────────────────────────────────────────

    def role_of(self, statement: Statement) -> str:
        """Canonical role id, falling back to the surface actor if unmapped."""
        if not statement.actor:
            return ""
        return self.mapping.get((statement.doc_id, statement.actor), statement.actor)

    def apply(self, statements: Sequence[Statement]) -> list[Statement]:
        """
        Return copies whose `actor` is the canonical role LABEL.

        The label rather than the opaque id, so that downstream embedding of
        the actor field (Comparator.actor_agreement) still sees real language,
        and reports stay human-readable.
        """
        by_id = {r.role_id: r for r in self.roles}
        out = []
        for s in statements:
            rid = self.role_of(s)
            role = by_id.get(rid)
            actor = role.label if role else s.actor
            out.append(Statement(**{**s.to_dict(), "actor": actor}))
        return out

    # ── reporting ────────────────────────────────────────────────────────────

    def summary(self, top: int = 20) -> str:
        ranked = sorted(self.roles, key=lambda r: (-len(r.doc_ids), -r.n_statements))
        lines = [
            f"Induced roles ({self.mode}): {len(self.roles)} from "
            f"{len(self.mapping)} (document, actor) units.",
            "",
            "| Role | Docs | Stmts | Surface forms merged |",
            "|---|---|---|---|",
        ]
        for r in ranked[:top]:
            forms = ", ".join(f"`{f}`" for f in r.surface_forms[:6])
            if len(r.surface_forms) > 6:
                forms += f" … (+{len(r.surface_forms) - 6})"
            lines.append(
                f"| {r.label[:34]} | {len(r.doc_ids)} | {r.n_statements} | {forms} |"
            )
        return "\n".join(lines)

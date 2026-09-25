# iggen/pipeline.py — end-to-end orchestration.
#
#   ingest -> segment -> IG code (T1) -> induce (T2) -> profile -> compare (T3)
#
# Contrast with maldca/pipeline.py, whose middle stage is a fixed 44-slot
# extractor. Here nothing between ingestion and scoring names a domain concept:
# the comparison dimensions are discovered from whatever corpus is supplied.

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

from iggen.agents.compare import Comparator
from iggen.agents.ig_coder import IGCoder
from iggen.agents.induce import DimensionInducer, name_dimensions
from iggen.agents.ingest import ingest
from iggen.agents.profile import Profiler
from iggen.agents.segment import segment
from iggen.config import CACHE_PATH, RESULTS_DIR
from iggen.core.cache import Cache
from iggen.core.embed import Embedder
from iggen.core.schema import (
    ConformityScore,
    DocumentProfile,
    InducedDimension,
    PairScore,
    Provision,
    Statement,
)

logger = logging.getLogger(__name__)


@dataclass
class CorpusResult:
    """Everything the pipeline produces for one corpus."""
    doc_ids: list[str] = field(default_factory=list)
    provisions: dict[str, list[Provision]] = field(default_factory=dict)
    statements: list[Statement] = field(default_factory=list)
    dimensions: list[InducedDimension] = field(default_factory=list)
    all_dimensions: list[InducedDimension] = field(default_factory=list)
    profiles: dict[str, DocumentProfile] = field(default_factory=dict)
    pairs: list[PairScore] = field(default_factory=list)
    conformity: list[ConformityScore] = field(default_factory=list)
    reference_id: Optional[str] = None
    timings: dict[str, float] = field(default_factory=dict)
    coder_stats: dict[str, int] = field(default_factory=dict)

    def statements_by_id(self) -> dict[str, Statement]:
        return {s.statement_id: s for s in self.statements}

    def dimension_by_id(self) -> dict[str, InducedDimension]:
        return {d.dimension_id: d for d in self.dimensions}

    def to_dict(self) -> dict:
        return {
            "doc_ids": self.doc_ids,
            "reference_id": self.reference_id,
            "n_provisions": {d: len(p) for d, p in self.provisions.items()},
            "n_statements": len(self.statements),
            "n_dimensions": len(self.dimensions),
            "n_raw_clusters": len(self.all_dimensions),
            "timings": self.timings,
            "coder_stats": self.coder_stats,
            "dimensions": [d.to_dict() for d in self.dimensions],
            "profiles": {k: v.to_dict() for k, v in self.profiles.items()},
            "pairs": [p.to_dict() for p in self.pairs],
            "conformity": [c.to_dict() for c in self.conformity],
        }


class Pipeline:
    """The iggen pipeline. Each stage is separately callable for testing."""

    def __init__(
        self,
        cache: Optional[Cache] = None,
        embedder: Optional[Embedder] = None,
        client=None,
        use_cache: bool = True,
    ):
        self.cache = cache if cache is not None else Cache(CACHE_PATH, enabled=use_cache)
        self.embedder = embedder or Embedder(cache=self.cache)
        self.client = client
        self.coder = IGCoder(client=client, cache=self.cache)

    # ── stages ───────────────────────────────────────────────────────────────

    def ingest_and_segment(
        self, paths: Sequence[Path], doc_ids: Optional[Sequence[str]] = None
    ) -> dict[str, list[Provision]]:
        out: dict[str, list[Provision]] = {}
        for i, path in enumerate(paths):
            did = doc_ids[i] if doc_ids else None
            did, text = ingest(Path(path), doc_id=did, cache=self.cache)
            if not text.strip():
                logger.error("Ingest produced no text for %s — skipping", path)
                continue
            out[did] = segment(text, did)
        return out

    def code(self, provisions: dict[str, list[Provision]]) -> list[Statement]:
        statements: list[Statement] = []
        for doc_id, provs in provisions.items():
            logger.info("── Coding %s (%d provisions) ──", doc_id, len(provs))
            statements.extend(self.coder.code_document(provs))
        return statements

    # ── full run ─────────────────────────────────────────────────────────────

    def run(
        self,
        paths: Sequence[Path],
        doc_ids: Optional[Sequence[str]] = None,
        reference_id: Optional[str] = None,
        weights: Optional[dict[str, float]] = None,
        name_dims: bool = False,
        distance_threshold: Optional[float] = None,
    ) -> CorpusResult:
        result = CorpusResult(reference_id=reference_id)
        t0 = time.time()

        result.provisions = self.ingest_and_segment(paths, doc_ids)
        result.doc_ids = sorted(result.provisions)
        result.timings["ingest_segment"] = round(time.time() - t0, 1)
        if not result.doc_ids:
            logger.error("No documents ingested — nothing to do")
            return result

        t = time.time()
        result.statements = self.code(result.provisions)
        result.timings["code"] = round(time.time() - t, 1)
        result.coder_stats = dict(self.coder.stats)

        t = time.time()
        inducer = DimensionInducer(
            embedder=self.embedder,
            **({"distance_threshold": distance_threshold} if distance_threshold else {}),
        )
        result.dimensions = inducer.induce(result.statements, n_docs=len(result.doc_ids))
        result.all_dimensions = inducer.all_dimensions
        result.timings["induce"] = round(time.time() - t, 1)

        if name_dims and result.dimensions:
            t = time.time()
            try:
                name_dimensions(
                    result.dimensions, result.statements_by_id(), client=self.client
                )
            except Exception as e:  # noqa: BLE001 — naming is cosmetic
                logger.warning("Dimension naming failed (continuing): %s", e)
            result.timings["name"] = round(time.time() - t, 1)

        t = time.time()
        result.profiles = Profiler().build(
            result.doc_ids,
            result.statements,
            result.dimensions,
            {d: len(p) for d, p in result.provisions.items()},
        )
        result.timings["profile"] = round(time.time() - t, 1)

        t = time.time()
        comparator = Comparator(result.dimensions, embedder=self.embedder, weights=weights)
        result.pairs = comparator.score_all_pairs(result.profiles)
        if reference_id and reference_id in result.profiles:
            result.conformity = comparator.score_all_conformity(result.profiles, reference_id)
        elif reference_id:
            logger.warning(
                "Reference %r not among ingested docs %s — skipping conformity",
                reference_id, result.doc_ids,
            )
        result.timings["compare"] = round(time.time() - t, 1)
        result.timings["total"] = round(time.time() - t0, 1)

        logger.info(
            "Pipeline complete: %d docs, %d statements, %d dimensions, %d pairs (%.1fs)",
            len(result.doc_ids), len(result.statements), len(result.dimensions),
            len(result.pairs), result.timings["total"],
        )
        return result

    # ── persistence ──────────────────────────────────────────────────────────

    @staticmethod
    def save(result: CorpusResult, out_dir: Path = RESULTS_DIR, prefix: str = "run") -> dict[str, Path]:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        paths: dict[str, Path] = {}

        p = out_dir / f"{prefix}_result.json"
        p.write_text(json.dumps(result.to_dict(), indent=2))
        paths["result"] = p

        p = out_dir / f"{prefix}_statements.json"
        p.write_text(json.dumps([s.to_dict() for s in result.statements], indent=2))
        paths["statements"] = p

        if result.pairs:
            lines = ["doc_a,doc_b,convergence,n_union,n_shared,n_only_a,n_only_b,n_conflicts"]
            for pr in sorted(result.pairs, key=lambda x: -x.convergence):
                lines.append(
                    f"{pr.doc_a},{pr.doc_b},{pr.convergence},{pr.n_union},"
                    f"{pr.n_shared},{pr.n_only_a},{pr.n_only_b},{len(pr.deontic_conflicts)}"
                )
            p = out_dir / f"{prefix}_pairs.csv"
            p.write_text("\n".join(lines))
            paths["pairs"] = p

        if result.conformity:
            lines = ["doc,reference,conformity,n_reference_dimensions,n_implemented"]
            for c in sorted(result.conformity, key=lambda x: -x.conformity):
                lines.append(
                    f"{c.doc},{c.reference},{c.conformity},"
                    f"{c.n_reference_dimensions},{c.n_implemented}"
                )
            p = out_dir / f"{prefix}_conformity.csv"
            p.write_text("\n".join(lines))
            paths["conformity"] = p

        logger.info("Saved: %s", ", ".join(str(v) for v in paths.values()))
        return paths

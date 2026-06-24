# core/cache.py — SQLite-based result cache
#
# Three caching layers:
#
#   1. pair_results        — MDCS result + explanation per (url1, url2) pair
#   2. document_texts      — raw text, clean text, language, deontic, meta per URL
#   3. document_sections   — parsed sections (label → text) per (URL, parser_version)
#   4. document_embeddings — LaBSE section embeddings per (URL, model+parser_version)
#
# Layer 1 is the original cache.
# Layers 2–4 make batch runs efficient: a document fetched/parsed/encoded in one
# pair is served from cache in all subsequent pairs that involve that document.
#
# Singleton access: call get_cache() — all agents share one MALDCACache instance.

import sqlite3
import hashlib
import json
import pickle
import logging
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class MALDCACache:
    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._init_tables()
        self._migrate()

    def _init_tables(self):
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS pair_results (
                cache_key     TEXT PRIMARY KEY,
                country1      TEXT,
                country2      TEXT,
                mdcs_result   TEXT,
                explanation   TEXT,
                model_version TEXT,
                created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS document_texts (
                doc_hash   TEXT PRIMARY KEY,
                url        TEXT,
                raw_text   TEXT,
                clean_text TEXT,
                language   TEXT,
                deontic    TEXT,
                meta       TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS document_sections (
                doc_hash       TEXT,
                parser_version TEXT,
                sections       TEXT,
                created_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (doc_hash, parser_version)
            );

            CREATE TABLE IF NOT EXISTS document_embeddings (
                doc_hash   TEXT,
                model_key  TEXT,
                embedding  BLOB,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (doc_hash, model_key)
            );
        """)
        self.conn.commit()

    def _migrate(self):
        """
        Schema migrations — safe to run on every startup.
        """
        # document_texts: add deontic and meta columns if missing
        for col, definition in [("deontic", "TEXT"), ("meta", "TEXT")]:
            try:
                self.conn.execute(
                    f"ALTER TABLE document_texts ADD COLUMN {col} {definition}"
                )
                self.conn.commit()
            except sqlite3.OperationalError:
                pass  # column already exists

        # document_embeddings: old schema used 'model_name', new uses 'model_key'.
        # The table is always empty at migration time (embeddings are cheap to recompute),
        # so we drop and recreate it when the old column name is detected.
        cols = {
            row[1]
            for row in self.conn.execute(
                "PRAGMA table_info(document_embeddings)"
            ).fetchall()
        }
        if "model_name" in cols and "model_key" not in cols:
            self.conn.executescript("""
                DROP TABLE IF EXISTS document_embeddings;
                CREATE TABLE document_embeddings (
                    doc_hash   TEXT,
                    model_key  TEXT,
                    embedding  BLOB,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (doc_hash, model_key)
                );
            """)
            self.conn.commit()
            logger.info("Migrated document_embeddings: renamed model_name → model_key")

    # ── Helpers ────────────────────────────────────────────────────────────────

    def _doc_hash(self, url: str) -> str:
        return hashlib.sha256(url.encode()).hexdigest()

    def _pair_key(self, url1: str, url2: str, model_version: str) -> str:
        canonical = json.dumps(sorted([url1, url2])) + model_version
        return hashlib.sha256(canonical.encode()).hexdigest()

    # ── Layer 1: Pair-level result cache ───────────────────────────────────────

    def get_pair(self, url1: str, url2: str, model_version: str) -> Optional[dict]:
        key = self._pair_key(url1, url2, model_version)
        row = self.conn.execute(
            "SELECT mdcs_result, explanation FROM pair_results WHERE cache_key = ?",
            (key,),
        ).fetchone()
        if row:
            logger.info("Cache hit — pair (%s … , %s …)", url1[:40], url2[:40])
            return {"mdcs_result": json.loads(row[0]), "explanation": row[1]}
        return None

    def set_pair(
        self,
        url1: str, url2: str,
        country1: str, country2: str,
        model_version: str,
        mdcs_result: dict,
        explanation: str,
    ):
        key = self._pair_key(url1, url2, model_version)
        self.conn.execute(
            """INSERT OR REPLACE INTO pair_results
               (cache_key, country1, country2, mdcs_result, explanation, model_version)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (key, country1, country2, json.dumps(mdcs_result), explanation, model_version),
        )
        self.conn.commit()

    # ── Layer 2: Document text / ingestion cache ───────────────────────────────

    def get_document(self, url: str) -> Optional[dict]:
        """
        Returns cached ingestion output for a URL, or None if not cached.
        Fields: raw_text, clean_text, language, deontic (dict), meta (dict).
        """
        h = self._doc_hash(url)
        row = self.conn.execute(
            "SELECT raw_text, clean_text, language, deontic, meta "
            "FROM document_texts WHERE doc_hash = ?",
            (h,),
        ).fetchone()
        if row:
            return {
                "raw_text":   row[0],
                "clean_text": row[1],
                "language":   row[2],
                "deontic":    json.loads(row[3]) if row[3] else None,
                "meta":       json.loads(row[4]) if row[4] else None,
            }
        return None

    def set_document(
        self,
        url: str,
        raw_text: str,
        clean_text: str,
        language: str,
        deontic: Optional[dict] = None,
        meta: Optional[dict] = None,
    ):
        h = self._doc_hash(url)
        self.conn.execute(
            """INSERT OR REPLACE INTO document_texts
               (doc_hash, url, raw_text, clean_text, language, deontic, meta)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                h, url, raw_text, clean_text, language,
                json.dumps(deontic) if deontic is not None else None,
                json.dumps(meta)    if meta    is not None else None,
            ),
        )
        self.conn.commit()

    # ── Layer 3: Parsed sections cache ────────────────────────────────────────

    def get_sections(self, url: str, parser_version: str) -> Optional[dict]:
        """
        Returns cached {section_label: text} dict for this URL + parser version.
        Returns None if not cached or if parser version has changed.
        """
        h = self._doc_hash(url)
        row = self.conn.execute(
            "SELECT sections FROM document_sections "
            "WHERE doc_hash = ? AND parser_version = ?",
            (h, parser_version),
        ).fetchone()
        if row:
            return json.loads(row[0])
        return None

    def set_sections(self, url: str, parser_version: str, sections: dict):
        h = self._doc_hash(url)
        self.conn.execute(
            """INSERT OR REPLACE INTO document_sections
               (doc_hash, parser_version, sections)
               VALUES (?, ?, ?)""",
            (h, parser_version, json.dumps(sections)),
        )
        self.conn.commit()

    # ── Layer 4: LaBSE section embedding cache ────────────────────────────────

    def get_embedding(self, url: str, model_key: str) -> Optional[dict]:
        """
        Returns cached {section_label: np.ndarray} embedding dict for this URL.
        model_key should include model name + parser version so stale embeddings
        are not served after a parser change (e.g. "labse_v1.1").
        Returns None if not cached.
        """
        h = self._doc_hash(url)
        row = self.conn.execute(
            "SELECT embedding FROM document_embeddings "
            "WHERE doc_hash = ? AND model_key = ?",
            (h, model_key),
        ).fetchone()
        if row:
            return pickle.loads(row[0])
        return None

    def set_embedding(self, url: str, model_key: str, embedding: dict):
        """Store {section_label: np.ndarray} dict keyed by (url, model_key)."""
        h = self._doc_hash(url)
        self.conn.execute(
            """INSERT OR REPLACE INTO document_embeddings
               (doc_hash, model_key, embedding)
               VALUES (?, ?, ?)""",
            (h, model_key, pickle.dumps(embedding)),
        )
        self.conn.commit()

    # ── Utility ───────────────────────────────────────────────────────────────

    def list_cached_pairs(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT country1, country2, model_version, created_at FROM pair_results"
        ).fetchall()
        return [
            {"country1": r[0], "country2": r[1], "version": r[2], "at": r[3]}
            for r in rows
        ]

    def stats(self) -> dict:
        """Return row counts for all cache tables — useful for debugging."""
        return {
            "pair_results":        self.conn.execute("SELECT COUNT(*) FROM pair_results").fetchone()[0],
            "document_texts":      self.conn.execute("SELECT COUNT(*) FROM document_texts").fetchone()[0],
            "document_sections":   self.conn.execute("SELECT COUNT(*) FROM document_sections").fetchone()[0],
            "document_embeddings": self.conn.execute("SELECT COUNT(*) FROM document_embeddings").fetchone()[0],
        }

    def close(self):
        self.conn.close()


# ── Module-level singleton ────────────────────────────────────────────────────
# All agents call get_cache() instead of instantiating directly.
# Guaranteed to use the same db_path as the orchestrator's get_pipeline().

_cache_instance: Optional[MALDCACache] = None


def get_cache() -> MALDCACache:
    """Return the shared MALDCACache singleton. Creates it on first call."""
    global _cache_instance
    if _cache_instance is None:
        from config import CACHE_DB
        _cache_instance = MALDCACache(CACHE_DB)
    return _cache_instance

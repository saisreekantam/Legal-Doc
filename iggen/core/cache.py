# iggen/core/cache.py — SQLite cache for LLM codings and embeddings.
#
# IG coding is the expensive stage (one LLM call per provision batch, tens of
# seconds each). Everything downstream -- induction, profiling, comparison --
# is cheap and re-runs in seconds. Caching at the coding boundary means the
# clustering and scoring parameters can be swept freely without paying for
# inference again.
#
# Coding keys are content-addressed on (prompt_version, model, clause text),
# so editing the coder prompt or switching models invalidates cleanly without
# a manual purge.

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
from pathlib import Path
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS codings (
    cache_key    TEXT PRIMARY KEY,
    prompt_ver   TEXT NOT NULL,
    model        TEXT NOT NULL,
    payload      TEXT NOT NULL,
    created_at   TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS embeddings (
    cache_key    TEXT PRIMARY KEY,
    model        TEXT NOT NULL,
    dim          INTEGER NOT NULL,
    vector       BLOB NOT NULL,
    created_at   TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS documents (
    doc_id       TEXT PRIMARY KEY,
    source_path  TEXT,
    text         TEXT NOT NULL,
    created_at   TEXT DEFAULT CURRENT_TIMESTAMP
);
"""


def _hash(*parts: str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(str(p).encode("utf-8"))
        h.update(b"\x1f")
    return h.hexdigest()


class Cache:
    """Thread-safe SQLite cache. Safe to disable with enabled=False."""

    def __init__(self, path: Path, enabled: bool = True):
        self.path = Path(path)
        self.enabled = enabled
        self._lock = threading.Lock()
        self._conn: Optional[sqlite3.Connection] = None
        if self.enabled:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    # ── IG codings ───────────────────────────────────────────────────────────

    @staticmethod
    def coding_key(prompt_version: str, model: str, clause_text: str) -> str:
        return _hash(prompt_version, model, clause_text)

    def get_coding(self, key: str) -> Optional[dict]:
        if not self.enabled or self._conn is None:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT payload FROM codings WHERE cache_key = ?", (key,)
            ).fetchone()
        if row is None:
            return None
        try:
            return json.loads(row[0])
        except json.JSONDecodeError:
            logger.warning("Corrupt cached coding %s — ignoring", key[:12])
            return None

    def put_coding(self, key: str, prompt_version: str, model: str, payload: dict) -> None:
        if not self.enabled or self._conn is None:
            return
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO codings (cache_key, prompt_ver, model, payload) "
                "VALUES (?, ?, ?, ?)",
                (key, prompt_version, model, json.dumps(payload)),
            )
            self._conn.commit()

    # ── Embeddings ───────────────────────────────────────────────────────────

    @staticmethod
    def embedding_key(model: str, text: str) -> str:
        return _hash(model, text)

    def get_embedding(self, key: str) -> Optional[np.ndarray]:
        if not self.enabled or self._conn is None:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT dim, vector FROM embeddings WHERE cache_key = ?", (key,)
            ).fetchone()
        if row is None:
            return None
        dim, blob = row
        return np.frombuffer(blob, dtype=np.float32).reshape(dim)

    def put_embedding(self, key: str, model: str, vector: np.ndarray) -> None:
        if not self.enabled or self._conn is None:
            return
        vec = np.asarray(vector, dtype=np.float32)
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO embeddings (cache_key, model, dim, vector) "
                "VALUES (?, ?, ?, ?)",
                (key, model, int(vec.shape[0]), vec.tobytes()),
            )
            self._conn.commit()

    # ── Documents ────────────────────────────────────────────────────────────

    def put_document(self, doc_id: str, source_path: str, text: str) -> None:
        if not self.enabled or self._conn is None:
            return
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO documents (doc_id, source_path, text) VALUES (?, ?, ?)",
                (doc_id, source_path, text),
            )
            self._conn.commit()

    def get_document(self, doc_id: str) -> Optional[str]:
        if not self.enabled or self._conn is None:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT text FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
        return row[0] if row else None

    # ── Introspection ────────────────────────────────────────────────────────

    def stats(self) -> dict[str, Any]:
        if not self.enabled or self._conn is None:
            return {"enabled": False}
        with self._lock:
            return {
                "enabled": True,
                "path": str(self.path),
                "codings": self._conn.execute("SELECT COUNT(*) FROM codings").fetchone()[0],
                "embeddings": self._conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0],
                "documents": self._conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0],
            }

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

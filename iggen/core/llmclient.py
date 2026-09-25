# iggen/core/llmclient.py — LLM access.
#
# Reuses MALDCA's client (maldca/core/llm.py) so both pipelines share one
# backend, one model, and one set of Ollama/HF settings. maldca/ is not an
# installed package, so its directory is put on sys.path before import --
# maldca's own modules use flat imports ("from config import ...", "from
# core.llm import ...") which only resolve with maldca/ itself on the path.

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_MALDCA_DIR = Path(__file__).resolve().parent.parent.parent / "maldca"


def _ensure_maldca_on_path() -> None:
    p = str(_MALDCA_DIR)
    if p not in sys.path:
        # Appended, not prepended: maldca/ contains modules with generic names
        # (config.py, core/) that would otherwise shadow iggen's own.
        sys.path.append(p)


_client = None


def get_client():
    """Return the shared LLM client (Ollama or HF, per MALDCA's config)."""
    global _client
    if _client is not None:
        return _client
    _ensure_maldca_on_path()
    from core.llm import get_llm_client  # noqa: E402  (maldca's core, not iggen's)
    _client = get_llm_client()
    return _client


def set_client(client) -> None:
    """Inject a client (used by tests to run the pipeline without an LLM)."""
    global _client
    _client = client


class StubClient:
    """
    Deterministic offline client for tests.

    `responses` maps a substring of the prompt to the dict that should be
    returned; the first matching key wins. Unmatched prompts return
    `default`.
    """

    def __init__(self, responses: Optional[dict[str, dict]] = None, default: Optional[dict] = None):
        self.responses = responses or {}
        self.default = default
        self.calls: list[str] = []

    def verify(self) -> bool:
        return True

    def generate_json(self, prompt: str, **kwargs) -> Optional[dict]:
        self.calls.append(prompt)
        for key, value in self.responses.items():
            if key in prompt:
                return value
        return self.default

    def generate(self, prompt: str, **kwargs) -> str:
        self.calls.append(prompt)
        return ""

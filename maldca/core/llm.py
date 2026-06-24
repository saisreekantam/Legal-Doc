# core/llm.py — Open-source LLM client via Ollama
# Used by: attribute_extractor.py, reasoning.py
# Requires: ollama running locally  →  ollama pull qwen3:14b
#
# Qwen3 thinking mode:
#   generate_json() enables think=True so the model reasons before outputting JSON.
#   The <think>...</think> block is stripped before JSON parsing — only the
#   final answer is returned.  This improves accuracy on ambiguous legal text
#   at the cost of ~2x inference time per call.

import json
import logging
import re
import time
from typing import Optional

import requests

from config import (
    OLLAMA_BASE_URL, OLLAMA_PRIMARY_MODEL, OLLAMA_FALLBACK_MODEL, OLLAMA_TIMEOUT,
    LLM_BACKEND,
)

logger = logging.getLogger(__name__)


class OllamaClient:
    """
    Thin wrapper around the Ollama HTTP API.
    Supports structured JSON output with retry logic.
    """

    def __init__(
        self,
        base_url: str = OLLAMA_BASE_URL,
        model: str = OLLAMA_PRIMARY_MODEL,
        timeout: int = OLLAMA_TIMEOUT,
    ):
        self.base_url  = base_url.rstrip("/")
        self.model     = model
        self.timeout   = timeout
        self._verified = False

    # ── Health check ──────────────────────────────────────────────────────

    def verify(self) -> bool:
        """Check Ollama is running and the model is available. Tries fallback."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if resp.status_code != 200:
                logger.error("Ollama not reachable at %s", self.base_url)
                return False

            available = {m["name"] for m in resp.json().get("models", [])}
            # Normalize: "llama3.1:8b" and "llama3.1" are the same
            def _matches(model_name: str) -> bool:
                return any(
                    a == model_name or a.startswith(model_name.split(":")[0])
                    for a in available
                )

            if _matches(self.model):
                logger.info("Ollama ready — model: %s", self.model)
                self._verified = True
                return True

            if _matches(OLLAMA_FALLBACK_MODEL):
                logger.warning(
                    "Primary model %s not found — falling back to %s",
                    self.model, OLLAMA_FALLBACK_MODEL,
                )
                self.model = OLLAMA_FALLBACK_MODEL
                self._verified = True
                return True

            logger.error(
                "Neither %s nor %s found in Ollama. Run: ollama pull %s",
                self.model, OLLAMA_FALLBACK_MODEL, self.model,
            )
            return False

        except requests.exceptions.ConnectionError:
            logger.error(
                "Cannot connect to Ollama at %s — is it running? (ollama serve)",
                self.base_url,
            )
            return False

    # ── Core inference ─────────────────────────────────────────────────────

    def _is_qwen3(self) -> bool:
        """True if the active model is Qwen3 (needs thinking-mode handling)."""
        return "qwen3" in self.model.lower()

    def _strip_thinking(self, text: str) -> str:
        """
        Remove <think>...</think> blocks that Qwen3 emits before its answer.
        These contain the model's internal reasoning and must be stripped
        before JSON parsing or downstream use.
        """
        import re
        return re.sub(r"<think>[\s\S]*?</think>", "", text).strip()

    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.1,
        max_retries: int = 3,
        num_ctx: int = 8192,
    ) -> str:
        """
        Call Ollama /api/generate. Returns raw text response.
        Retries on connection errors with exponential back-off.
        For Qwen3: thinking tokens are stripped from the returned string.
        """
        payload = {
            "model":  self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": 8192,   # extra budget for thinking + response
                "num_ctx":     num_ctx,
                "seed":        42,
            },
        }
        if system:
            payload["system"] = system

        # Qwen3: enable thinking for richer reasoning
        if self._is_qwen3():
            payload["think"] = True

        for attempt in range(1, max_retries + 1):
            try:
                resp = requests.post(
                    f"{self.base_url}/api/generate",
                    json=payload,
                    timeout=self.timeout,
                )
                resp.raise_for_status()
                text = resp.json()["response"].strip()
                # Strip Qwen3 thinking block — keep only the final answer
                if self._is_qwen3():
                    text = self._strip_thinking(text)
                return text

            except requests.exceptions.Timeout:
                logger.warning("Ollama timeout (attempt %d/%d)", attempt, max_retries)
                if attempt == max_retries:
                    raise
                time.sleep(2 ** attempt)

            except requests.exceptions.RequestException as e:
                logger.error("Ollama request error: %s", e)
                raise

        return ""  # unreachable but satisfies type checker

    # ── Structured JSON extraction ─────────────────────────────────────────

    def generate_json(
        self,
        prompt: str,
        system: Optional[str] = None,
        max_retries: int = 3,
        num_ctx: int = 16384,
    ) -> Optional[dict]:
        """
        Call Ollama with format="json" (grammar-constrained decoding).
        This guarantees syntactically valid JSON — no quote-in-string or
        comma errors from the model.  Falls back to regex extraction if
        the server is an older Ollama version that ignores the format flag.

        temperature=0.0 + seed=42 makes extraction fully reproducible.
        """
        json_system = (system or "") + (
            "\n\nIMPORTANT: Respond with valid JSON only. "
            "No markdown, no explanation outside the JSON object."
        )

        payload = {
            "model":  self.model,
            "prompt": prompt,
            "system": json_system,
            "stream": False,
            "format": "json",          # grammar-constrained JSON decoding
            "options": {
                "temperature": 0.0,    # deterministic extraction
                "num_predict": 8192,   # larger budget: thinking tokens + JSON answer
                "num_ctx":     num_ctx,
                "seed":        42,
            },
        }

        # Qwen3: disable thinking for JSON extraction.
        # format="json" (grammar-constrained decoding) and think=True conflict in
        # Ollama — the grammar constraint applies before thinking completes, causing
        # degraded extraction.  We rely on the larger model quality + 16K context
        # instead.  Thinking is kept ON for generate() (free-form reasoning agent).
        if self._is_qwen3():
            payload["think"] = False

        for attempt in range(1, max_retries + 1):
            try:
                resp = requests.post(
                    f"{self.base_url}/api/generate",
                    json=payload,
                    timeout=self.timeout,
                )
                resp.raise_for_status()
                raw = resp.json()["response"].strip()
            except requests.exceptions.Timeout:
                logger.warning("Ollama timeout (attempt %d/%d)", attempt, max_retries)
                if attempt == max_retries:
                    raise
                time.sleep(2 ** attempt)
                continue
            except requests.exceptions.RequestException as e:
                logger.error("Ollama request error: %s", e)
                raise

            # Strip Qwen3 thinking block before any other processing.
            # The <think>...</think> content is the model's internal reasoning —
            # it must be removed before JSON parsing.
            if self._is_qwen3():
                raw = self._strip_thinking(raw)

            # Strip any stray markdown fences (older Ollama versions)
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw.strip())

            # Pull out first JSON object/array if preamble slipped through
            match = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", raw)
            if match:
                raw = match.group(1)

            try:
                return json.loads(raw)
            except json.JSONDecodeError as e:
                logger.warning(
                    "JSON parse failed (attempt %d/%d): %s\nRaw: %s",
                    attempt, max_retries, e, raw[:200],
                )
                if attempt < max_retries:
                    payload["prompt"] = (
                        f"The following is malformed JSON. "
                        f"Fix ONLY the syntax and return valid JSON:\n\n{raw}"
                    )

        logger.error("Failed to extract valid JSON after %d attempts", max_retries)
        return None


# ── Singleton accessor ────────────────────────────────────────────────────
# Agents import `get_llm_client()` rather than instantiating directly.
# This ensures one connection is reused across the pipeline.

_client = None


def get_llm_client():
    """
    Returns the active LLM client — OllamaClient or HFTransformersClient,
    selected via config.LLM_BACKEND (env: MALDCA_LLM_BACKEND).
    Both expose the same generate()/generate_json()/verify() interface.
    """
    global _client
    if _client is not None:
        return _client

    if LLM_BACKEND == "hf_transformers":
        from core.llm_hf import HFTransformersClient
        _client = HFTransformersClient()
        if not _client.verify():
            raise RuntimeError(
                "Local HF transformers model failed to load. "
                "Check config.HF_MODEL_PATH points to a valid local snapshot."
            )
        return _client

    _client = OllamaClient()
    if not _client.verify():
        raise RuntimeError(
            "Ollama is not available. Start it with: ollama serve\n"
            f"Then pull a model: ollama pull {OLLAMA_PRIMARY_MODEL}"
        )
    return _client

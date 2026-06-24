# core/llm_hf.py — Local HuggingFace transformers LLM backend (alternative to Ollama)
#
# Used when OLLAMA_BASE_URL is unreachable / OLLAMA model unavailable on the
# host (e.g. the shared lab server has no disk space for `ollama pull`).
# Loads Qwen3-14B directly from the local HF cache and serves it in-process.
#
# Mirrors OllamaClient's public interface (generate / generate_json / verify)
# so attribute_extractor.py and reasoning.py work unmodified regardless of
# which backend is active — see get_llm_client() in core/llm.py.
#
# Qwen3 thinking mode is controlled via the chat template's enable_thinking
# flag (no grammar-constrained decoding available locally, so generate_json()
# uses prompting + regex extraction + retry, same fallback path as Ollama's
# generate_json when format="json" isn't honored).

import json
import logging
import re
import threading
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import HF_MODEL_PATH, HF_DEVICE

logger = logging.getLogger(__name__)

# Module-level shared state — the 30GB model must be loaded exactly ONCE
# regardless of how many HFTransformersClient instances LangGraph creates
# across (potentially concurrent) agent nodes. A per-instance singleton in
# core.llm is not sufficient: parallel parser/extractor nodes each obtained
# their own client and raced to load the model simultaneously, causing a
# CUDA OOM (each load needs ~30GB; two at once exceeds the 47GB GPU).
_load_lock = threading.Lock()
_generate_lock = threading.Lock()   # serialize model.generate() across concurrent agent nodes
_shared_tokenizer = None
_shared_model = None


class HFTransformersClient:
    """In-process Qwen3-14B client backed by transformers (no Ollama needed)."""

    def __init__(self, model_path: str = HF_MODEL_PATH, device: str = HF_DEVICE):
        self.model_path = model_path
        self.device = device
        self._verified = False

    # ── Health check ──────────────────────────────────────────────────────

    def verify(self) -> bool:
        try:
            self._load()
            self._verified = True
            return True
        except Exception as e:
            logger.error("Failed to load local HF model %s: %s", self.model_path, e)
            return False

    @property
    def _tokenizer(self):
        self._load()
        return _shared_tokenizer

    @property
    def _model(self):
        self._load()
        return _shared_model

    def _load(self):
        global _shared_tokenizer, _shared_model
        if _shared_model is not None:
            return
        with _load_lock:
            if _shared_model is not None:   # re-check after acquiring lock
                return
            logger.info("Loading local HF model from %s on %s ...", self.model_path, self.device)
            _shared_tokenizer = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True)
            _shared_model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                dtype=torch.bfloat16,
                device_map=self.device,
                local_files_only=True,
            )
            logger.info("Local HF model loaded — footprint: %.1f GB",
                        _shared_model.get_memory_footprint() / 1e9)

    # ── Shared helpers ─────────────────────────────────────────────────────

    def _strip_thinking(self, text: str) -> str:
        return re.sub(r"<think>[\s\S]*?</think>", "", text).strip()

    def _chat(self, prompt: str, system: Optional[str], enable_thinking: bool,
              max_new_tokens: int, temperature: float) -> str:
        self._load()
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        text = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        inputs = self._tokenizer([text], return_tensors="pt").to(self._model.device)

        gen_kwargs = dict(max_new_tokens=max_new_tokens)
        if temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=temperature)
        else:
            gen_kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)

        with _generate_lock, torch.no_grad():
            out = self._model.generate(**inputs, **gen_kwargs)

        response = self._tokenizer.decode(
            out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True
        )
        return response.strip()

    # ── Free-form generation (reasoning agent) ─────────────────────────────

    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.1,
        max_retries: int = 3,
        num_ctx: int = 8192,
    ) -> str:
        text = self._chat(prompt, system, enable_thinking=True,
                          max_new_tokens=4096, temperature=temperature)
        return self._strip_thinking(text)

    # ── Structured JSON extraction (attribute extractor) ───────────────────

    def generate_json(
        self,
        prompt: str,
        system: Optional[str] = None,
        max_retries: int = 3,
        num_ctx: int = 16384,
    ) -> Optional[dict]:
        json_system = (system or "") + (
            "\n\nIMPORTANT: Respond with valid JSON only. "
            "No markdown, no explanation outside the JSON object."
        )

        current_prompt = prompt
        for attempt in range(1, max_retries + 1):
            raw = self._chat(current_prompt, json_system, enable_thinking=False,
                             max_new_tokens=4096, temperature=0.0)
            raw = self._strip_thinking(raw)

            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw.strip())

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
                    current_prompt = (
                        f"The following is malformed JSON. "
                        f"Fix ONLY the syntax and return valid JSON:\n\n{raw}"
                    )

        logger.error("Failed to extract valid JSON after %d attempts", max_retries)
        return None

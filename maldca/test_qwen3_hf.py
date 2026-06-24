# Quick load + generation smoke test for Qwen3-14B via transformers (HF backend)
# Verifies: model loads on GPU, thinking mode can be disabled, JSON output is sensible

import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import os
MODEL_PATH = os.path.expanduser(
    "~/.cache/huggingface/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18"
)
DEVICE = "cuda:1"   # GPU 1 is idle (per nvidia-smi check) — keep off GPU 0/2 (in active use)

print(f"Loading model from local path {MODEL_PATH} on {DEVICE} ...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    dtype=torch.bfloat16,
    device_map=DEVICE,
    local_files_only=True,
)
print("Model loaded. Memory footprint:", model.get_memory_footprint() / 1e9, "GB")

# ── Test 1: thinking mode disabled, plain generation ──────────────────────
prompt = "In one sentence, what is the difference between UDRP and a national domain dispute resolution policy?"
messages = [{"role": "user", "content": prompt}]
text = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
)
inputs = tokenizer([text], return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=200, do_sample=False, temperature=None, top_p=None, top_k=None)
response = tokenizer.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
print("\n=== TEST 1: plain generation (thinking disabled) ===")
print(response.strip())

# ── Test 2: JSON-structured extraction ────────────────────────────────────
json_prompt = (
    "Extract the following from this sentence as JSON with keys "
    '"mechanism" (string) and "is_administrative" (bool):\n\n'
    '"Disputes under the UDRP are resolved through mandatory administrative '
    'proceedings before an approved dispute-resolution provider."\n\n'
    "Respond with JSON only."
)
messages = [{"role": "user", "content": json_prompt}]
text = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
)
inputs = tokenizer([text], return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=200, do_sample=False, temperature=None, top_p=None, top_k=None)
response = tokenizer.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
print("\n=== TEST 2: JSON extraction (thinking disabled) ===")
print(response.strip())

try:
    cleaned = response.strip().strip("`").replace("json\n", "").strip()
    parsed = json.loads(cleaned)
    print("\n✓ Parsed JSON successfully:", parsed)
except Exception as e:
    print(f"\n✗ JSON parse failed: {e}")

print("\nDone.")

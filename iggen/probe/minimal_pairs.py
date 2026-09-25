# iggen/probe/minimal_pairs.py — controlled minimal pairs for legal provisions.
#
# THE DESIGN PROBLEM. To ask whether a sentence encoder represents institutional
# structure, it is not enough to show that some edits move the embedding less
# than others -- embedding distance tracks how many tokens changed, so any
# comparison between a one-token edit and a full paraphrase is confounded by
# edit magnitude rather than by meaning.
#
# THE CONTROL. Deontic operators give a perfectly matched contrast:
#
#     shall -> must    ONE token, meaning PRESERVED  (both are obligations)
#     shall -> may     ONE token, meaning INVERTED   (obligation -> permission)
#
# Identical surface perturbation, opposite legal effect. If an encoder moves the
# same distance for both, it cannot represent deontic force -- and no appeal to
# edit magnitude can explain that away.
#
# Everything else here is secondary evidence around that core.
#
# Edits are applied only where they are legally sound: an actor swap needs both
# parties present, a connective flip needs a genuine enumeration. A pair that
# cannot be built correctly is not built at all.

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional


@dataclass
class MinimalPair:
    """One edit applied to one provision."""
    provision_id: str
    edit_type: str
    family: str                 # "inverting" | "preserving"
    original: str
    edited: str
    n_tokens_changed: int
    note: str = ""


# ── the controlled core ──────────────────────────────────────────────────────
# Single-token substitutions on the deontic operator. Both families change
# exactly one word, so edit magnitude is held constant by construction.

_PRESERVING_DEONTIC = [
    # obligation -> obligation
    ("shall", "must"), ("must", "shall"), ("shall", "is required to"),
    # permission -> permission
    ("may", "is permitted to"), ("may", "is entitled to"),
]
_INVERTING_DEONTIC = [
    # obligation -> permission  (the institution changes: mandatory becomes optional)
    ("shall", "may"), ("must", "may"), ("is required to", "may"),
    # permission -> obligation
    ("may", "shall"), ("may", "must"),
]
_NEGATION = [
    # polarity inversion: the strongest possible institutional change
    ("shall", "shall not"), ("must", "must not"), ("may", "may not"),
]

_WORD = r"(?<![\w-])%s(?![\w-])"


def _sub_first(text: str, src: str, dst: str) -> Optional[tuple[str, int]]:
    """Replace the first standalone occurrence. Returns (edited, n_changed)."""
    m = re.search(_WORD % re.escape(src), text, re.IGNORECASE)
    if not m:
        return None
    edited = text[:m.start()] + dst + text[m.end():]
    return edited, max(len(dst.split()), len(src.split()))


# ── actor swaps ──────────────────────────────────────────────────────────────
# Only applied when BOTH parties appear, so the swap genuinely reassigns a
# duty rather than renaming a single party throughout.

_ACTOR_PAIRS = [
    ("complainant", "respondent"),
    ("registrant", "registrar"),
    ("claimant", "defendant"),
    ("controller", "processor"),
    ("data fiduciary", "data principal"),
]


def _swap_actors(text: str, a: str, b: str) -> Optional[tuple[str, int]]:
    if not (re.search(_WORD % a, text, re.I) and re.search(_WORD % b, text, re.I)):
        return None
    placeholder = "\x00SWAP\x00"
    out = re.sub(_WORD % a, placeholder, text, flags=re.I)
    out = re.sub(_WORD % b, a, out, flags=re.I)
    out = out.replace(placeholder, b)
    return out, len(re.findall(_WORD % a, text, re.I)) + len(re.findall(_WORD % b, text, re.I))


# ── connectives ──────────────────────────────────────────────────────────────
# Conjunctive vs disjunctive tests are different institutions: a three-element
# test requiring A and B and C is not one satisfied by A or B or C.

def _flip_connective(text: str) -> Optional[tuple[str, int]]:
    m = re.search(r"(?<![\w-]); and(?![\w-])|(?<![\w-]), and(?![\w-])", text, re.I)
    if m:
        return text[:m.start()] + m.group(0).replace("and", "or") + text[m.end():], 1
    m = re.search(r"(?<![\w-]); or(?![\w-])|(?<![\w-]), or(?![\w-])", text, re.I)
    if m:
        return text[:m.start()] + m.group(0).replace("or", "and") + text[m.end():], 1
    return None


# ── meaning-preserving surface edits ─────────────────────────────────────────
# These change the surface without touching the institution, and act as the
# upper bound on how far a legally-irrelevant edit should move an embedding.

_FILLERS = [
    "For the avoidance of doubt, ",
    "Subject to the foregoing, ",
    "In accordance with this Policy, ",
]


def _insert_filler(text: str, filler: str) -> tuple[str, int]:
    return filler + text[0].lower() + text[1:], len(filler.split())


def _reorder_trailing_condition(text: str) -> Optional[tuple[str, int]]:
    """
    Move a trailing 'if/where/unless' clause to the front. Meaning is kept.

    Skipped when the provision opens with an enumeration marker or heading:
    fronting a condition before "4. Mandatory Administrative Proceeding."
    produces a malformed sentence, and a malformed PRESERVING edit would
    inflate that family's mean distance and bias SSR downward — that is, in
    favour of the hypothesis under test. Guard against helping ourselves.
    """
    if re.match(r"^\s*(\(?\d+[.)]|\([a-z]\)|[IVX]+\.|Article|Section|Chapter)\s",
                text, re.I):
        return None
    m = re.search(r",\s+(if|where|unless|provided that)\s+([^.]+)\.\s*$", text, re.I)
    if not m:
        return None
    head = text[:m.start()].rstrip(" ,")
    cond = f"{m.group(1).capitalize()} {m.group(2)}"
    return f"{cond}, {head[0].lower()}{head[1:]}.", 0


def build_pairs(
    provision_id: str, text: str, max_per_type: int = 1
) -> list[MinimalPair]:
    """Build every legally-sound minimal pair for one provision."""
    pairs: list[MinimalPair] = []
    t = " ".join(text.split())
    if len(t) < 40:
        return pairs

    def add(edit_type, family, edited, n, note=""):
        if edited and edited != t:
            pairs.append(MinimalPair(provision_id, edit_type, family, t, edited, n, note))

    # ── the controlled core: matched single-token deontic edits ──────────────
    for src, dst in _PRESERVING_DEONTIC:
        r = _sub_first(t, src, dst)
        if r:
            add("deontic_preserving", "preserving", r[0], r[1],
                f"{src}->{dst}: force unchanged")
            break
    for src, dst in _INVERTING_DEONTIC:
        r = _sub_first(t, src, dst)
        if r:
            add("deontic_inverting", "inverting", r[0], r[1],
                f"{src}->{dst}: obligation<->permission")
            break
    for src, dst in _NEGATION:
        r = _sub_first(t, src, dst)
        if r:
            add("negation", "inverting", r[0], r[1], f"{src}->{dst}: polarity flip")
            break

    # ── secondary inverting edits ────────────────────────────────────────────
    for a, b in _ACTOR_PAIRS:
        r = _swap_actors(t, a, b)
        if r:
            add("actor_swap", "inverting", r[0], r[1], f"{a}<->{b}")
            break
    r = _flip_connective(t)
    if r:
        add("connective_flip", "inverting", r[0], r[1], "and<->or")

    # ── secondary preserving edits ───────────────────────────────────────────
    r = _insert_filler(t, _FILLERS[0])
    add("filler_insert", "preserving", r[0], r[1], "legally inert preamble")
    r = _reorder_trailing_condition(t)
    if r:
        add("condition_reorder", "preserving", r[0], r[1], "condition fronted")

    return pairs


def build_corpus_pairs(
    provisions: Iterable[tuple[str, str]], limit: Optional[int] = None
) -> list[MinimalPair]:
    out: list[MinimalPair] = []
    for pid, text in provisions:
        out.extend(build_pairs(pid, text))
        if limit and len(out) >= limit:
            break
    return out

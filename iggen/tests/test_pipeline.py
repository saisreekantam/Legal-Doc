# iggen/tests/test_pipeline.py — offline test suite.
#
# Runs the entire pipeline without an LLM or a downloaded encoder, using
# StubClient + HashingEmbedder, so the induction and scoring logic is verified
# independently of inference quality.
#
#   python -m pytest iggen/tests/test_pipeline.py -q
#   python iggen/tests/test_pipeline.py            (no pytest needed)

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from iggen.agents.compare import Comparator, deontic_agreement
from iggen.agents.ig_coder import IGCoder, is_institutional_candidate, normalize_actor
from iggen.agents.induce import DimensionInducer, discriminativeness
from iggen.agents.ingest import clean_text
from iggen.agents.profile import Profiler, resolve_deontic
from iggen.agents.segment import segment
from iggen.core.embed import Embedder, HashingEmbedder, set_model
from iggen.core.llmclient import StubClient
from iggen.core.schema import (
    DEONTIC_MAY,
    DEONTIC_MUST,
    DEONTIC_MUST_NOT,
    DEONTIC_NONE,
    DimensionInstance,
    DocumentProfile,
    Provision,
    Statement,
    build_function_phrase,
    normalize_deontic,
)

set_model(HashingEmbedder())
EMB = Embedder(cache=None)


# ── schema ───────────────────────────────────────────────────────────────────

def test_deontic_negation_never_collapses_to_positive():
    """The single most consequential one-token distinction in legal text."""
    assert normalize_deontic("shall") == DEONTIC_MUST
    assert normalize_deontic("shall not") == DEONTIC_MUST_NOT
    assert normalize_deontic("may not") == DEONTIC_MUST_NOT
    assert normalize_deontic("must not") == DEONTIC_MUST_NOT
    assert normalize_deontic("is prohibited from") == DEONTIC_MUST_NOT
    assert normalize_deontic("may") == DEONTIC_MAY
    assert normalize_deontic("is entitled to") == DEONTIC_MAY
    assert normalize_deontic(None) == DEONTIC_NONE
    assert normalize_deontic("") == DEONTIC_NONE


def test_function_phrase_excludes_deontic():
    """
    Obligation and permission over the same function must cluster together,
    so the comparison stage can score their divergence rather than silently
    splitting them into separate dimensions.
    """
    must = {"A": "The Registrar", "D": "shall", "I": "transfer",
            "Bdir": "the domain name"}
    may = {"A": "The Registrar", "D": "may", "I": "transfer",
           "Bdir": "the domain name"}
    assert build_function_phrase(must, "regulative") == build_function_phrase(may, "regulative")
    assert "shall" not in build_function_phrase(must, "regulative")


def test_function_phrase_constitutive_uses_efp():
    comps = {"E": "A Panel", "F": "means", "P": "an administrative body"}
    phrase = build_function_phrase(comps, "constitutive")
    assert "Panel" in phrase and "administrative" in phrase


def test_normalize_actor_strips_articles_and_qualifiers():
    assert normalize_actor("The Complainant") == "complainant"
    assert normalize_actor("a Data Fiduciary") == "data fiduciary"
    assert normalize_actor("The Provider, who is appointed,") == "provider"
    assert normalize_actor(None) == ""


# ── ingest / segment ─────────────────────────────────────────────────────────

def test_clean_text_removes_page_furniture():
    raw = "HEADER\n1. The Panel shall decide.\n3\nHEADER\n2. Costs are borne.\nHEADER\n"
    out = clean_text(raw)
    assert "HEADER" not in out          # repeated header stripped
    assert "\n3\n" not in out           # bare page number stripped
    assert "The Panel shall decide." in out


def test_clean_text_dehyphenates():
    assert "administrative" in clean_text("the adminis-\ntrative panel shall act.")


def test_segment_splits_on_markers():
    text = (
        "1. The Complainant shall submit a complaint to the Provider in "
        "accordance with these rules and the applicable procedure.\n"
        "2. The Respondent may file a response within twenty days of the "
        "commencement of the administrative proceeding.\n"
        "3. The Panel shall decide the dispute on the basis of the statements "
        "and documents submitted by the parties."
    )
    provs = segment(text, "doc")
    assert len(provs) == 3
    assert provs[0].marker == "1."
    assert all(p.doc_id == "doc" for p in provs)
    assert "Complainant" in provs[0].text


def test_segment_merges_undersized_and_splits_oversized():
    long_block = "1. " + " ".join(
        f"The Provider shall perform obligation number {i} without delay."
        for i in range(120)
    )
    provs = segment(long_block, "doc")
    assert len(provs) > 1
    assert all(len(p.text) <= 1600 for p in provs)


def test_institutional_screen_is_recall_safe():
    assert is_institutional_candidate(
        "The Registrar shall transfer the domain name to the Complainant upon receipt."
    )
    assert is_institutional_candidate(
        'For the purposes of this Policy, "Panel" means the administrative body appointed.'
    )
    # Page navigation carries no modal and no definitional verb.
    assert not is_institutional_candidate("Home About Contact Downloads Sitemap Links")
    assert not is_institutional_candidate("Short")


# ── induction ────────────────────────────────────────────────────────────────

def test_discriminativeness_peaks_at_half_corpus():
    assert discriminativeness(5, 10) == 1.0
    assert discriminativeness(10, 10) == 0.0     # in every doc: no signal
    assert discriminativeness(0, 10) == 0.0
    assert discriminativeness(2, 10) < discriminativeness(4, 10)


def _stmt(doc, i, phrase, deontic=DEONTIC_MUST, actor="panel", stype="regulative"):
    return Statement(
        statement_id=f"{doc}::{i}",
        doc_id=doc,
        provision_id=f"{doc}::p{i}",
        statement_type=stype,
        components={"A": actor, "D": deontic, "I": phrase},
        deontic=deontic,
        actor=actor,
        function_phrase=phrase,
    )


def _toy_corpus():
    """
    6 documents: 3 'panel' institutions, 3 'court' institutions.
    Both groups share a registration function (non-discriminative);
    each group has its own dispute-resolution function (discriminative).
    """
    statements = []
    for d in ("panelA", "panelB", "panelC"):
        statements += [
            _stmt(d, 1, "panel decide the domain name dispute"),
            _stmt(d, 2, "registrar register the domain name", actor="registrar"),
        ]
    for d in ("courtA", "courtB", "courtC"):
        statements += [
            _stmt(d, 1, "court adjudicate the domain name litigation", actor="court"),
            _stmt(d, 2, "registrar register the domain name", actor="registrar"),
        ]
    return statements, ["panelA", "panelB", "panelC", "courtA", "courtB", "courtC"]


def test_induction_finds_discriminative_dimensions_and_drops_universal_ones():
    statements, docs = _toy_corpus()
    inducer = DimensionInducer(embedder=EMB, distance_threshold=0.35)
    dims = inducer.induce(statements, n_docs=len(docs))

    assert len(inducer.all_dimensions) >= 2

    # The registration function is in all 6 documents -> filtered as universal.
    universal = [d for d in inducer.all_dimensions if d.doc_freq == len(docs)]
    assert universal, "expected a universal cluster in the toy corpus"
    kept_ids = {d.dimension_id for d in dims}
    assert not (kept_ids & {d.dimension_id for d in universal})

    # The two mechanism functions survive, each in exactly 3 of 6 documents.
    assert len(dims) >= 2
    assert all(d.doc_freq == 3 for d in dims[:2])
    assert all(d.discriminativeness == 1.0 for d in dims[:2])


# ── profiling ────────────────────────────────────────────────────────────────

def test_resolve_deontic_prefers_frequency_then_constraint():
    assert resolve_deontic([DEONTIC_MUST, DEONTIC_MUST, DEONTIC_MAY]) == DEONTIC_MUST
    # Tie -> the more constraining force wins.
    assert resolve_deontic([DEONTIC_MUST, DEONTIC_MUST_NOT]) == DEONTIC_MUST_NOT
    assert resolve_deontic([DEONTIC_NONE, DEONTIC_NONE]) == DEONTIC_NONE
    assert resolve_deontic([]) == DEONTIC_NONE


def test_profile_records_absence_explicitly():
    statements, docs = _toy_corpus()
    inducer = DimensionInducer(embedder=EMB, distance_threshold=0.35)
    dims = inducer.induce(statements, n_docs=len(docs))
    profiles = Profiler().build(docs, statements, dims)

    # Every document gets an instance for every dimension — absence is a value,
    # not a missing key.
    for doc in docs:
        assert set(profiles[doc].instances) == {d.dimension_id for d in dims}
    assert any(not i.present for i in profiles["panelA"].instances.values())
    assert profiles["panelA"].present_dimensions() != profiles["courtA"].present_dimensions()


# ── comparison ───────────────────────────────────────────────────────────────

def test_deontic_agreement_rules():
    assert deontic_agreement(DEONTIC_MUST, DEONTIC_MUST) == 1.0
    assert deontic_agreement(DEONTIC_MUST, DEONTIC_MUST_NOT) == 0.0   # opposite polarity
    assert deontic_agreement(DEONTIC_MAY, DEONTIC_MUST_NOT) == 0.0
    assert 0.0 < deontic_agreement(DEONTIC_MUST, DEONTIC_MAY) < 1.0


def _profile(doc_id, present: dict[str, tuple[bool, str, str]]) -> DocumentProfile:
    p = DocumentProfile(doc_id=doc_id)
    for dim, (is_present, deontic, actor) in present.items():
        p.instances[dim] = DimensionInstance(
            dimension_id=dim, present=is_present, deontic=deontic, actor=actor
        )
    return p


def _cmp(dim_ids):
    from iggen.core.schema import InducedDimension
    dims = [InducedDimension(dimension_id=d, label=d) for d in dim_ids]
    return Comparator(dims, embedder=EMB)


def test_shared_absence_earns_no_credit():
    """
    Two documents that both lack a dimension are not thereby alike. The
    dimension must leave the average entirely rather than scoring 1.0.
    """
    c = _cmp(["D1", "D2"])
    a = _profile("a", {"D1": (True, DEONTIC_MUST, "panel"), "D2": (False, DEONTIC_NONE, "")})
    b = _profile("b", {"D1": (True, DEONTIC_MUST, "panel"), "D2": (False, DEONTIC_NONE, "")})
    score = c.score_pair(a, b)
    assert score.convergence == 1.0
    assert score.n_union == 1          # D2 excluded, not counted as agreement
    assert "D2" not in score.per_dimension


def test_absence_in_one_document_is_full_divergence():
    c = _cmp(["D1", "D2"])
    a = _profile("a", {"D1": (True, DEONTIC_MUST, "panel"), "D2": (True, DEONTIC_MUST, "panel")})
    b = _profile("b", {"D1": (True, DEONTIC_MUST, "panel"), "D2": (False, DEONTIC_NONE, "")})
    score = c.score_pair(a, b)
    assert score.per_dimension["D2"] == 0.0
    assert score.n_only_a == 1 and score.n_only_b == 0
    assert score.convergence == 0.5


def test_deontic_conflict_is_detected_and_penalized():
    c = _cmp(["D1"])
    a = _profile("a", {"D1": (True, DEONTIC_MUST, "panel")})
    b = _profile("b", {"D1": (True, DEONTIC_MUST_NOT, "panel")})
    score = c.score_pair(a, b)
    assert score.convergence == 0.0
    assert score.deontic_conflicts == ["D1"]


def test_different_actor_reduces_agreement():
    """Same function, same deontic, different bound actor => real divergence."""
    c = _cmp(["D1"])
    same = c.score_pair(
        _profile("a", {"D1": (True, DEONTIC_MUST, "panel")}),
        _profile("b", {"D1": (True, DEONTIC_MUST, "panel")}),
    )
    diff = c.score_pair(
        _profile("a", {"D1": (True, DEONTIC_MUST, "administrative panel")}),
        _profile("b", {"D1": (True, DEONTIC_MUST, "civil court judge")}),
    )
    assert same.convergence == 1.0
    assert diff.convergence < same.convergence


def test_convergence_is_symmetric():
    c = _cmp(["D1", "D2", "D3"])
    a = _profile("a", {"D1": (True, DEONTIC_MUST, "x"), "D2": (True, DEONTIC_MAY, "y"),
                       "D3": (False, DEONTIC_NONE, "")})
    b = _profile("b", {"D1": (True, DEONTIC_MAY, "x"), "D2": (False, DEONTIC_NONE, ""),
                       "D3": (True, DEONTIC_MUST, "z")})
    assert c.score_pair(a, b).convergence == c.score_pair(b, a).convergence


def test_conformity_is_asymmetric_and_ignores_extra_dimensions():
    """
    Reference-anchored conformity is a DIFFERENT quantity from symmetric
    convergence: elaborating beyond the reference is not non-conformity.
    """
    c = _cmp(["D1", "D2", "D3"])
    ref = _profile("ref", {"D1": (True, DEONTIC_MUST, "panel"),
                           "D2": (True, DEONTIC_MUST, "panel"),
                           "D3": (False, DEONTIC_NONE, "")})
    full = _profile("full", {"D1": (True, DEONTIC_MUST, "panel"),
                             "D2": (True, DEONTIC_MUST, "panel"),
                             "D3": (True, DEONTIC_MUST, "panel")})   # extra dimension
    partial = _profile("partial", {"D1": (True, DEONTIC_MUST, "panel"),
                                   "D2": (False, DEONTIC_NONE, ""),
                                   "D3": (False, DEONTIC_NONE, "")})

    assert c.score_conformity(full, ref).conformity == 1.0        # extras not penalized
    assert c.score_conformity(partial, ref).conformity == 0.5
    assert c.score_conformity(partial, ref).missing_dimensions == ["D2"]
    # Asymmetry: ref implements only 2 of full's 3 dimensions.
    assert c.score_conformity(ref, full).conformity < 1.0


def test_two_nonconformant_docs_converge_with_each_other():
    """
    THE judicial x judicial case. Two documents that both lack the reference's
    institutions are highly convergent WITH EACH OTHER while conforming to the
    reference at ~0. MALDCA reported these as one number and scored 0.521
    against an expert value of 0.000; separating the quantities dissolves it.
    """
    c = _cmp(["D_panel", "D_test", "D_court"])
    ref = _profile("ref", {"D_panel": (True, DEONTIC_MUST, "panel"),
                           "D_test": (True, DEONTIC_MUST, "panel"),
                           "D_court": (False, DEONTIC_NONE, "")})
    j1 = _profile("j1", {"D_panel": (False, DEONTIC_NONE, ""),
                         "D_test": (False, DEONTIC_NONE, ""),
                         "D_court": (True, DEONTIC_MUST, "court")})
    j2 = _profile("j2", {"D_panel": (False, DEONTIC_NONE, ""),
                         "D_test": (False, DEONTIC_NONE, ""),
                         "D_court": (True, DEONTIC_MUST, "court")})

    assert c.score_pair(j1, j2).convergence == 1.0      # alike as institutions
    assert c.score_conformity(j1, ref).conformity == 0.0  # but not conformant
    assert c.score_conformity(j2, ref).conformity == 0.0


# ── actor normalization ──────────────────────────────────────────────────────

def _actor_stmt(doc, actor, phrase, i):
    return Statement(
        statement_id=f"{doc}::{i}", doc_id=doc, provision_id=f"{doc}::p{i}",
        statement_type="regulative", components={"A": actor},
        actor=actor, function_phrase=phrase,
    )


def _deixis_corpus():
    """
    The UDRP binds `you` and `we`; other policies bind `the Respondent` and
    `the Registrar`. Same institutional roles, no shared tokens.
    """
    return [
        _actor_stmt("d1", "you", "submit a response to the complaint", 1),
        _actor_stmt("d1", "you", "be bound by the registration agreement", 2),
        _actor_stmt("d2", "the respondent", "submit a response to the complaint", 1),
        _actor_stmt("d2", "the respondent", "be bound by the registration agreement", 2),
    ]


def test_functional_normalization_resolves_deixis_where_lexical_cannot():
    from iggen.agents.actor_norm import ActorNormalizer

    corpus = _deixis_corpus()
    lexical = ActorNormalizer(embedder=EMB, mode="lexical", distance_threshold=0.5).fit(corpus)
    functional = ActorNormalizer(embedder=EMB, mode="functional", distance_threshold=0.5).fit(corpus)

    # `you` and `the respondent` share no tokens, so surface clustering cannot
    # merge them -- that is the whole reason functional profiles exist.
    assert lexical.role_of(corpus[0]) != lexical.role_of(corpus[2])
    assert functional.role_of(corpus[0]) == functional.role_of(corpus[2])


def test_actor_without_usable_profile_is_left_unnormalized_not_guessed():
    """A zero profile must be declined, not clustered — and must not crash."""
    from iggen.agents.actor_norm import ActorNormalizer

    corpus = _deixis_corpus() + [_actor_stmt("d3", "", "", 1)]
    norm = ActorNormalizer(embedder=EMB, mode="hybrid", distance_threshold=0.5).fit(corpus)
    assert norm.roles
    assert norm.role_of(corpus[-1]) == ""          # falls back, no invented role
    applied = norm.apply(corpus)
    assert len(applied) == len(corpus)


def test_condition_agreement_penalizes_one_sided_gating():
    """
    "the panel shall order transfer IF X" is not "the panel shall order
    transfer", even when presence, deontic and actor all agree.
    """
    from iggen.core.schema import InducedDimension
    c = Comparator([InducedDimension(dimension_id="D1", label="D1")],
                   embedder=EMB, use_condition_agreement=True)
    assert c.condition_agreement("", "") == 1.0                       # both ungated
    assert c.condition_agreement("if bad faith is shown",
                                 "if bad faith is shown") == 1.0      # same gate
    assert c.condition_agreement("if bad faith is shown", "") < 1.0   # one gated only
    # Disabled by default, so earlier results stay comparable.
    off = Comparator([InducedDimension(dimension_id="D1", label="D1")], embedder=EMB)
    assert off.condition_agreement("if bad faith is shown", "") == 1.0


# ── IG 2.0 conformance gate ──────────────────────────────────────────────────

def test_verbatim_check_rejects_paraphrase_accepts_exact_span():
    """
    IG 2.0 requires component values to be exact quotations. The measured
    failure was the coder writing "are not obliged" for a provision reading
    "There are no fees payable by the Respondent" — a phrase not in the text.
    """
    from iggen.core.ig_rules import is_verbatim
    src = "There are no fees payable by the Respondent unless they elect otherwise."
    assert is_verbatim("no fees payable", src)
    assert is_verbatim(None, src)                  # absent component is fine
    assert not is_verbatim("are not obliged", src)  # invented phrase


def test_deontic_must_be_operator_not_clause():
    from iggen.core.ig_rules import deontic_is_operator
    assert deontic_is_operator("shall not")[0]
    assert deontic_is_operator("may")[0]
    assert not deontic_is_operator("must publish on its website")[0]
    assert not deontic_is_operator("is administered by")[0]   # main verb, no operator
    assert not deontic_is_operator("does not prevent either party from")[0]


def test_repair_splits_clause_deontic_and_preserves_negation():
    from iggen.core.ig_rules import repair_statement, split_deontic
    # Negation must survive: reducing "shall not" to "shall" would invert the
    # institution, which is the worst error this representation can make.
    assert split_deontic("shall not transfer the domain name")[0] == "shall not"

    src = "The Registry must publish on its website the list of registrars."
    stmt = {"statement_type": "regulative",
            "components": {"A": "The Registry", "D": "must publish on its website",
                           "I": None, "Bdir": "the list of registrars"}}
    fixed, repairs = repair_statement(stmt, src)
    assert fixed["components"]["D"] == "must"
    assert fixed["components"]["I"] == "publish on its website"
    assert repairs


def test_repair_never_overwrites_an_existing_aim():
    """Recovering the remainder must not clobber a component already coded."""
    from iggen.core.ig_rules import repair_statement
    src = "The Registry must publish on its website the list of registrars."
    stmt = {"statement_type": "regulative",
            "components": {"A": "The Registry", "D": "must publish on its website",
                           "I": "publish", "Bdir": "the list"}}
    fixed, _ = repair_statement(stmt, src)
    assert fixed["components"]["D"] == "must"
    assert fixed["components"]["I"] == "publish"      # untouched


def test_gate_retries_on_violation_and_keeps_the_better_answer():
    """
    A re-ask is accepted only if it reduces violations; a worse retry is
    discarded rather than trusted just because it came second.
    """
    src = ("The Registrar shall not transfer the domain name during a pending "
           "administrative proceeding brought under this Policy.")
    provision = Provision(provision_id="doc::1", doc_id="doc", text=src)

    bad = {"provision_id": "doc::1", "statements": [{
        "statement_type": "regulative",
        "components": {"A": "The Registrar", "D": "is forbidden from transferring",
                       "I": "transfer", "Bdir": "the domain name"},
        "confidence": "high"}]}
    good = {"provision_id": "doc::1", "statements": [{
        "statement_type": "regulative",
        "components": {"A": "The Registrar", "D": "shall not",
                       "I": "transfer", "Bdir": "the domain name"},
        "confidence": "high"}]}

    class RetryClient(StubClient):
        def generate_json(self, prompt, **kwargs):
            self.calls.append(prompt)
            # The retry prompt names the violations; the first call does not.
            if "RULE VIOLATIONS THAT MUST BE FIXED" in prompt:
                return {"codings": [good]}
            return {"codings": [bad]}

    coder = IGCoder(client=RetryClient(), cache=None)
    statements = coder.code_document([provision])

    assert len(statements) == 1
    assert statements[0].deontic == DEONTIC_MUST_NOT       # negation survived
    assert coder.stats["conformance_retries"] == 1
    assert coder.stats["provisions_clean_after_retry"] == 1
    assert coder.stats["provisions_with_residual_violations"] == 0


def test_gate_rejects_a_retry_that_drops_statements():
    """
    A re-code returning fewer statements trivially has fewer violations.
    Accepting it would silently delete coded institutions, which reads
    downstream as institutional ABSENCE — a fabricated signal.
    """
    src = ("The Registrar shall not transfer the domain name during a pending "
           "proceeding, and the Provider shall notify the parties of the outcome.")
    provision = Provision(provision_id="doc::1", doc_id="doc", text=src)

    two_stmts = {"provision_id": "doc::1", "statements": [
        {"statement_type": "regulative",
         "components": {"A": "The Registrar", "D": "is forbidden from transferring",
                        "I": "transfer", "Bdir": "the domain name"}},
        {"statement_type": "regulative",
         "components": {"A": "The Provider", "D": "shall",
                        "I": "notify", "Bdir": "the parties"}},
    ]}
    # Clean, but only one statement — the second was dropped.
    one_stmt = {"provision_id": "doc::1", "statements": [
        {"statement_type": "regulative",
         "components": {"A": "The Registrar", "D": "shall not",
                        "I": "transfer", "Bdir": "the domain name"}},
    ]}

    class ShrinkingClient(StubClient):
        def generate_json(self, prompt, **kwargs):
            self.calls.append(prompt)
            if "RULE VIOLATIONS THAT MUST BE FIXED" in prompt:
                return {"codings": [one_stmt]}
            return {"codings": [two_stmts]}

    coder = IGCoder(client=ShrinkingClient(), cache=None)
    statements = coder.code_document([provision])

    assert len(statements) == 2                                  # both kept
    assert coder.stats["retries_rejected_statement_loss"] == 1
    assert coder.stats["provisions_with_residual_violations"] == 1


def test_gate_survives_malformed_statements_from_the_model():
    """
    Regression: a live run crashed on India's DPDP Act when the model returned
    a statement as a bare string. Malformed entries must be counted, not fatal.
    """
    src = "The Data Fiduciary shall erase personal data upon withdrawal of consent."
    provision = Provision(provision_id="doc::1", doc_id="doc", text=src)
    mixed = {"provision_id": "doc::1", "statements": [
        "The Data Fiduciary shall erase personal data",          # bare string
        {"statement_type": "regulative", "components": "oops"},   # components not a dict
        {"statement_type": "regulative",
         "components": {"A": "The Data Fiduciary", "D": "shall",
                        "I": "erase", "Bdir": "personal data"}},
    ]}
    coder = IGCoder(client=StubClient(default={"codings": [mixed]}), cache=None)
    statements = coder.code_document([provision])
    assert coder.stats["malformed_statements"] == 1
    assert any(s.actor == "data fiduciary" for s in statements)


def test_gate_records_residual_violations_rather_than_dropping_statements():
    """
    A statement that stays non-conformant is kept and counted. Dropping it
    would register downstream as institutional ABSENCE — a fabricated signal.
    """
    src = "This Policy is administered by the Provider under its supplemental rules."
    provision = Provision(provision_id="doc::1", doc_id="doc", text=src)
    bad = {"provision_id": "doc::1", "statements": [{
        "statement_type": "regulative",
        "components": {"A": "This Policy", "D": "is administered by",
                       "I": "administered"},
        "confidence": "low"}]}

    coder = IGCoder(client=StubClient(default={"codings": [bad]}), cache=None)
    statements = coder.code_document([provision])

    assert len(statements) == 1                       # kept, not dropped
    assert coder.stats["provisions_with_residual_violations"] == 1
    assert coder.stats["residual_violations"] >= 1


# ── end to end (no LLM) ──────────────────────────────────────────────────────

def _stub_coding(provision_id: str, actor: str, deontic: str, aim: str, obj: str) -> dict:
    return {
        "provision_id": provision_id,
        "statements": [{
            "statement_type": "regulative",
            "components": {"A": actor, "D": deontic, "I": aim, "Bdir": obj,
                           "Bind": None, "Cac": None, "Cex": None, "O": None,
                           "E": None, "F": None, "P": None, "M": None},
            "notation": f"A({actor}) D({deontic}) I({aim}) Bdir({obj})",
            "confidence": "high",
        }],
    }


def test_coder_normalizes_and_builds_statements():
    provision = Provision(
        provision_id="doc::1", doc_id="doc",
        text="The Registrar shall not transfer the domain name during the proceeding.",
    )
    client = StubClient(default={"codings": [
        _stub_coding("doc::1", "The Registrar", "shall not", "transfer", "the domain name")
    ]})
    coder = IGCoder(client=client, cache=None)
    statements = coder.code_document([provision])

    assert len(statements) == 1
    s = statements[0]
    assert s.deontic == DEONTIC_MUST_NOT     # negation preserved through the chain
    assert s.actor == "registrar"
    assert "shall" not in s.function_phrase
    assert s.doc_id == "doc"


def test_coder_retries_provisions_dropped_from_a_batch():
    """
    Silent provision loss would register downstream as institutional ABSENCE —
    the one signal this pipeline must never fabricate.
    """
    provs = [
        Provision(provision_id=f"doc::{i}", doc_id="doc",
                  text=f"The Provider shall perform duty {i} without undue delay in all cases.")
        for i in range(1, 4)
    ]

    class DroppingClient(StubClient):
        def generate_json(self, prompt, **kwargs):
            self.calls.append(prompt)
            ids = [p.provision_id for p in provs if f"provision_id: {p.provision_id} " in prompt]
            if len(ids) > 1:
                ids = ids[:1]              # drop all but the first
            return {"codings": [
                _stub_coding(i, "The Provider", "shall", "perform", "duty") for i in ids
            ]}

    coder = IGCoder(client=DroppingClient(), cache=None)
    statements = coder.code_document(provs)
    assert len(statements) == 3            # recovered by single retry
    assert coder.stats["retries"] == 2
    assert coder.stats["failures"] == 0


def test_end_to_end_separates_mechanisms():
    """
    Full chain on a synthetic 4-document corpus. Two 'panel' documents and two
    'court' documents, sharing registration boilerplate. Same-mechanism pairs
    must outscore cross-mechanism pairs — with the dimensions induced, never
    declared.
    """
    from iggen.pipeline import Pipeline

    panel_text = (
        "1. The Panel shall decide the domain name dispute between the parties.\n"
        "2. The Registrar shall register the domain name upon application by the applicant.\n"
        "3. The Complainant shall prove bad faith registration of the domain name.\n"
    )
    court_text = (
        "1. The Court shall adjudicate the domain name litigation between the parties.\n"
        "2. The Registrar shall register the domain name upon application by the applicant.\n"
        "3. The Plaintiff shall file civil proceedings before the competent court.\n"
    )

    tmp = Path(__file__).parent / "_tmp_corpus"
    tmp.mkdir(exist_ok=True)
    try:
        for name, text in [("panelA", panel_text), ("panelB", panel_text),
                           ("courtA", court_text), ("courtB", court_text)]:
            (tmp / f"{name}.txt").write_text(text)

        def coding_for(prompt: str) -> dict:
            out = []
            for line in prompt.split("--- provision_id: ")[1:]:
                pid = line.split(" ---")[0].strip()
                body = line.lower()
                if "panel shall decide" in body:
                    out.append(_stub_coding(pid, "The Panel", "shall", "decide", "the dispute"))
                elif "court shall adjudicate" in body:
                    out.append(_stub_coding(pid, "The Court", "shall", "adjudicate", "the litigation"))
                elif "register the domain" in body:
                    out.append(_stub_coding(pid, "The Registrar", "shall", "register", "the domain name"))
                elif "bad faith" in body:
                    out.append(_stub_coding(pid, "The Complainant", "shall", "prove", "bad faith"))
                elif "civil proceedings" in body:
                    out.append(_stub_coding(pid, "The Plaintiff", "shall", "file", "civil proceedings"))
                else:
                    out.append({"provision_id": pid, "statements": []})
            return {"codings": out}

        class CorpusClient(StubClient):
            def generate_json(self, prompt, **kwargs):
                self.calls.append(prompt)
                return coding_for(prompt)

        pipeline = Pipeline(
            cache=None, embedder=EMB, client=CorpusClient(), use_cache=False
        )
        # Cache=None is passed explicitly; Pipeline builds a disabled one.
        from iggen.core.cache import Cache
        pipeline.cache = Cache(Path("/tmp/unused_iggen.db"), enabled=False)
        pipeline.coder.cache = None

        result = pipeline.run(sorted(tmp.glob("*.txt")), reference_id="panelA")

        assert len(result.doc_ids) == 4
        assert result.statements, "coder produced no statements"
        assert result.dimensions, "induction produced no discriminative dimensions"

        by_pair = {(p.doc_a, p.doc_b): p.convergence for p in result.pairs}
        same = by_pair[("panelA", "panelB")]
        cross = by_pair[("courtA", "panelA")]
        assert same > cross, f"same-mechanism {same} should exceed cross {cross}"

        conf = {c.doc: c.conformity for c in result.conformity}
        assert conf["panelB"] > conf["courtA"], (
            f"panelB conformity {conf['panelB']} should exceed courtA {conf['courtA']}"
        )
    finally:
        for f in tmp.glob("*"):
            f.unlink()
        tmp.rmdir()


# ── runner ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import traceback

    tests = [(n, o) for n, o in sorted(globals().items())
             if n.startswith("test_") and callable(o)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
        except Exception:
            failed += 1
            print(f"  FAIL  {name}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)

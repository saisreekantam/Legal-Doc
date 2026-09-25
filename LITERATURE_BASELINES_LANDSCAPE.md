# Prior Work & Baselines for Legal Document Comparison / Convergence

**Literature scan — September 2026**
*Companion to `ATTENTION_FAILURE_LEGAL_STRUCTURE.md`. Answers two questions: what already
exists that you must cite or beat, and how the agentic architecture generalizes past the 44
attributes.*

> ⚠️ **Verification note.** This was assembled from search results and abstracts, not from
> reading every full paper. Venues, numbers, and arXiv IDs are as reported by search snippets.
> **Verify each citation before it goes into a paper.** Items marked 🔴 are ones I could not
> confirm beyond a snippet.

---

## Part I — The landscape, organized by what each community actually does

### C1. EU directive transposition — **your closest true prior art**

This is the same task shape as yours: a supranational template (EU directive / UDRP) and
national instruments that implement it (national measures / NDRPs). If you cite nothing else,
cite this cluster.

| Work | Method | Relevance |
|---|---|---|
| Nanda et al., *Unsupervised and supervised text similarity systems for automated identification of national implementing measures of European directives*, **Artificial Intelligence and Law** (2018) — [link](https://link.springer.com/article/10.1007/s10506-018-9236-y) | word/paragraph embeddings from multilingual legal corpora; paragraph vectors beat word2vec/fastText | Direct predecessor. Same problem, pooled-similarity solution |
| *A Text Similarity Approach for Automated Transposition Detection of EU Directives*, Maastricht (2016) — [link](https://cris.maastrichtuniversity.nl/en/publications/a-text-similarity-approach-for-automated-transposition-detection-) | lexical + semantic similarity, EuroVoc knowledge | Establishes the baseline family |
| *Exploiting Textual Similarity Techniques in Harmonization of Laws*, AIxIA 2021 — [link](https://link.springer.com/chapter/10.1007/978-3-031-08421-8_13) | NLP pipeline for EU↔national correspondence | Uses the word "harmonization" — same framing as your convergence |
| *Towards semi-automating European legislative harmonisation analysis: harmonised glossary for LLM-based legal concept detection* (2025) — [link](https://www.sciencedirect.com/science/article/pii/S2212473X25000446) | LLM-based concept detection with a curated glossary | The 2025 move toward LLMs — and note the *glossary*, i.e. they too need a hand-built schema |

**Why this matters for your framing:** these are all **retrieval** systems — "which national
paragraph transposes directive article 5(2)?" — evaluated with precision/recall over
alignments. **None of them produce a document-pair convergence score**, and all of them use
pooled or lexical similarity. Your §2 critique lands squarely on this literature, and the
last entry shows the field is currently solving the schema problem by hand-writing a glossary
— exactly the bottleneck your §6 IG plan attacks.

### C2. Fine-grained legal comparison — **the most direct methodological neighbor**

- **LegDiff / SLeDoC** — *Fine-Grained Semantic Comparison of Legal Documents using LLMs*,
  ACL SRW 2026 — [paper](https://aclanthology.org/2026.acl-srw.86/) ·
  [code](https://github.com/s-nlp/SLeDoC)
  Span-aware semantic comparison benchmark: manually annotated pairs of legal paragraphs from
  different documents, plus a synthetic generation pipeline and a visualization tool. Explicit
  motivation: *"existing tools rely on character-level diffs and therefore miss paraphrases and
  semantic shifts."*

  **This is a runnable baseline and a publicly available benchmark — get it.** It is the
  closest thing to your task that has code. Two things to note: (a) it operates at
  **paragraph-pair** granularity, and (b) its label space is *semantic change*, not
  *institutional structure*. Your differentiator is that document-level structural convergence
  does **not** decompose into aggregated paragraph diffs — because a missing institution has
  no paragraph to diff against. That is F1 (absence-blindness) restated at the benchmark level,
  and it is a clean, defensible gap.

### C3. Institutional Grammar automation — **prior art on your generalization plan; read before drafting**

This is the cluster you most need to confront, because your `ig_agent.py` is **not** the first
attempt to automate IG coding.

| Work | What it does |
|---|---|
| Frantz, Siddiki & Rizo, *Institutional Grammar 2.0 Codebook*, arXiv [2008.08937](https://arxiv.org/abs/2008.08937) | The spec you already implement (IG Core / Extended / Logico) |
| Rice, Siddiki, Frey et al., *Machine coding of policy texts with the Institutional Grammar*, **Public Administration** (2021) — [Wiley](https://onlinelibrary.wiley.com/doi/abs/10.1111/padm.12711) · [open PDF](https://par.nsf.gov/servlets/purl/10284681) | NLP + ML to auto-code policy in IG terms. The canonical citation |
| Bushouse, Virgüez-Ruiz, Chakraborti & Frey (2024/25), *Using Semantic Role Labeling to Automate Institutional Grammar Coding of Nonprofit Laws and Policies*, **Nonprofit Policy Forum** — [doi](https://doi.org/10.1515/npf-2024-0048) | SRL→ABDI. Reports deontic extraction matching human coding "almost perfectly"; ~0.7 accuracy treated as good performance; per-component ("case") evaluation protocol |
| [IG Research Initiative](https://institutionalgrammar.org/resources/published-research/) | Coding guides + published coded corpora (food safety, aquaculture, irrigation, nonprofit law) |

**Consequences you must absorb:**
1. **"We automated IG coding with an LLM" is a weak contribution.** SRL-based coding already
   exists and reports high deontic accuracy. Your novelty has to be elsewhere.
2. **The real novelty available to you: nobody uses IG for *pairwise document comparison*.**
   IG has been used to *describe* institutions, not to *compare* two of them and produce a
   convergence score. Your IG-MDCS is the contribution; the coding agent is infrastructure.
   Frame it that way or a reviewer will correctly say the coding part is done.
3. **The SRL system is a free baseline for your IG agent** (rung 1 of the validation ladder),
   and their per-component evaluation protocol solves your ground-truth problem — adopt it
   rather than inventing one.
4. Their released coded corpora give you the cross-domain calibration set flagged in the
   previous note.

### C4. Deontic modality — the A×D binding, already a task

- **LexDeMod** — Sancheti, Garimella, Srinivasan & Rudinger, *Agent-Specific Deontic Modality
  Detection in Legal Language*, **EMNLP 2022**, arXiv [2211.12752](https://arxiv.org/abs/2211.12752).
  Corpus of English contracts annotated for deontic modality **tied to specific contracting
  parties**. Two tasks: agent-specific multi-label modality classification, and modality +
  trigger span detection. Transfers from lease → employment/rental agreements.
- *A BERT-based deontic logic learner*, **IP&M** (2023) — [link](https://www.sciencedirect.com/science/article/abs/pii/S0306457323001115).
  Reports BERT **cannot** achieve good deontic-modality classification without fine-tuning, and
  that labeled legal data is scarce.

**Direct relevance:** LexDeMod is literally the *agent-specific* deontic task — the A×D binding
you argued pooling destroys. It is (a) supporting evidence that the field agrees actor-bound
modality is a distinct hard problem, (b) a drop-in replacement for your NF dimension, which is
currently a keyword counter at AUC 0.562, and (c) a pretrained component for IG's D and A slots.

### C5. Graph-based compliance — **structural support for your IG-MDCS design**

- **GraphCompliance** — *Aligning Policy and Context Graphs for LLM-Based Regulatory
  Compliance*, arXiv [2510.26309](https://arxiv.org/pdf/2510.26309). Builds a **policy graph**
  and a **context graph** and aligns them; compares against embedding retrieval, RAG, and
  LLM-only baselines on GDPR-derived data. 🔴 exact numbers not extracted.
- *A Multi-Agent RAG Framework for Regulatory Compliance Checking* — [ACM](https://dl.acm.org/doi/pdf/10.1145/3785472)
- *LLM-assisted Extraction of Regulatory Requirements: A Case Study on the GDPR* (RE 2025) —
  [PDF](https://orbilu.uni.lu/bitstream/10993/65265/1/2025-RE-ACSBLSVS.pdf)
- *AudAgent: Automated Auditing of Privacy Policy Compliance in AI Agents*, arXiv [2511.07441](https://arxiv.org/pdf/2511.07441)

**Why it matters:** GraphCompliance independently validates your core design intuition —
*graph/structure alignment beats vector similarity for legal reasoning* — with published
numbers, which de-risks your §7 proposal. **Differentiate clearly:** they align a policy to an
*operational context* (compliance checking, asymmetric, one policy). You align a policy to
*another policy* (convergence, symmetric, two jurisdictions). Different problem, shared insight.

### C6. Policy diffusion via text reuse — **the tradition paper 1 challenges**

- Linder, Desmarais, Burgess & Giraudy, *Text as Policy: Measuring Policy Similarity through
  Bill Text Reuse*, **Policy Studies Journal** (2020) — [SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2812607) ·
  [Wiley](https://onlinelibrary.wiley.com/doi/abs/10.1111/psj.12257). Smith-Waterman (SWAlign)
  local alignment over ~500,000 US state bills; validated against sponsor ideology, NCSL policy
  categories, and known diffusion networks.
- Wilkerson et al., *Tracing the Flow of Policy Ideas in Legislatures: A Text Reuse Approach*;
  *The Legislative Influence Detector*.

**This is the single most useful confrontation available to you.** The dominant quantitative
method for measuring policy similarity across jurisdictions is **text reuse** — and your BM25
result (AUC = 0.404, *below chance*) is direct evidence that within a policy family, surface
overlap is **negatively** predictive of institutional convergence. Running SWAlign on your
27-country corpus and showing it fails is a high-value experiment aimed at a large, receptive
audience (political science / policy studies), not just legal NLP.

### C7. Comparative constitutions — **the gap stated in the field's own vocabulary**

The [Comparative Constitutions Project](https://comparativeconstitutionsproject.org/) /
Constitute (Elkins & Ginsburg) built a constitution comparison tool that assesses similarity
along exactly two axes:

- **textual alignment** — do drafters use the same language?
- **thematic alignment** — do constitutions cover similar topics regardless of wording?

and measures convergence over time with **cosine similarity**
([tools](https://comparativeconstitutionsproject.org/concept-analysis-tools/)).

**Neither axis is institutional-structural alignment.** A constitution that names a
constitutional court and one that assigns review to the ordinary judiciary are textually
different and thematically identical — and institutionally distinct in the way that actually
matters. That third axis is your contribution, and being able to state it in the established
vocabulary of the leading comparative-constitutions group is a gift for your introduction.

### C8. Case-law similarity — adjacent, largely inapplicable

Hier-SPCNet ([arXiv 2007.03225](https://arxiv.org/pdf/2007.03225)); *Legal case document
similarity: You need both network and text*, IP&M 2022
([link](https://www.sciencedirect.com/science/article/abs/pii/S0306457322001716)); network-based
paragraph filtering, AI&Law 2023
([link](https://link.springer.com/article/10.1007/s10506-023-09375-6)).

Task is precedent retrieval; the strongest signal is the **citation network**, which you do not
have (NDRPs don't cite each other). Cite to show awareness, then set aside — with the
observation that their finding *"you need both network and text"* is the same lesson as yours:
text alone is insufficient for legal similarity. They add citation structure; you add
institutional structure.

### C9. General legal benchmarks — context, not baselines

LegalBench ([arXiv 2308.11462](https://arxiv.org/abs/2308.11462)), LexGLUE, CUAD, COLIEE,
LawBench, Multi-Legal-Bench 🔴, and:

- **CrossLex** — *A Source-Grounded Benchmark for Cross-Jurisdictional Legal Reasoning*,
  arXiv [2608.01292](https://arxiv.org/abs/2608.01292). Same-fact questions across China,
  California, Germany; 55 legal issues, 385 fact groups, 6,149 instances; tasks include joint
  cross-jurisdictional comparison; proposes a "Grounded Joint" metric. Finding: models answer
  correctly but **fail at accurate cross-jurisdictional citation**.

CrossLex is the nearest cross-jurisdictional benchmark, but it is **QA-shaped** (same facts →
different outcomes) rather than **document-pair-shaped** (two instruments → structural
distance). Use it to argue the cross-jurisdictional problem is live and unsolved, and that the
document-pair formulation is missing from it.

### C10. Comparative-law methodology — vocabulary for functional equivalence

*Computational Equivalence: A Structured Lab Methodology for Comparative Law* 🔴
([Academia.edu](https://www.academia.edu/145499829/)) — proposes a 31-point **Taxonomy of
Relative Equivalence** and a "Legal Distance" metric (0.0–3.0) with tiers **Total / Functional
/ Partial / No Direct Equivalence**.

**Not peer-reviewed — do not cite as a result.** But the *tiering* is worth stealing
conceptually: your MDCS currently outputs a scalar, and comparative law's central concept
(Zweigert & Kötz's functional method) says the interesting distinction is between *formal*
equivalence and *functional* equivalence. A UDRP-style panel and a specialized IP tribunal may
be functionally equivalent while structurally distinct. **Your current system would call that
divergence. It might be convergence.** This is a genuine conceptual limitation in your
framework, separate from anything in the previous note — worth a paragraph in limitations.

---

## Part II — The gap

Nobody currently does:

> **pairwise, document-level, institutional-structural convergence scoring across
> jurisdictions, with absence as a first-class signal, and without a hand-authored schema.**

Broken down, and this is where each piece is currently missing:

| Property | Who's closest | What's missing |
|---|---|---|
| Pairwise document-level score | EU transposition (C1) | they do retrieval/alignment, not scoring |
| Cross-jurisdictional | CrossLex (C9) | QA-shaped, not document-pair |
| Structural not textual | GraphCompliance (C5) | policy↔context, not policy↔policy |
| Absence as signal | — | **nobody** |
| Institutional schema | IG automation (C3) | never used for comparison |
| Schema-free | — | **nobody** — C1's 2025 work still hand-builds a glossary |

A targeted search for multi-agent LLM frameworks doing policy-document convergence scoring
returned nothing matching. **The niche is open.** The two properties nobody has — *absence as
signal* and *schema-free* — are exactly the two your next paper should claim.

---

## Part III — Baselines you should actually run

Ordered by value per hour. Items 4 and 5 are the ones reviewers will demand.

### Tier A — must run

1. **Long-context embedder.** 🔥 **Highest priority.** Every embedding baseline in
   `paper2_findings.md` caps at 256–512 tokens. A reviewer will say your result is a truncation
   artifact, and given the `LABSE_TEXT_CHARS` bug they'd have a point. Run one 8k–32k context
   model (`jina-embeddings-v3`, a Qwen3-Embedding, or `voyage-law-2` for the legal-domain
   variant). **Prediction: still ≤ 0.75 AUC** — because dilution (F2) and absence-blindness
   (F1) are not context-length problems. Once you show that, the critique becomes
   architectural rather than an implementation complaint, which is the whole argument.

2. **Single-prompt LLM baseline.** 🔥 **The missing ablation.** Give Qwen3-14B both documents
   and ask directly for a 0–1 convergence score, no decomposition, no agents. Right now nothing
   in your table isolates *the agent architecture* from *having an LLM at all* — every baseline
   is an embedding model. If a single prompt scores 0.95, thirteen agents are hard to defend;
   if it scores 0.75, your architecture claim is proven. **Either outcome is publishable, but
   you need the number**, and a reviewer will ask for it in the first round.

3. **LegDiff / SLeDoC** (C2) — public code, direct neighbor. Adapt it to score document pairs
   by aggregating paragraph-level semantic-change labels. Predicted failure mode: it cannot
   score the judicial-mechanism countries because there is no counterpart paragraph to compare
   — which *demonstrates* absence-blindness on a published system rather than asserting it.

4. **SWAlign text reuse** (C6) — the policy-diffusion standard. Predicted below-chance, same as
   BM25. Cheap, and it targets a whole second audience.

5. **Paragraph-vector / doc2vec à la Nanda et al.** (C1) — the EU transposition standard. Fills
   the "compared against the actual prior art for this exact task shape" box.

### Tier B — strengthens the IG paper

6. **SRL-based IG coder** (C3, Bushouse et al.) vs. your LLM IG agent, using their
   component-level "case" evaluation protocol. Solves your ground-truth problem *and* gives the
   IG agent a real baseline.
7. **LexDeMod-trained deontic model** (C4) replacing the NF keyword counter. NF is your weakest
   dimension (AUC 0.562); this is the principled fix, and it plugs straight into IG's D and A.
8. **Cross-encoder reranker** over section pairs — tests whether cross-document attention (F6)
   helps when applied to short spans rather than whole documents.

---

## Part IV — So how *does* this generalize?

Your question: *"we can't generalize with all legal docs right? how can we generalize this
agentic arch to all docs?"*

**Straight answer: no, and you shouldn't try — "all legal docs" is not one task.** A contract,
a constitution, a statute, and a dispute-resolution policy do not share a comparison semantics.
Chasing universality is how this project would fail. What generalizes is not a *schema* but a
*procedure*. Separate the invariant from the variant:

| Invariant across all regulatory text | Variant by domain |
|---|---|
| Legal documents are composed of institutional statements | Which statements are salient |
| Statements decompose into typed roles (who/how-bound/what/to-whom/when) | What counts as "the same" institution |
| Comparison is a matching problem over statement sets | The weighting of dimensions |
| Absence of a counterpart is meaningful | Whether absence is fatal or benign |

That gives a three-tier architecture. **The 44 attributes stop being "the method" and become
"one instantiation that Tier 2 should be able to rediscover."**

### Tier 1 — Universal: IG 2.0 decomposition (zero domain knowledge)

Every regulatory sentence → `A / D / I / Bdir / Bind / Cac / Cex / O`. No authoring required,
validated across food safety, aquaculture, irrigation, nonprofit law (C3), and now your DPDP
run. **Already built** (`maldca/agents/ig_agent.py`). This is the part that is genuinely
domain-general, and its generality is established by other people's work, not just yours —
which is an argument, not a hope.

### Tier 2 — **Schema induction** (the piece you're missing)

This is the actual answer to your question, and it is the paper.

Instead of a human writing 44 attributes, **derive the comparison dimensions from the corpus**:

```
1. IG-code every document in the corpus                    (Tier 1, no domain knowledge)
2. Embed each statement's (A, I, Bdir) triple              (embeddings used correctly:
                                                            short spans, semantic similarity
                                                            is the right operator here)
3. Cluster triples across all documents                    → each cluster = a candidate
                                                             institutional dimension
4. Keep clusters that are DISCRIMINATIVE across the corpus (present in some docs, absent in
                                                            others — high variance)
5. Each surviving cluster becomes a typed feature:
     • presence/absence of a statement in this cluster     ← absence, first-class (F1)
     • the deontic attached to it (must / may / must not)  ← F5
     • the actor bound by it                               ← the A×D binding
     • its activation conditions                           ← Cac
6. Compare documents over the induced feature space
```

On the NDRP corpus this should reproduce dimensions like *"panel decides dispute"* (present in
22/27), *"court decides dispute"* (5/27), *"complainant must show bad faith"* — i.e. **your 44
attributes should fall out of the procedure**.

**That is the validation, and it is a clean, falsifiable experiment you can run this month:**

> Run schema induction on the 27-country corpus. Measure how many of your 44 hand-written
> attributes are recovered as induced clusters.

Any outcome is a result. Recover 35/44 → the codebook was inducible, and the human labor was
avoidable. Recover 35 and surface 10 dimensions you *missed* → even better, because induced
dimensions are corpus-driven and unbiased by your UDRP priors. Recover 12/44 → you've found
the precise boundary of what can be automated, which is itself worth reporting honestly.

**Why this genuinely generalizes:** the induced schema is *corpus-specific*, which is correct —
you *want* DPDP×GDPR compared on consent, data-subject rights, and cross-border transfer, not
on panel composition. The **procedure** is universal; the **schema** is local. That is the
distinction you were missing when you framed the system as "just automation to find 44
attributes." It is currently automation of a fixed codebook. Tier 2 makes it **automation of
codebook construction**, which is a different kind of claim.

This also directly predicts a fix for your worst published failure: judicial×judicial
over-estimation (+0.521). Induced dimensions over a corpus containing Dominica, Kazakhstan,
Kuwait and Vietnam would surface *court-mechanism* dimensions that 44 UDRP-shaped attributes
have no slots for — so those pairs would finally be scored on features they actually possess,
instead of on the boilerplate that currently floats them.

### Tier 3 — Thin domain adaptation (~1 hour of expert time, and keep it)

An expert supplies dimension weights ("mechanism type dominates" = your 0.40 on F1) and
functional-equivalence rules ("a specialized IP tribunal counts as an administrative panel" —
the C10 problem).

**Do not try to automate this away.** Comparative law is explicit that salience is relative to
the purpose of the comparison; a system that picks weights by itself is not more general, it is
just hiding an unexamined choice. An hour of expert input per domain, *declared in the paper*,
is scientifically stronger than a hidden heuristic — and it is a rounding error next to the
months of codebook authoring that Tier 2 eliminates.

### What this buys you

| | Current MALDCA | Tier 1+2+3 |
|---|---|---|
| Human effort per new domain | weeks (author + validate a codebook) | ~1 hour (weights) |
| Generalizes to | domain-name policy | any regulatory corpus with ≥ ~15 comparable documents |
| Absence handling | via hand-specified slots | via induced-cluster non-membership |
| Failure mode | no slots for unanticipated institutions | induction surfaces them |
| Claim | "we automated a codebook" | **"we automated codebook construction"** |

**The honest boundary condition, which belongs in the paper:** Tier 2 needs a *corpus*, not a
pair. Induction requires enough comparable documents for cluster-discriminativeness to be
meaningful — probably 15+. So this generalizes to **corpus-level comparative institutional
analysis**, not to "compare these two arbitrary legal documents." State that limit up front; it
is a real constraint, and naming it is what separates a method paper from a demo.

---

## Part V — Concrete next actions

1. **Run the single-prompt LLM baseline** (Tier A #2). One afternoon, and it determines whether
   paper 2's architecture claim survives review. Do this before anything else.
2. **Run one long-context embedder** (Tier A #1) and fix `LABSE_TEXT_CHARS`. Removes the two
   easiest reviewer objections to your entire baselines table.
3. **Pull `s-nlp/SLeDoC`** and see whether LegDiff's task can be adapted to your corpus.
4. **Read Rice et al. (2021) and Bushouse et al. (2024) properly** before writing any IG paper.
   They constrain what you can claim, and their evaluation protocol solves a problem you have.
5. **Prototype Tier 2 schema induction on the existing 27 IG-codable documents** and measure
   attribute recovery. This is the experiment that answers your actual question, and it is the
   spine of paper 4.

---

## Sources

- [PROSLEX: expert-annotated legal statute prediction](https://arxiv.org/html/2608.08830) 🔴
- [Hier-SPCNet: legal statute hierarchy network for case similarity](https://arxiv.org/pdf/2007.03225)
- [Legal case document similarity: you need both network and text (IP&M 2022)](https://www.sciencedirect.com/science/article/abs/pii/S0306457322001716)
- [Network-based paragraph filtering for legal similarity (AI&Law 2023)](https://link.springer.com/article/10.1007/s10506-023-09375-6)
- [Computational Law: Datasets, Benchmarks, and Ontologies](https://arxiv.org/html/2503.04305v1)
- [NLP for the Legal Domain: A Survey of Tasks, Datasets](https://arxiv.org/pdf/2410.21306)
- [Fine-Grained Semantic Comparison of Legal Documents using LLMs (LegDiff, ACL SRW 2026)](https://aclanthology.org/2026.acl-srw.86/)
- [Unsupervised and supervised text similarity for EU national implementing measures (AI&Law 2018)](https://link.springer.com/article/10.1007/s10506-018-9236-y)
- [A Text Similarity Approach for Automated Transposition Detection of EU Directives](https://cris.maastrichtuniversity.nl/en/publications/a-text-similarity-approach-for-automated-transposition-detection-)
- [Exploiting Textual Similarity Techniques in Harmonization of Laws (AIxIA 2021)](https://link.springer.com/chapter/10.1007/978-3-031-08421-8_13)
- [Towards semi-automating European legislative harmonisation analysis (2025)](https://www.sciencedirect.com/science/article/pii/S2212473X25000446)
- [Institutional Grammar 2.0 Codebook](https://arxiv.org/abs/2008.08937)
- [Machine coding of policy texts with the Institutional Grammar (Public Administration 2021)](https://onlinelibrary.wiley.com/doi/abs/10.1111/padm.12711) · [open PDF](https://par.nsf.gov/servlets/purl/10284681)
- [SRL to Automate Institutional Grammar Coding of Nonprofit Laws (NPF 2024)](https://doi.org/10.1515/npf-2024-0048)
- [Institutional Grammar Research Initiative — published research](https://institutionalgrammar.org/resources/published-research/)
- [Agent-Specific Deontic Modality Detection in Legal Language (LexDeMod, EMNLP 2022)](https://arxiv.org/abs/2211.12752)
- [A BERT-based deontic logic learner (IP&M 2023)](https://www.sciencedirect.com/science/article/abs/pii/S0306457323001115)
- [GraphCompliance: Aligning Policy and Context Graphs](https://arxiv.org/pdf/2510.26309)
- [A Multi-Agent RAG Framework for Regulatory Compliance Checking](https://dl.acm.org/doi/pdf/10.1145/3785472)
- [LLM-assisted Extraction of Regulatory Requirements: GDPR case study (RE 2025)](https://orbilu.uni.lu/bitstream/10993/65265/1/2025-RE-ACSBLSVS.pdf)
- [AudAgent: Automated Auditing of Privacy Policy Compliance](https://arxiv.org/pdf/2511.07441)
- [Text as Policy: Measuring Policy Similarity through Bill Text Reuse (SSRN)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2812607) · [PSJ 2020](https://onlinelibrary.wiley.com/doi/abs/10.1111/psj.12257)
- [Tracing the Flow of Policy Ideas in Legislatures: A Text Reuse Approach](https://www.researchgate.net/publication/271590957_Tracing_the_Flow_of_Policy_Ideas_in_Legislatures_A_Text_Reuse_Approach)
- [Comparative Constitutions Project](https://comparativeconstitutionsproject.org/) · [concept analysis tools](https://comparativeconstitutionsproject.org/concept-analysis-tools/) · [new digital tools](https://comparativeconstitutionsproject.org/new-digital-tools-aid-comparative-constitutional-research/)
- [CrossLex: Source-Grounded Cross-Jurisdictional Legal Reasoning](https://arxiv.org/abs/2608.01292) 🔴
- [LegalBench](https://arxiv.org/abs/2308.11462)
- [LLM Agents in Law: Taxonomy, Applications, and Challenges](https://arxiv.org/pdf/2601.06216) 🔴
- [Computational Equivalence Methodology (non-peer-reviewed)](https://www.academia.edu/145499829/) 🔴

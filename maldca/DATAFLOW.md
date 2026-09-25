# MALDCA Dataflow — Agents, State, and Caching

MALDCA (Multi-Agent Legal Document Convergence Analyzer) is a LangGraph pipeline
of 8 nodes that takes two legal documents (a domestic NDRP and the UDRP, or any
two policy documents) and produces a Multi-dimensional Convergence Score (MDCS)
with a human-readable explanation. This document traces exactly how data moves
through the graph, what each agent does to it, and where/why results get cached.

A separate standalone tool — the **IG Coding Agent** — was added later to extend
the framework beyond NDRP/UDRP into general statutory text (e.g. India's DPDP
Act 2023). It does not run inside the LangGraph pipeline; it's covered in its
own section at the end.

---

## 1. The shared state object

Every node in the graph reads from and returns a partial update to one
[`MALDCAState`](core/state.py) `TypedDict`. LangGraph merges each node's
returned dict into the running state — nodes don't mutate state directly, they
return `{"field": value}` and the graph does the merge. This is why every agent
function below is described as "reads X from state, returns Y".

```python
class MALDCAState(TypedDict):
    # Input
    doc1_url, doc2_url, country1, country2

    # Ingestion outputs
    doc1_raw, doc2_raw                # fetched text, pre-translation
    doc1_clean, doc2_clean            # English, cleaned
    doc1_language, doc2_language      # detected ISO code
    doc1_deontic, doc2_deontic        # {SHALL, MAY, MUST_NOT} ratios
    doc1_meta, doc2_meta              # mechanism_type, legal_system, ...

    # Parser outputs (populated by parallel nodes)
    doc1_sections, doc2_sections      # {section_label: text}
    doc1_total_sections, doc2_total_sections

    # Section Mapper output
    section_matches                   # list of aligned/unmatched section pairs

    # Attribute Extractor output
    doc1_attrs, doc2_attrs            # 44 attributes each
    extraction_flags                  # low-confidence / missing extractions

    # Comparison output
    mdcs_result                       # score + 5 dimensions + guard/FPR info

    # Reasoning output
    explanation                       # narrative report

    # Control
    cache_hit
    current_agent: Annotated[str, lambda a, b: b]     # last-write-wins
    errors: Annotated[List[str], operator.add]        # parallel-safe append
```

Two fields use custom reducers because `parse_doc1` and `parse_doc2` write to
state **concurrently**: `current_agent` takes whichever write lands last
(informational only), and `errors` uses `operator.add` so both branches can
append their own error lists without one overwriting the other.

---

## 2. Graph structure

```
orchestrator ──cache_hit──────────────────────────────────► reasoning ─► cache_write ─► END
     │
     ├──error────────────────────────────────────────────────────────────────────────► END
     │
     └──process──► ingestion ──► parse_doc1 ─┐
                                 └► parse_doc2 ┤
                                               ▼
                                       parser_barrier
                                               │
                                       section_mapper
                                               │
                                     attribute_extractor
                                               │
                                          comparison
                                               │
                                          reasoning
                                               │
                                          cache_write
                                               │
                                              END
```

Built and compiled once in [`agents/orchestrator.py`](agents/orchestrator.py)
(`build_graph()`), and reused across a whole batch run via the `get_pipeline()`
singleton (`_graph`, `_cache` module-level globals) — this is what lets
`batch_run.py` run all `N×(N-1)/2` country pairs without rebuilding the graph
or reopening the SQLite connection each time.

Only `parse_doc1`/`parse_doc2` run in parallel; every other edge is sequential.
`parser_barrier` is an explicit fan-in sync node — LangGraph won't execute it
until *both* `parse_doc1 → parser_barrier` and `parse_doc2 → parser_barrier`
edges have fired, so document 2's parse can never race ahead into section
mapping before document 1 is ready.

---

## 3. Agent-by-agent walkthrough

### 3.1 Orchestrator — entry point, cache gate

[`agents/orchestrator.py`](agents/orchestrator.py) → `make_orchestrator_node(cache)`

- **Reads:** `doc1_url`, `doc2_url`, `country1`, `country2`.
- **Does:** looks up `cache.get_pair(doc1_url, doc2_url, MODEL_VERSION)` first —
  a full pair-level cache check keyed by the two URLs (order-independent) plus
  the model version string. If found, the entire pipeline is skipped. If not
  found, validates that all four input fields are present.
- **Writes:** on cache hit → `mdcs_result`, `explanation`, `cache_hit=True`. On
  validation failure → `errors`. Otherwise → `cache_hit=False`.
- **Routing:** `route_from_orchestrator()` sends the state to `reasoning`
  (cache hit — skip straight to re-emitting the cached explanation), `END`
  (input error), or `ingestion` (normal path).

### 3.2 Ingestion Agent — fetch, detect, deontic-extract, translate, enrich

[`agents/ingestion.py`](agents/ingestion.py) → `ingestion_agent`

Runs once per document, sequentially, for both `doc1` and `doc2` inside the
same node call. For each document:

1. **Document-level cache check** (`cache.get_document(url)`) — if this exact
   URL was already ingested in *any* prior pipeline run (including a different
   pair in the same batch), skip straight to step 5 using cached values.
2. **Retrieve** (`DocumentRetriever.fetch`) — local file, PDF (via
   `pdfplumber`), or HTML (via `BeautifulSoup`, strips nav/script/style tags).
3. **Detect language** (`langdetect`, first 3000 chars) — defaults to `"en"`
   if the sample is too short or detection fails.
4. **Extract deontic profile** on the **original, untranslated** text —
   `φ_SHALL, φ_MAY, φ_MUST_NOT` = fraction of sentences containing each modal
   class, via `config.DEONTIC_KEYWORDS` (multilingual: en/pl/nl/tr/ar/ms/it/de/sr).
   This must run before translation because MT models like opus-mt can flatten
   the distinction between "may" and "shall".
5. **Translate to English** if the detected language isn't English —
   Helsinki-NLP `opus-mt-{lang}-en`, loaded lazily and cached **in-process**
   (module-level `_translation_pipelines` dict, not the SQLite cache — this
   dies with the process) in 400-word chunks.
6. **Enrich context** — looks up `mechanism_type` / `legal_system` / `language`
   from the `KNOWN_*` dicts in `config.py` (derived from the Wang et al. corpus
   CSV), with a crude URL-keyword fallback if the country isn't in the dict.
7. **Store in cache** — `cache.set_document(url, raw, clean, lang, deontic, meta)`.
- **Writes:** `doc{1,2}_raw/_clean/_language/_deontic/_meta`, `current_agent`.

### 3.3 Parser Agent — section extraction (parallel doc1/doc2)

[`agents/parser.py`](agents/parser.py) → `parse_doc1_node` / `parse_doc2_node`
→ both delegate to `_run_parser(doc_key, state)` → `LegalDocumentParser`

- **Reads:** `doc{1,2}_clean` (falls back to `_raw` if clean text is missing).
- **Section-level cache check first** — `cache.get_sections(url, PARSER_VERSION)`.
  If the parser logic hasn't changed since this document was last parsed, skip
  parsing entirely.
- **Three-pass extraction** into `config.SECTION_LABELS` (11 canonical UDRP-style
  section types: eligibility, bad faith, legitimate interest, panel structure,
  procedural steps, evidence, remedies, appeals, fees, communication, mechanism type):
  - **Pass 1 — heading regex:** matches numbered/lettered/roman/`§`/`Article`/
    `Section`-style headings, classifies each against ~200 multilingual keyword
    patterns per label (`SECTION_PATTERNS`), captures text until the next heading.
    A TOC-stripping heuristic runs first (removes paragraph blocks where >40%
    of lines end in a page number).
  - **Pass 2 — sliding window:** for any label Pass 1 didn't find, slides an
    8-sentence window (step 3) over the document and scores it against the
    label's keyword patterns; keeps the best window if its score clears 0.15.
  - **Pass 3 — LLM fallback:** for labels still missing, batches related
    labels together (`LLM_BATCHES` — e.g. the three UDRP conjunctive-test
    labels always asked together) and asks `llama3.1:8b`/`qwen3:14b` via
    `core/llm.py` to quote verbatim text for each. A hallucination guard
    (`_text_in_document`) rejects any LLM answer whose 8-word chunks don't
    appear verbatim in the source document. Only fires if Ollama is reachable
    — otherwise the parser degrades gracefully to Pass 1+2 results.
  - **Deduplication:** if a label was matched more than once, keeps the
    longest text (falls back to higher confidence on a tie) — this discards
    TOC-entry false matches in favor of the real section body.
- **Store in cache** — `cache.set_sections(url, PARSER_VERSION, sections)`.
- **Writes:** `doc{1,2}_sections`, `doc{1,2}_total_sections`.

### 3.4 Parser Barrier — fan-in sync, no data transform

[`agents/orchestrator.py`](agents/orchestrator.py) → `parser_barrier_node`

Pure sync/validation point — logs a warning and appends to `errors` if either
document produced zero sections, otherwise passes state through unchanged.

### 3.5 Section Mapper Agent — cross-lingual section alignment

[`agents/section_mapper.py`](agents/section_mapper.py) → `section_mapper_node`
→ `SectionMapper.map()`

The **only** agent in the pipeline that uses cosine similarity — justified
because LaBSE is trained specifically for cross-lingual semantic equivalence,
which is exactly what aligning "§4(b) bad faith" in an English UDRP against
"kwade trouw" in a Dutch policy requires.

- **Reads:** `doc1_sections`, `doc2_sections`.
- **Embedding cache check per document** — `cache.get_embedding(url, "labse_"+PARSER_VERSION)`.
  Since embeddings are keyed by URL (not by pair), a document's section
  embeddings are computed once and reused across every pair it appears in
  during a batch run. On a miss, encodes all section texts (truncated to 1500
  chars each) with `sentence-transformers/LaBSE` (lazy-loaded singleton,
  ~1.8GB, `_labse_model` module global) and writes the result back.
- **Three-pass alignment:**
  - **Pass 1 — direct label match:** for sections sharing the same parser
    label in both docs, computes LaBSE cosine. ≥0.45 → `"direct"`,
    ≥0.35 → `"direct_weak"`, below → left for pass 2.
  - **Pass 2 — cross-label match:** greedy best-match search over the
    remaining unmatched sections in both docs (handles cases like a section
    parser-labeled `procedural_steps` in one doc actually containing
    `eligibility` content). Threshold 0.35.
  - **Pass 3 — structural divergence:** anything still unmatched is recorded
    as `unmatched_a`/`unmatched_b` — a genuine policy-structure difference,
    not a parsing failure.
  - **No-LaBSE fallback:** if `sentence-transformers` fails to load, falls
    back to label-identity-only matching with a flat neutral score of 0.5.
- **Writes:** `section_matches` — a list of `{label_a, label_b, text_a, text_b,
  score, match_type}` dicts, one per aligned or unmatched section.

### 3.6 Attribute Extractor Agent — 44 structured attributes via 5 LLM calls

[`agents/attribute_extractor.py`](agents/attribute_extractor.py) →
`attribute_extractor_node` → `AttributeExtractor.extract()` (called once per doc)

- **Reads:** `section_matches`, `doc{1,2}_clean` (as fallback context).
- **Does:** groups the 44 attributes into 5 clusters (A: functional-equivalence
  core, B: conceptual coverage, C: panel structure, D: remedies, E: process/
  communication), each mapped to specific `CLUSTER_SECTIONS` labels. For each
  cluster, builds a prompt containing the matched section text **plus the full
  cleaned document** as an authoritative fallback (protects against parser
  mislabeling — a known failure mode for UDRP-family docs), and calls
  `client.generate_json()` once per cluster (5 calls per document, 10 per pair).
  Short documents (<600 words, e.g. Dominica's 4-page policy) get an explicit
  anti-hallucination instruction telling the model not to infer standard UDRP
  features that simply aren't present in a short policy.
- **Validates/coerces** every returned value to its declared type (bool /
  int-or-null / str-enum), flagging coercion failures.
- **Post-processing consistency fix:** forces `three_element_conjunctive_test =
  True` whenever the LLM extracted all three sub-conditions as True but missed
  the word "conjunctive" itself.
- **Fallback:** if Ollama is entirely unreachable, degrades to
  `_keyword_heuristics()` — a conservative keyword scan producing mostly
  `False`/`None` — and flags every attribute as `ollama_unavailable`.
- **No dedicated attribute-level cache** — attribute extraction is a function
  of the *pair's* section matches (via the full-doc fallback context), not
  purely of one document in isolation, so it isn't cached at the document
  layer the way ingestion/parsing/embeddings are. The final MDCS result for
  the pair is what gets cached (layer 1, see §4).
- **Writes:** `doc1_attrs`, `doc2_attrs`, `extraction_flags`.

### 3.7 Comparison Agent — MDCS scoring

[`agents/comparison.py`](agents/comparison.py) → `comparison_node` → `compute_mdcs()`

Pure computation, no LLM calls, no caching of its own (it's fast and
deterministic given its inputs).

- **Reads:** `doc1_attrs`, `doc2_attrs`, `doc1_deontic`, `doc2_deontic`,
  `section_matches`, `doc{1,2}_meta`.
- **Does:**
  1. Applies ground-truth **mechanism overrides** from `KNOWN_MECHANISMS`
     (e.g. a document known to be judicial gets `panel_decides=False` forced,
     regardless of what the LLM extracted) — only for attributes that are
     *definitional* consequences of mechanism type.
  2. Scores 5 dimensions, each a weighted average of per-attribute similarity
     functions (`_bool_sim`, `_num_sim`, `_type_sim`):
     - **FE** (0.35) functional equivalence — provider type, three-element test, binding force
     - **PS** (0.25) procedural similarity — deadlines, panel sizes, filing mechanics
     - **OS** (0.20) outcome similarity — remedies, appeals, implementation
     - **CC** (0.10) conceptual coverage — 70% attribute agreement + 30% LaBSE
       section-coverage signal (blends `section_matches` structural coverage)
     - **NF** (0.10) normative force — Euclidean distance between the two
       documents' deontic profile vectors (from ingestion, §3.2)
  3. `MDCS_raw = Σ(weight × dimension_score)`.
  4. **Mechanism Guard:** if the two documents' mechanism types differ
     (administrative vs judicial), multiplies by `(1 − 0.15) = 0.85` — this
     stops a high surface-text similarity from masking a structurally
     different dispute mechanism.
  5. **Wang cosine baseline:** mean LaBSE score across matched section pairs
     — the "old" method this framework is built to improve on.
  6. **FPR** (false positive rate) = `max(0, wang_cosine − mdcs)`; flagged as
     a semantic false positive if ≥0.20 — cases where surface similarity
     overstates actual functional equivalence.
- **Writes:** `mdcs_result` (score, 5 dimensions, guard/FPR/severity, full
  per-attribute `dimension_detail` breakdown).

### 3.8 Reasoning Agent — narrative report

[`agents/reasoning.py`](agents/reasoning.py) → `reasoning_node`

- **Reads:** `mdcs_result`, `doc1_attrs`, `doc2_attrs`, `extraction_flags`.
- **Cache-hit short-circuit:** if `cache_hit=True` and `explanation` is already
  in state (from the orchestrator's cache read), returns immediately.
- **Does:** always builds a deterministic `_template_report()` first (headline
  score/tier, dimension breakdown, mechanism-guard note, FPR note, top-10
  attribute divergences, top convergences, data-quality flag count) — this
  step cannot fail. Then, if Ollama is reachable, asks the LLM
  (`client.generate()`, thinking-mode ON — see §5) to write a 3-paragraph
  academic summary, which is prepended to the template report. If the LLM call
  fails, the template report alone is returned.
- **Writes:** `explanation`.

### 3.9 Cache Write — final persistence

[`agents/orchestrator.py`](agents/orchestrator.py) → `make_cache_write_node(cache)`

Runs after reasoning, before `END`. Skips entirely if this run was already a
cache hit. Otherwise calls `cache.set_pair(...)` — this is the layer-1 write
described in §4.1.

---

## 4. The cache: 4 layers in `data/cache.db` (SQLite)

[`core/cache.py`](core/cache.py) — single `MALDCACache` class, one process-wide
singleton via `get_cache()`. All agents call `get_cache()` rather than holding
their own reference, so every node in every pipeline run shares one SQLite
connection (`check_same_thread=False`).

| Layer | Table | Key | What's cached | Written by | Read by |
|---|---|---|---|---|---|
| 1 | `pair_results` | `sha256(sorted([url1,url2]) + model_version)` | `mdcs_result`, `explanation` | cache_write node | orchestrator |
| 2 | `document_texts` | `sha256(url)` | `raw_text`, `clean_text`, `language`, `deontic`, `meta` | ingestion agent | ingestion agent |
| 3 | `document_sections` | `(sha256(url), parser_version)` | `{label: text}` | parser agent | parser agent |
| 4 | `document_embeddings` | `(sha256(url), model_key)` | pickled `{label: np.ndarray}` | section mapper | section mapper |

**Why 4 layers instead of 1:** layer 1 alone would make every *pair* fast to
re-run, but a batch run over N documents does `N×(N-1)/2` pairs — each document
appears in `N-1` pairs. Without layers 2–4, the UDRP reference document alone
would get re-fetched, re-parsed, and re-embedded on every single comparison.
Layers 2–4 key on the **document URL alone** (not the pair), so the first pair
that touches a document pays the full ingestion/parsing/embedding cost, and
every subsequent pair involving that same document is a cache hit at each of
those three layers — only the LLM-based attribute extraction and MDCS scoring
(pair-dependent, §3.6–3.7) still run per-pair.

**Invalidation is explicit, not TTL-based:**
- Layer 1 keys on `MODEL_VERSION` (`config.py`, currently `"v2.7"`) — bump it
  and every pair result is treated as stale and recomputed, without touching
  layers 2–4.
- Layer 3 keys on `PARSER_VERSION` (`"v1.2"`) — bump it when `SECTION_PATTERNS`
  or the parsing logic changes, and only sections need re-extraction; raw
  text/translation (layer 2) stays valid.
- Layer 4's `model_key` is `f"labse_{PARSER_VERSION}"` — deliberately tied to
  parser version too, since embeddings are computed from parsed section text;
  a parser change invalidates embeddings even though the embedding *model*
  didn't change.
- `_migrate()` runs on every startup: adds the `deontic`/`meta` columns to
  `document_texts` if missing (older DBs), and drops+recreates
  `document_embeddings` if it detects the old `model_name` column instead of
  `model_key` (embeddings are cheap enough to not bother migrating in place).

**What is deliberately *not* cached:** the 44-attribute extraction (§3.6) and
the MDCS computation (§3.7) have no dedicated cache layer — they're pair-
dependent (attribute extraction uses cross-document section-match context) and
relatively cheap (~10 LLM calls + pure arithmetic) compared to translation/
parsing/embedding, so they're recomputed on every non-cache-hit run and only
persisted as part of the final layer-1 pair result.

---

## 5. LLM backend

[`core/llm.py`](core/llm.py) — `OllamaClient`, one process-wide singleton via
`get_llm_client()`. An alternate in-process HF Transformers backend
(`core/llm_hf.py`) exists for hosts where Ollama can't be used, selected via
`config.LLM_BACKEND` / env `MALDCA_LLM_BACKEND`.

- **Model:** `qwen3:14b` primary (`config.OLLAMA_PRIMARY_MODEL`), falls back to
  `llama3.1:8b` if the primary isn't pulled (`verify()` checks `/api/tags`).
- **Two call modes:**
  - `generate()` — free-form text, thinking mode **ON** for Qwen3
    (`think=True`). Used only by the reasoning agent's narrative (§3.8).
  - `generate_json()` — grammar-constrained JSON decoding (`format="json"`),
    temperature 0.0 + fixed seed 42 for reproducibility, thinking mode **OFF**
    for Qwen3 (`think=False`) because Ollama's grammar constraint and Qwen3's
    thinking tokens conflict — the grammar applies before thinking finishes,
    degrading extraction quality. Used by attribute extraction, parser Pass 3,
    and the IG Coding Agent (§6).
  - Both strip `<think>...</think>` blocks from any response before returning
    (`_strip_thinking`) — Qwen3 always emits these when thinking is enabled.
  - `generate_json()` also does defensive cleanup: strips stray markdown code
    fences, regex-extracts the first `{...}`/`[...]` block if there's preamble
    text, and retries once with an explicit "fix this malformed JSON" prompt
    if parsing still fails.
- **Retries:** exponential backoff (2^attempt seconds) on timeout, up to 3
  attempts. `OLLAMA_TIMEOUT = 240s` (generous, to accommodate thinking mode).

---

## 6. IG 2.0 Coding Agent — standalone extension, not in the LangGraph pipeline

[`agents/ig_agent.py`](agents/ig_agent.py) + [`core/ig_grammar.py`](core/ig_grammar.py)
+ [`ig_run.py`](ig_run.py) + [`ig_to_excel.py`](ig_to_excel.py)

Built to extend the framework beyond NDRP/UDRP comparison into general
statutory coding (starting with India's DPDP Act 2023), using Institutional
Grammar 2.0 (Frantz, Siddiki & Rizo 2022). It reuses `core/llm.py`'s
`get_llm_client()` but is **not wired into `MALDCAState` or the LangGraph
graph** — it has its own entry point and its own JSON/Excel outputs, because
its unit of work (a statute subsection) and output shape (institutional-
statement components) don't fit the doc1-vs-doc2 comparison state at all.

- **`core/ig_grammar.py`** — the IG 2.0 rulebook as data: regulative
  (`A/D/I/Bdir/Bind/Cac/Cex/O`) and constitutive (`E/F/P/M/Cac/Cex/O`)
  component definitions with necessary/sufficient flags, deontic taxonomy,
  context subtypes, the Cac-vs-Cex decision heuristic, nesting rules, and
  few-shot examples lifted verbatim from the codebook.
- **`agents/ig_agent.py`**:
  1. `segment_section()` — regex-splits a statute section into top-level
     numbered subsections only (`\(\d+\)` at a sentence start) — deliberately
     leaves lettered/roman sub-clauses attached, since their AND/OR/XOR
     structure is resolved by the LLM (horizontal nesting), not by regex.
  2. `IGCodingAgent.code_chunk()` — one `generate_json()` call per subsection,
     prompt grounded in the full rules block from `ig_grammar.py`. Statement
     type is **not** forced to a binary regulative/constitutive choice — the
     schema also allows `"hybrid"` (both forces present in one statement) and
     `"non_institutional"` (no deontic/modal, nothing regulated or constituted)
     so the model isn't pushed to manufacture a deontic operator that isn't
     there. Every atomic statement also gets a `"reasoning"` field — 2-5
     sentences explaining the type choice, the Cac/Cex boundary, and any
     non-obvious component assignment — so the coding is auditable rather than
     an opaque JSON blob.
  3. `_validate()` — checks IG 2.0's necessary-component rule per statement
     type (regulative needs A+D+I; constitutive needs E+F; hybrid needs either
     side's necessary set; non_institutional needs nothing) via
     `missing_necessary_components()` in `ig_grammar.py`.
  4. `render_report()` — markdown coding sheet per section.
- **`ig_run.py`** — CLI entry (`--file`/--text`, `--label`), writes
  `results/ig_coding_{label}.json` and `.md`.
- **`ig_to_excel.py`** — flattens one or more `code_section()` JSON outputs
  into a single spreadsheet: one row per atomic statement, every IG component
  as its own column, plus notation/reasoning/cross-references/nesting, and a
  `Legend` sheet documenting the symbol set and the two escape-hatch types.
- **No caching layer** — each run is cheap enough (single-digit LLM calls per
  section) that it doesn't need one; re-running is the normal workflow when
  iterating on prompt rules.

---

## 7. Batch runner

[`batch_run.py`](batch_run.py) drives every `N×(N-1)/2` combination of
documents in `PDF_COUNTRY_MAP` through the *same* compiled graph and cache
singleton (`get_pipeline()`), writing `results/mdcs_matrix.csv`,
`dimensions_all.csv`, `pair_results.json`, and `summary.txt`. Because layers
2–4 of the cache key on document URL rather than pair, the marginal cost of
each additional pair after the first `N-1` (which each touch one new document)
is just: attribute extraction (10 LLM calls) + MDCS arithmetic — ingestion,
parsing, and embedding are all cache hits. `--force` bypasses layer-1 lookups
to force full recomputation; it does not clear layers 2–4, so document-level
work still isn't repeated.

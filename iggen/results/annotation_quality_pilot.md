# IG annotation quality — pilot (13 provisions, Claude-adjudicated)

13 provisions · 15 gold statements vs 14 predicted · 13 aligned.

**Statement segmentation** (did the coder find the right statements at all?): P 0.93 · R 0.87 · **F1 0.90**.
**Statement-type accuracy** (on aligned pairs): **100.0%**.

Partial match = token-F1 ≥ 0.5 or containment. Deontic is matched on normalized force (`shall` ≡ `must`; `shall not` distinct), not surface string.

| Component | P (exact) | R (exact) | F1 (exact) | P (partial) | R (partial) | F1 (partial) | agreed absent |
|---|---|---|---|---|---|---|---|
| A — Attributes (actor) | 0.75 | 0.90 | **0.82** | 0.75 | 0.90 | **0.82** | 0 |
| D — Deontic | 0.92 | 0.92 | **0.92** | 0.92 | 0.92 | **0.92** | 0 |
| I — Aim (action) | 0.33 | 0.31 | **0.32** | 0.58 | 0.54 | **0.56** | 0 |
| Bdir — Direct Object | 0.57 | 0.33 | **0.42** | 0.71 | 0.42 | **0.53** | 1 |
| Bind — Indirect Object | 0.00 | 0.00 | **0.00** | 0.33 | 0.50 | **0.40** | 9 |
| Cac — Activation Condition | 1.00 | 0.78 | **0.88** | 1.00 | 0.78 | **0.88** | 5 |
| Cex — Execution Constraint | 1.00 | 0.18 | **0.31** | 1.00 | 0.18 | **0.31** | 2 |
| O — Or else (consequence) | 0.00 | 0.00 | **0.00** | 0.00 | 0.00 | **0.00** | 11 |

# Leave-one-document-out induction

Every fold removes one jurisdiction, induces and merges dimensions on the remaining 26, then projects all documents onto that schema and scores only the pairs involving the held-out document. **The held-out jurisdiction is never seen during induction or merging.**

The document, not the statement, is the unit of generalization: a statement-level split would leak a jurisdiction's drafting conventions and function distribution across the boundary.

| Configuration | mean dims | LODO AUC | Δsep | LODO conformity AUC |
|---|---|---|---|---|
| `I+Bdir` d=0.45 (no merge) | 155.7 | **0.799** | +0.060 | 0.850 |
| `I+Bdir` d=0.3 → merge 35 | 35.0 | **0.797** | +0.120 | 0.960 |
| `I+Bdir` d=0.35 → merge 45 | 45.0 | **0.783** | +0.099 | 0.930 |

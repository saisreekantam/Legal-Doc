# Structural Sensitivity Ratio

`SSR = mean Δcos(meaning-inverting edits) / mean Δcos(meaning-preserving edits)`

**The controlled contrast** holds edit magnitude constant: both families change exactly one word on the deontic operator — `shall→must` preserves the obligation, `shall→may` turns it into a permission. An encoder that represents deontic force must move further for the second.

SSR ≫ 1 tracks legal meaning · SSR ≈ 1 blind to it · SSR < 1 **anti-aligned**: moves further for edits that change nothing.

| Model | SSR (controlled) | 95% CI | SSR (all edits) | 95% CI | n |
|---|---|---|---|---|---|
| `LaBSE` | **1.58** | [1.41, 1.78] | 0.31 | [0.29, 0.33] | 4505 |

## Mean cosine distance by edit type

| Edit type | family | LaBSE |
|---|---|---|
| `deontic_preserving` | preserving | 0.0057 (n=823) |
| `deontic_inverting` | inverting | 0.0091 (n=825) |
| `negation` | inverting | 0.0181 (n=823) |
| `actor_swap` | inverting | 0.0018 (n=143) |
| `connective_flip` | inverting | 0.0048 (n=39) |
| `filler_insert` | preserving | 0.0557 (n=1818) |
| `condition_reorder` | preserving | 0.0377 (n=34) |

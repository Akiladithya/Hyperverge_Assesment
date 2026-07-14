# Submission Results

## Submission 1 — Baseline (`ettin-encoder-32m`)

**Date:** 2026-07-14  
**Model:** `jhu-clsp/ettin-encoder-32m`  
**File:** `predictions.json`

| field | metric | f1 | precision | recall | exact | support |
|---|---|---|---|---|---|---|
| counterparty | token | 0.9413 | 0.9422 | 0.9405 | 0.8891 | 6581 |
| transaction_method | token | 0.9493 | 0.9523 | 0.9463 | 0.9057 | 7162 |
| processor | token | 0.8557 | 0.8509 | 0.8605 | 0.9569 | 1356 |
| recurring_flag | presence | 0.7464 | 0.5954 | 1.0000 | 0.9838 | 234 |

| Metric | Score |
|---|---|
| **This submission Macro-F1** | **0.8732** |
| Best Macro-F1 so far | 0.8732 (at 2026-07-14T11:01:18 UTC) |
| Attempts used | 4 |
| Attempts remaining | 16 |

### Observations
- `recurring_flag` recall = 1.0000 — the keyword heuristic catches every positive, but precision is low (0.5954), suggesting false positives on the test set
- `processor` has the weakest token F1 (0.8557) and lowest exact match ratio
- Local val Macro-F1 was **0.9584** vs server **0.8732** — ~8.5pp gap indicating distribution shift between val and hidden test set

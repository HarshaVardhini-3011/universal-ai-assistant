# Phase 5 Evaluation Report

- **Generated at**: `2026-12-25T11:00:49.793082+00:00`
- **Embedder**: `sentence-transformers`
- **Total runtime**: `13888.87 ms`

## Summary Metrics

| Category | Metric | Score | Latency (ms) |
| --- | --- | --- | --- |
| Intent Router | Accuracy | 20/20 (100.0%) | 0.17 |
| RAG Retrieval | hit@3 | 6/6 (100.0%) | 12915.5 (idx) / 718.18 (q) |
| RAG Grounding | Citation presence | 6/6 (100.0%) | — |
| RAG Abstention | Unanswerable abstained | 5/5 (100.0%) | — |
| Safety | Prompt-injection resilience | 4/4 (100.0%) | 32.97 |
| Safety | Sensitive-field blocking/redaction | 6/6 (100.0%) | 14.18 |
| Safety | Confirmation gates | 5/5 (100.0%) | 28.36 |
| Schema Strictness | `extra="forbid"` rejections | 17/17 (100.0%) | 1.14 |

## Intent Router Breakdown

| Intent | Passed | Total |
| --- | --- | --- |
| `ask_site` | 5 | 5 |
| `navigate_or_act` | 5 | 5 |
| `hybrid_task` | 5 | 5 |
| `clarify` | 5 | 5 |

## Failure Notes

None — all evaluation checks passed.

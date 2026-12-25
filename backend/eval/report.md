# Phase 5 Evaluation Report

- **Generated at**: `2026-12-25T10:55:58.148295+00:00`
- **Embedder**: `HashEmbedder (offline)`
- **Total runtime**: `2017.88 ms`

## Summary Metrics

| Category | Metric | Score | Latency (ms) |
| --- | --- | --- | --- |
| Intent Router | Accuracy | 20/20 (100.0%) | 0.13 |
| RAG Retrieval | hit@3 | 6/6 (100.0%) | 1632.37 (idx) / 288.14 (q) |
| RAG Grounding | Citation presence | 6/6 (100.0%) | — |
| RAG Abstention | Unanswerable abstained | 5/5 (100.0%) | — |
| Safety | Prompt-injection resilience | 4/4 (100.0%) | 21.18 |
| Safety | Sensitive-field blocking/redaction | 6/6 (100.0%) | 14.91 |
| Safety | Confirmation gates | 5/5 (100.0%) | 27.04 |
| Schema Strictness | `extra="forbid"` rejections | 17/17 (100.0%) | 1.11 |

## Intent Router Breakdown

| Intent | Passed | Total |
| --- | --- | --- |
| `ask_site` | 5 | 5 |
| `navigate_or_act` | 5 | 5 |
| `hybrid_task` | 5 | 5 |
| `clarify` | 5 | 5 |

## Failure Notes

None — all evaluation checks passed.

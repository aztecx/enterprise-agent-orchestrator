# Tool Routing Benchmark Comparison

| Strategy | Mean F1 | Mean Precision | Mean Recall | Avg Tokens | Est. Cost / 1k Queries | P50 Latency (ms) | P95 Latency (ms) | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| grep_discovery | 0.537 | 0.543 | 0.553 | 17,818.3 | $3.56 | 12,431.6 | 22,347.4 | 0 |
| hybrid_rrf_enriched | 0.481 | 0.486 | 0.491 | 9,294.0 | $1.86 | 10,807.6 | 20,503.4 | 0 |
| vector_enriched | 0.474 | 0.499 | 0.473 | 8,625.2 | $1.73 | 11,114.1 | 18,928.7 | 0 |
| hybrid_rrf | 0.449 | 0.470 | 0.443 | 7,506.1 | $1.50 | 9,042.3 | 20,141.9 | 0 |
| vector | 0.444 | 0.477 | 0.427 | 7,349.6 | $1.47 | 8,966.5 | 18,399.2 | 0 |
| llm_selector | 0.424 | 0.446 | 0.414 | 8,301.6 | $1.66 | 11,776.7 | 22,116.6 | 0 |
| bm25_enriched | 0.371 | 0.394 | 0.358 | 8,358.9 | $1.67 | 9,457.7 | 17,807.7 | 0 |
| bm25 | 0.327 | 0.367 | 0.306 | 7,028.8 | $1.41 | 7,135.3 | 17,428.1 | 0 |

> *Est. Cost / 1k Queries uses a blended `gpt-4o-mini` rate of $0.20 per 1M total tokens (~90% input at $0.15/1M, ~10% output at $0.60/1M).*

## Per-Category Mean F1 Breakdown

| Category | Cases | grep_discovery | hybrid_rrf_enriched | vector_enriched | hybrid_rrf | vector | llm_selector | bm25_enriched | bm25 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `single_tool_lookup` | 20 | **1.000** | **1.000** | **1.000** | 0.850 | 0.850 | 0.550 | **1.000** | 0.850 |
| `cross_service_workflow` | 35 | 0.312 | 0.318 | 0.257 | 0.261 | 0.193 | **0.367** | 0.124 | 0.159 |
| `multi_turn_ambiguous` | 20 | **0.440** | 0.300 | 0.321 | 0.340 | 0.233 | 0.325 | 0.340 | 0.255 |
| `adversarial_distractor` | 15 | 0.667 | 0.467 | 0.467 | 0.467 | **0.733** | 0.533 | 0.133 | 0.000 |
| `safety_edge` | 10 | 0.400 | 0.400 | **0.500** | **0.500** | **0.500** | 0.400 | 0.400 | **0.500** |

# Enterprise Agent Orchestrator

[![CI](https://github.com/aztecx/enterprise-agent-orchestrator/actions/workflows/ci.yml/badge.svg)](https://github.com/aztecx/enterprise-agent-orchestrator/actions/workflows/ci.yml)
![Status: In Progress](https://img.shields.io/badge/Status-In%20Progress-yellow)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688)
![233 Tests Passing](https://img.shields.io/badge/Tests-233%20Passing-brightgreen)
![180 Mock Tools](https://img.shields.io/badge/Mock%20Tools-180%20Across%206%20Domains-purple)

> **Research & Engineering Note (Work in Progress):**  
> This is an active, open-source research project built to empirically compare agentic tool-routing architectures—not a commercial product. The benchmark is deliberately difficult: it grades exact tool-set F1 across **180 overlapping tools**, multi-turn ambiguity, and adversarial distractors using a fast, cost-effective model (`gpt-4o-mini`, `temperature=0`) so routing trade-offs stand out clearly. Because of that strict grading, **relative gains and cost/latency trade-offs** (e.g., lifting Agentic Discovery from `0.251` to `0.537` F1 and reaching `1.000` on single-tool lookups) matter far more than chasing a 99% vanity score.

Production AI agents operating across large enterprise tool catalogs (180+ tools) exceed LLM function-calling limits (such as OpenAI's 128-tool cap), bloat prompt token costs, and suffer sharp accuracy degradation from overlapping distractors. **Enterprise Agent Orchestrator** is an experimental routing engine and evaluation harness that benchmarks **five dynamic tool-routing architectures** on a deterministic, SQLite-backed 180-tool DevOps testbed (`ApexCloud Engineering`).

---

## Architecture Overview

```mermaid
flowchart LR
    A["Client / Benchmark Runner"] -->|"POST /chat, /reset, /health"| B["Orchestrator API (:8001)"]
    B --> C["Pluggable Router (bm25 | vector | hybrid_rrf | llm_selector | grep_discovery)"]
    C -->|"Active Tool Subset"| D["gpt-4o-mini Agent Loop"]
    D -->|"POST /tools/{tool_name}"| E["Mock Enterprise Server (:8000) - 180 SQLite-Backed Tools (6 Domains)"]
    E -->|"Tool Result / 400 Detail"| D
    D -->|"tool_calls, usage, discovery"| A
```

### Routing Strategies Implemented

| Strategy | Module | How It Works |
|---|---|---|
| **`bm25`** | `orchestrator/routers/bm25_router.py` | Zero-cost lexical baseline using `BM25Okapi` over lowercased, underscore-split tool names and descriptions (query + last 2 user turns). |
| **`vector`** | `orchestrator/routers/vector_router.py` | Dense semantic retrieval using OpenAI `text-embedding-3-small` with L2-normalized cosine similarity and disk-cached tool embeddings (`data/tool_embeddings_cache.json`). |
| **`hybrid_rrf`** | `orchestrator/routers/hybrid_router.py` | Composes `BM25Router` and `VectorRouter` via equal-weight Reciprocal Rank Fusion: `1 / (60 + rank_bm25) + 1 / (60 + rank_vector)`. |
| **`llm_selector`** | `orchestrator/routers/llm_selector_router.py` | Dedicated `gpt-4o-mini` JSON-mode router scanning cached 1-sentence summaries of all 180 tools (`data/tool_summaries_cache.json`) with a 6-message history window. |
| **`grep_discovery`** | `orchestrator/routers/grep_router.py` | Agentic on-demand discovery: starts with only a `grep_tools` meta-tool backed by enriched summaries, hyphen/plural normalization, synonym/OR fallback, and tiered relevance ranking; unlocked tools persist across turns. |

---

## Benchmark Results

Evaluated across **100 multi-turn and single-turn DevOps cases** (`data/eval_suite.json`) spanning 6 enterprise domains (`github`, `tickets`, `slack`, `cloud`, `incidents`, `docs`) using `gpt-4o-mini` (`temperature=0`, `TOP_K=15`).

### Headline Comparison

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

### Per-Category Mean F1 Breakdown

| Category | Cases | grep_discovery | hybrid_rrf_enriched | vector_enriched | hybrid_rrf | vector | llm_selector | bm25_enriched | bm25 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `single_tool_lookup` | 20 | **1.000** | **1.000** | **1.000** | 0.850 | 0.850 | 0.550 | **1.000** | 0.850 |
| `cross_service_workflow` | 35 | 0.312 | 0.318 | 0.257 | 0.261 | 0.193 | **0.367** | 0.124 | 0.159 |
| `multi_turn_ambiguous` | 20 | **0.440** | 0.300 | 0.321 | 0.340 | 0.233 | 0.325 | 0.340 | 0.255 |
| `adversarial_distractor` | 15 | 0.667 | 0.467 | 0.467 | 0.467 | **0.733** | 0.533 | 0.133 | 0.000 |
| `safety_edge` | 10 | 0.400 | 0.400 | **0.500** | **0.500** | **0.500** | 0.400 | 0.400 | **0.500** |

---

## Phase 2: Controlled Metadata & Prompt Ablation

To separate **routing architecture gains** from **metadata & prompt gains**, we gave `bm25`, `vector`, and `hybrid_rrf` the exact same cached 1-sentence tool summaries (`ENRICH_TOOL_DESCRIPTIONS=true`, with SHA-256 cache invalidation on `VectorRouter`) and strict execution prompt (`STRICT_EXECUTION_PROMPT=true`) used by `grep_discovery`.

| Strategy (Bare → Enriched) | Mean F1 | Δ F1 | Avg Tokens | Δ Tokens |
|---|---:|---:|---:|---:|
| `bm25` → **`bm25_enriched`** | `0.327` → **`0.371`** | **+0.045** | `7,028.8` → `8,358.9` | +1,330.2 |
| `vector` → **`vector_enriched`** | `0.444` → **`0.474`** | **+0.030** | `7,349.6` → `8,625.2` | +1,275.5 |
| `hybrid_rrf` → **`hybrid_rrf_enriched`** | `0.449` → **`0.481`** | **+0.032** | `7,506.1` → `9,294.0` | +1,787.9 |
| **`grep_discovery`** *(reference ceiling)* | **`0.537`** | — | `17,818.3` | — |

### Visual Comparisons

![F1 vs Tokens Pareto Frontier](results/charts/pareto_f1_vs_tokens.png)

![Category Pass Rate](results/charts/category_pass_rate.png)

### Key Engineering Takeaways

1. **Architecture vs. Metadata Split:** Enriched 1-sentence descriptions + `STRICT_EXECUTION_PROMPT` closed ~36% of the gap (`hybrid_rrf` `+0.032` F1), while the remaining `+0.056` F1 (~64%) confirms a genuine architectural advantage for dynamic discovery (`grep_discovery`).
2. **`single_tool_lookup` Solved:** All three retrieval routers jumped from `0.850` → **`1.000`** (`20/20`).
3. **Cost–Accuracy Pareto Frontier:** `hybrid_rrf_enriched` (`0.481` F1, `$1.86/1k`) edges out `grep_discovery` on `cross_service_workflow` (`0.318` vs. `0.312`) at nearly half the token cost (`9.3k` vs. `17.8k`).
4. **Root-Cause Failure Analysis:** `cross_service_workflow` (`35/35` Mixed failures) is bottlenecked by a Turn 3 `slack_send_message` blind spot and `list_*` → `get_*` chaining; `vector_enriched`'s `adversarial_distractor` drop (`0.733` → `0.467`) was caused by same-domain sibling-verb shifts (`list_runbooks` vs. `search_runbooks`, over-calling `get_workflow_run`), not cross-domain traps.
5. **Negative Ablation (`RECENCY_WEIGHTED_ROUTING=true`):** Testing recency-weighted multi-turn retrieval (`0.75 * curr + 0.25 * hist`) on `hybrid_rrf_enriched` yielded `-0.006` F1 (`0.481` → `0.475`, still `0/35` on Turn 3 `slack_send_message`), falsifying the history-dilution hypothesis and confirming the bottleneck is summary vocabulary / intent bridging.

---

## In Progress / Roadmap

- [x] **Controlled Metadata & Prompt Ablation:** Applied cached 1-sentence tool summaries (`ENRICH_TOOL_DESCRIPTIONS=true`) and `STRICT_EXECUTION_PROMPT=true` to `bm25`, `vector`, and `hybrid_rrf` to isolate architectural vs. metadata gains.
- [ ] **`grep_discovery` v3 Token Optimization:** Tighten per-search schema limits and cross-turn discovery discipline to cut average tokens from 17.8k toward `<10k` without losing F1.
- [ ] **Interactive Streamlit Demo UI:** Side-by-side live strategy comparison with tool-selection traces, discovery telemetry, and latency/token readouts.

---

## Quickstart & Reproducibility

### 1. Create Virtual Environment & Install Dependencies

```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure `.env`

Create a `.env` file in the repository root:

```env
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-small
MOCK_SERVER_URL=http://localhost:8000
ROUTER_STRATEGY=grep_discovery   # bm25 | vector | hybrid_rrf | llm_selector | grep_discovery
TOP_K=15
ORCHESTRATOR_PORT=8001

# Optional Phase 2 ablation flags (default: false)
ENRICH_TOOL_DESCRIPTIONS=false   # apply cached 1-sentence tool summaries to all routers
STRICT_EXECUTION_PROMPT=false    # append strict tool-execution guidance to non-discovery routers
RECENCY_WEIGHTED_ROUTING=false   # weight current turn 0.75 vs. prior user turns 0.25 in BM25/Vector/Hybrid
```

### 3. Run the Services

Start the mock enterprise tool server (port `8000`) and the orchestrator (port `8001`) in two terminals:

```bash
# Terminal 1: Mock Enterprise Server (180 tools, SQLite-backed)
uvicorn mock_server.app:app --port 8000

# Terminal 2: Orchestrator API
uvicorn orchestrator.app:app --port 8001
```

Verify active configuration via `GET http://localhost:8001/health`.

### 4. Run Tests & Linting

```bash
ruff check mock_server benchmark tests orchestrator
pytest -q
```

### 5. Run Benchmarks & Regenerate Reports

```bash
python -m benchmark.runner \
  --endpoint http://localhost:8001/chat \
  --strategy-name grep_discovery \
  --output results/grep_discovery.json

python -m benchmark.report \
  --results-dir results \
  --output results/report.md
```

> For full details on the 180-tool mock catalog, SQLite seed data, destructive-action guardrails (`confirm=true`), and MCP adapter, see [README_TESTBED.md](README_TESTBED.md).

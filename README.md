# Enterprise Agent Orchestrator

![Status: In Progress](https://img.shields.io/badge/Status-In%20Progress-yellow)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688)
![226 Tests Passing](https://img.shields.io/badge/Tests-226%20Passing-brightgreen)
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

## Benchmark Results (v1)

Evaluated across **100 multi-turn and single-turn DevOps cases** (`data/eval_suite.json`) spanning 6 enterprise domains (`github`, `tickets`, `slack`, `cloud`, `incidents`, `docs`) using `gpt-4o-mini` (`temperature=0`, `TOP_K=15`). 

### Headline Comparison

| Strategy | Mean F1 | Mean Precision | Mean Recall | Avg Tokens | Est. Cost / 1k Queries | P50 Latency (ms) | P95 Latency (ms) | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| grep_discovery | 0.537 | 0.543 | 0.553 | 17,818.3 | $3.56 | 12,431.6 | 22,347.4 | 0 |
| hybrid_rrf | 0.449 | 0.470 | 0.443 | 7,506.1 | $1.50 | 9,042.3 | 20,141.9 | 0 |
| vector | 0.444 | 0.477 | 0.427 | 7,349.6 | $1.47 | 8,966.5 | 18,399.2 | 0 |
| llm_selector | 0.424 | 0.446 | 0.414 | 8,301.6 | $1.66 | 11,776.7 | 22,116.6 | 0 |
| bm25 | 0.327 | 0.367 | 0.306 | 7,028.8 | $1.41 | 7,135.3 | 17,428.1 | 0 |

> *Est. Cost / 1k Queries uses a blended `gpt-4o-mini` rate of $0.20 per 1M total tokens (~90% input at $0.15/1M, ~10% output at $0.60/1M).*

### Per-Category Mean F1 Breakdown

| Category | Cases | grep_discovery | hybrid_rrf | vector | llm_selector | bm25 |
|---|---:|---:|---:|---:|---:|---:|
| `single_tool_lookup` | 20 | **1.000** | 0.850 | 0.850 | 0.550 | 0.850 |
| `cross_service_workflow` | 35 | 0.312 | 0.261 | 0.193 | **0.367** | 0.159 |
| `multi_turn_ambiguous` | 20 | **0.440** | 0.340 | 0.233 | 0.325 | 0.255 |
| `adversarial_distractor` | 15 | 0.667 | 0.467 | **0.733** | 0.533 | 0.000 |
| `safety_edge` | 10 | 0.400 | **0.500** | **0.500** | 0.400 | **0.500** |

### Visual Comparisons

![F1 vs Tokens Pareto Frontier](results/charts/pareto_f1_vs_tokens.png)

![Category Pass Rate](results/charts/category_pass_rate.png)

---

## Key Empirical Findings

- **No single router dominates every task:** `grep_discovery` wins `single_tool_lookup` (**1.000**) and `multi_turn_ambiguous` (**0.440**), `llm_selector` leads `cross_service_workflow` (**0.367**), and `vector` leads `adversarial_distractor` (**0.733**).
- **Iterative diagnosis beats blind benchmarking:** Upgrading `grep_discovery` from raw regex (`0.251` F1, ~28% zero-result searches) to enriched summaries + normalized token/synonym ranking + anti-premature-termination prompting more than doubled F1 to **0.537** (`0/122` zero-result searches), at the trade-off of higher multi-turn token volume (`$3.56` vs. `$1.47` per 1k queries).
- **Why equal-weight `hybrid_rrf` barely beat `vector` (`0.449` vs. `0.444`):** Giving BM25 an equal 50% vote recovered multi-step recall (`cross_service_workflow`: `0.193` → `0.261`, `multi_turn_ambiguous`: `0.233` → `0.340`), but re-introduced lexical negation traps on `adversarial_distractor` (`0.733` → `0.467`).
- **Cost/latency trade-off:** `vector` currently offers the strongest latency-and-cost baseline (`$1.47`/1k queries, `18.4s` P95) prior to controlled metadata ablations.

---

## In Progress / Roadmap

> **Scientific Caveat:** In v1, `grep_discovery` v2 benefited from both cached 1-sentence tool summaries and stricter execution instructions, whereas `bm25`, `vector`, and `hybrid_rrf` ran on the raw 2–4 word mock tool descriptions. Upcoming ablations will control for metadata and prompting equally across all strategies.

- [ ] **Controlled Metadata & Prompt Ablation (Next):** Apply the same enriched 1-sentence tool summaries and execution prompt used by `grep_discovery` v2 to `bm25`, `vector`, and `hybrid_rrf` to isolate routing architecture gains from metadata gains.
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

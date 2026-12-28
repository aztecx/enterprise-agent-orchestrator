# ApexCloud Engineering DevOps Tool Routing Testbed v2

A self-contained FastAPI/SQLite benchmark platform with exactly 180 OpenAI-compatible tools across GitHub, tickets, Slack, cloud, incidents, and docs. It includes five linked production scenarios, 100 evaluation conversations, an optional MCP adapter, benchmark runner/reporting, request logging, metrics, Docker, and CI.

## Run locally
```bash
pip install -r requirements.txt
uvicorn mock_server.app:app --reload
pytest -q
```

## Endpoints
`GET /tools`, `POST /tools/{tool_name}`, `POST /reset`, `GET /state`, and `GET /metrics`. Destructive actions require `confirm=true`.

## MCP
`python -m mock_server.mcp_server` runs the MCP stdio adapter. With an MCP SDK version supporting Streamable HTTP, use its deployment command with the same module; the adapter shares the SQLite database and registry.

## Benchmarking
```bash
python -m benchmark.runner --endpoint http://localhost:8000/chat --strategy-name my_router --output results/my_router.json
python -m benchmark.report --results-dir results --output results/report.md
```
The runner resets before every case, records tool precision/recall/F1, state assertion status, p50/p95 latency, call count, and returned token usage.

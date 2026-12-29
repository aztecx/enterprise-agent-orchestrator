"""FastAPI service exposing /chat, /reset, and /health on port 8001."""
import logging
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from orchestrator.agent import AgentOrchestrator
from orchestrator.config import Settings, load_settings
from orchestrator.routers import create_router
from orchestrator.schema_utils import enrich_tool_descriptions, fetch_tools

logger = logging.getLogger("orchestrator.app")


class ChatRequest(BaseModel):
    """Request payload matching benchmark/runner.py."""

    messages: list[str]


def _load_tools_safe(settings: Settings, http_client: httpx.Client) -> list[dict[str, Any]]:
    try:
        tools = fetch_tools(settings.mock_server_url, http_client=http_client)
    except httpx.HTTPError as exc:
        logger.warning("Could not fetch tools from %s: %s", settings.mock_server_url, exc)
        return []
    if settings.enrich_tool_descriptions:
        tools = enrich_tool_descriptions(tools)
    return tools


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = load_settings()
    http_client = httpx.Client(timeout=15.0)
    tools = _load_tools_safe(settings, http_client)
    router = create_router(settings.router_strategy, tools, settings=settings)
    agent = AgentOrchestrator(router=router, settings=settings, http_client=http_client)

    app.state.settings = settings
    app.state.http_client = http_client
    app.state.tools = tools
    app.state.router = router
    app.state.agent = agent
    try:
        yield
    finally:
        http_client.close()


app = FastAPI(title="Enterprise Agent Orchestrator", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, Any]:
    settings: Settings = app.state.settings
    return {
        "status": "ok",
        "strategy": settings.router_strategy,
        "model": settings.openai_model,
        "tool_count": len(app.state.tools),
        "enrich_tool_descriptions": settings.enrich_tool_descriptions,
        "strict_execution_prompt": settings.strict_execution_prompt,
        "recency_weighted_routing": settings.recency_weighted_routing,
    }


@app.post("/reset")
def reset() -> dict[str, Any]:
    settings: Settings = app.state.settings
    http_client: httpx.Client = app.state.http_client
    try:
        resp = http_client.post(f"{settings.mock_server_url}/reset", json={}, timeout=15.0)
        resp.raise_for_status()
        return resp.json()
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Failed to reset mock_server: {exc}") from exc


@app.post("/chat")
def chat(request: ChatRequest) -> dict[str, Any]:
    settings: Settings = app.state.settings
    http_client: httpx.Client = app.state.http_client

    # Lazy-load tools if mock_server came up after the orchestrator booted.
    if not app.state.tools:
        tools = _load_tools_safe(settings, http_client)
        if tools:
            app.state.tools = tools
            app.state.router = create_router(settings.router_strategy, tools, settings=settings)
            app.state.agent.router = app.state.router

    agent: AgentOrchestrator = app.state.agent
    return agent.run(request.messages)


if __name__ == "__main__":
    import uvicorn

    cfg = load_settings()
    uvicorn.run("orchestrator.app:app", host="0.0.0.0", port=cfg.port)

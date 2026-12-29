"""Tool routing strategies and router factory."""
import logging
from typing import Any

from orchestrator.config import Settings
from orchestrator.routers.base import BaseRouter, PassthroughRouter
from orchestrator.routers.bm25_router import BM25Router
from orchestrator.routers.grep_router import GrepDiscoveryRouter
from orchestrator.routers.hybrid_router import HybridRRFRouter
from orchestrator.routers.llm_selector_router import LLMSelectorRouter
from orchestrator.routers.vector_router import VectorRouter

logger = logging.getLogger("orchestrator.routers")


def create_router(
    strategy: str,
    tools: list[dict[str, Any]],
    settings: Settings | None = None,
    **kwargs: Any,
) -> BaseRouter:
    """Instantiate a router by strategy name."""
    normalized = (strategy or "passthrough").strip().lower()
    if normalized == "bm25":
        router_kwargs = dict(kwargs)
        if settings is not None:
            router_kwargs.setdefault("recency_weighted", settings.recency_weighted_routing)
        return BM25Router(tools, **router_kwargs)
    if normalized == "vector":
        router_kwargs = dict(kwargs)
        if settings is not None:
            router_kwargs.setdefault("model", settings.embedding_model)
            router_kwargs.setdefault("api_key", settings.openai_api_key)
            router_kwargs.setdefault("recency_weighted", settings.recency_weighted_routing)
        return VectorRouter(tools, **router_kwargs)
    if normalized == "hybrid_rrf":
        router_kwargs = dict(kwargs)
        if settings is not None:
            router_kwargs.setdefault("model", settings.embedding_model)
            router_kwargs.setdefault("api_key", settings.openai_api_key)
            router_kwargs.setdefault("recency_weighted", settings.recency_weighted_routing)
        return HybridRRFRouter(tools, **router_kwargs)
    if normalized == "llm_selector":
        router_kwargs = dict(kwargs)
        if settings is not None:
            router_kwargs.setdefault("model", settings.openai_model)
            router_kwargs.setdefault("api_key", settings.openai_api_key)
        return LLMSelectorRouter(tools, **router_kwargs)
    if normalized == "grep_discovery":
        return GrepDiscoveryRouter(tools)
    if normalized == "passthrough":
        return PassthroughRouter(tools)
    logger.warning("Unknown ROUTER_STRATEGY=%r; falling back to PassthroughRouter", strategy)
    return PassthroughRouter(tools)


__all__ = [
    "BM25Router",
    "BaseRouter",
    "GrepDiscoveryRouter",
    "HybridRRFRouter",
    "LLMSelectorRouter",
    "PassthroughRouter",
    "VectorRouter",
    "create_router",
]

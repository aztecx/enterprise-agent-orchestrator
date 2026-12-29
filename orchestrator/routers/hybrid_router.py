"""Hybrid Reciprocal Rank Fusion (BM25 + Dense Vector) tool routing strategy."""
from typing import Any

from orchestrator.routers.base import BaseRouter
from orchestrator.routers.bm25_router import BM25Router
from orchestrator.routers.vector_router import VectorRouter


class HybridRRFRouter(BaseRouter):
    """Combines BM25Router and VectorRouter rankings using Reciprocal Rank Fusion."""

    def __init__(
        self,
        tools: list[dict[str, Any]],
        bm25_router: BM25Router | None = None,
        vector_router: VectorRouter | None = None,
        rrf_k: int = 60,
        recency_weighted: bool = False,
        **vector_kwargs: Any,
    ) -> None:
        super().__init__(tools)
        self.recency_weighted = recency_weighted
        self.bm25_router = bm25_router or BM25Router(
            tools, recency_weighted=recency_weighted
        )
        self.vector_router = vector_router or VectorRouter(
            tools, recency_weighted=recency_weighted, **vector_kwargs
        )
        self.rrf_k = rrf_k

    def select_tools(
        self,
        query: str,
        history: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        if top_k <= 0 or not self.tools:
            return []

        n_tools = len(self.tools)
        bm25_ranked = self.bm25_router.select_tools(query, history, top_k=n_tools)
        vector_ranked = self.vector_router.select_tools(query, history, top_k=n_tools)

        bm25_ranks = {
            tool["function"]["name"]: rank
            for rank, tool in enumerate(bm25_ranked, start=1)
        }
        vector_ranks = {
            tool["function"]["name"]: rank
            for rank, tool in enumerate(vector_ranked, start=1)
        }

        fallback_rank = n_tools + 1
        scores = [
            (1.0 / (self.rrf_k + bm25_ranks.get(tool["function"]["name"], fallback_rank)))
            + (1.0 / (self.rrf_k + vector_ranks.get(tool["function"]["name"], fallback_rank)))
            for tool in self.tools
        ]

        ranked_indices = sorted(
            range(n_tools),
            key=lambda idx: scores[idx],
            reverse=True,
        )
        return [self.tools[idx] for idx in ranked_indices[:top_k]]

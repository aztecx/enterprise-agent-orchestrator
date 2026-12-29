"""BM25 lexical tool routing strategy."""
import re
from typing import Any

from rank_bm25 import BM25Okapi

from orchestrator.routers.base import BaseRouter

_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase text, split on non-alphanumeric characters and underscores, drop empties."""
    return [tok for tok in _TOKEN_SPLIT_RE.split(text.lower()) if tok]


def _min_max_normalize(scores: Any) -> list[float]:
    """Min-max normalize a score sequence to [0, 1], returning zeros if max <= 0."""
    vals = [float(s) for s in scores]
    if not vals:
        return []
    max_s = max(vals)
    if max_s <= 0.0:
        return [0.0] * len(vals)
    min_s = min(vals)
    if max_s == min_s:
        return [1.0 if v > 0.0 else 0.0 for v in vals]
    span = max_s - min_s
    return [(v - min_s) / span for v in vals]


class BM25Router(BaseRouter):
    """Selects tools using BM25Okapi over tokenized tool names and descriptions."""

    def __init__(
        self,
        tools: list[dict[str, Any]],
        recency_weighted: bool = False,
    ) -> None:
        super().__init__(tools)
        self.recency_weighted = recency_weighted
        self._corpus = [self._tool_tokens(tool) for tool in tools]
        self._bm25 = BM25Okapi(self._corpus) if self._corpus else None

    @staticmethod
    def _tool_tokens(tool: dict[str, Any]) -> list[str]:
        fn = tool.get("function", {})
        name = fn.get("name", "")
        description = fn.get("description", "")
        return tokenize(f"{name} {description}")

    def select_tools(
        self,
        query: str,
        history: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        if top_k <= 0 or not self.tools or self._bm25 is None:
            return []

        recent_user_msgs = [
            msg["content"]
            for msg in history
            if msg.get("role") == "user" and isinstance(msg.get("content"), str)
        ][-2:]

        if self.recency_weighted and recent_user_msgs:
            curr_tokens = tokenize(query)
            hist_tokens = tokenize(" ".join(recent_user_msgs))
            if not curr_tokens and not hist_tokens:
                return self.tools[:top_k]

            zeros = [0.0] * len(self.tools)
            s_curr = self._bm25.get_scores(curr_tokens) if curr_tokens else zeros
            s_hist = self._bm25.get_scores(hist_tokens) if hist_tokens else zeros
            norm_curr = _min_max_normalize(s_curr)
            norm_hist = _min_max_normalize(s_hist)
            scores = [0.75 * c + 0.25 * h for c, h in zip(norm_curr, norm_hist)]
        else:
            search_text = " ".join([*recent_user_msgs, query])
            query_tokens = tokenize(search_text)
            if not query_tokens:
                return self.tools[:top_k]
            scores = self._bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(self.tools)),
            key=lambda idx: scores[idx],
            reverse=True,
        )
        return [self.tools[idx] for idx in ranked_indices[:top_k]]

"""BM25 lexical tool routing strategy."""
import re
from typing import Any

from rank_bm25 import BM25Okapi

from orchestrator.routers.base import BaseRouter

_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase text, split on non-alphanumeric characters and underscores, drop empties."""
    return [tok for tok in _TOKEN_SPLIT_RE.split(text.lower()) if tok]


class BM25Router(BaseRouter):
    """Selects tools using BM25Okapi over tokenized tool names and descriptions."""

    def __init__(self, tools: list[dict[str, Any]]) -> None:
        super().__init__(tools)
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

"""Base router interface and temporary passthrough implementation."""
from abc import ABC, abstractmethod
from typing import Any


class BaseRouter(ABC):
    """Abstract interface for selecting a subset of tools for a turn."""

    def __init__(self, tools: list[dict[str, Any]]) -> None:
        self.tools = tools

    @abstractmethod
    def select_tools(
        self,
        query: str,
        history: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        """Return up to top_k OpenAI tool schemas relevant to the current turn."""


class PassthroughRouter(BaseRouter):
    """Temporary router that returns the first top_k tools unchanged."""

    def select_tools(
        self,
        query: str,
        history: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        if top_k <= 0:
            return []
        return self.tools[:top_k]

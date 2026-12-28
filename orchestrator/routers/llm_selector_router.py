"""LLM-based tool selector routing strategy with cached 1-sentence tool summaries."""
import json
from pathlib import Path
from typing import Any

from openai import OpenAI

from orchestrator.routers.base import BaseRouter

_SUMMARY_SYSTEM_PROMPT = (
    "You summarize DevOps tool names for an enterprise engineering platform (ApexCloud). "
    "Return a single JSON object mapping each exact tool name provided to a concise, "
    "accurate one-sentence description of what the tool does."
)

_SELECTOR_SYSTEM_PROMPT = (
    "You are a tool-routing selector for an ApexCloud Engineering DevOps assistant. "
    "Given a catalog of tools, recent conversation history, and the current user message, "
    "select the tools that may be needed to answer the user's request. "
    "Return ONLY a JSON object of the form {\"tools\": [\"tool_name_1\", ...]}. "
    "Pay careful attention to negations (for example, 'not a wiki page', 'not pull requests') "
    "and exact domains (GitHub issues vs. tickets, alerts vs. incidents, runbooks vs. docs). "
    "If no tool is needed (for example, a greeting, acknowledgment, or hypothetical), "
    "return {\"tools\": []}."
)


class LLMSelectorRouter(BaseRouter):
    """Uses an LLM over cached 1-sentence tool summaries to select relevant tools."""

    def __init__(
        self,
        tools: list[dict[str, Any]],
        client: OpenAI | None = None,
        model: str = "gpt-4o-mini",
        cache_path: str | Path = "data/tool_summaries_cache.json",
        api_key: str | None = None,
    ) -> None:
        super().__init__(tools)
        self._client = client
        self._api_key = api_key
        self.model = model
        self.cache_path = Path(cache_path)
        self.last_usage_tokens: int = 0

        self._by_name: dict[str, dict[str, Any]] = {
            tool["function"]["name"]: tool for tool in tools
        }
        self._summaries: dict[str, str] = (
            self._load_or_build_summaries() if self.tools else {}
        )
        self._catalog_text = self._format_catalog()

    @property
    def client(self) -> OpenAI:
        if self._client is None:
            self._client = OpenAI(api_key=self._api_key or None)
        return self._client

    def _tool_names(self) -> list[str]:
        return [tool["function"]["name"] for tool in self.tools]

    def _try_load_cache(self, expected_names: list[str]) -> dict[str, str] | None:
        if not self.cache_path.exists():
            return None
        try:
            payload = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

        if not isinstance(payload, dict):
            return None
        if set(payload.keys()) != set(expected_names):
            return None
        if not all(isinstance(v, str) and v.strip() for v in payload.values()):
            return None
        return {name: payload[name].strip() for name in expected_names}

    def _save_cache(self, summaries: dict[str, str]) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(summaries, indent=2),
            encoding="utf-8",
        )

    def _group_batches(self, max_batch_size: int = 30) -> list[list[dict[str, Any]]]:
        by_domain: dict[str, list[dict[str, Any]]] = {}
        for tool in self.tools:
            name = tool["function"]["name"]
            domain = name.split("_", 1)[0]
            by_domain.setdefault(domain, []).append(tool)

        batches: list[list[dict[str, Any]]] = []
        for domain_tools in by_domain.values():
            for start in range(0, len(domain_tools), max_batch_size):
                batches.append(domain_tools[start : start + max_batch_size])
        return batches

    def _load_or_build_summaries(self) -> dict[str, str]:
        expected_names = self._tool_names()
        cached = self._try_load_cache(expected_names)
        if cached is not None:
            return cached

        summaries: dict[str, str] = {}
        for batch in self._group_batches(max_batch_size=30):
            batch_lines = [
                f"- {t['function']['name']}: {t['function'].get('description', '')}"
                for t in batch
            ]
            user_prompt = (
                "Generate a concise one-sentence description for each of these tools "
                "and return a JSON object mapping tool_name to description:\n"
                + "\n".join(batch_lines)
            )
            completion = self.client.chat.completions.create(
                model=self.model,
                response_format={"type": "json_object"},
                temperature=0,
                messages=[
                    {"role": "system", "content": _SUMMARY_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            )
            content = completion.choices[0].message.content or "{}"
            try:
                parsed = json.loads(content)
            except json.JSONDecodeError:
                parsed = {}

            for tool in batch:
                name = tool["function"]["name"]
                desc = tool["function"].get("description", name.replace("_", " "))
                val = parsed.get(name) if isinstance(parsed, dict) else None
                if isinstance(val, str) and val.strip():
                    summaries[name] = val.strip()
                else:
                    domain = name.split("_", 1)[0]
                    summaries[name] = f"{domain.title()} operation to {desc}."

        ordered = {name: summaries[name] for name in expected_names}
        self._save_cache(ordered)
        return ordered

    def _format_catalog(self) -> str:
        return "\n".join(
            f"- {name}: {self._summaries.get(name, '')}" for name in self._tool_names()
        )

    @staticmethod
    def _format_history(history: list[dict[str, Any]], max_messages: int = 6) -> str:
        non_system = [m for m in history if m.get("role") != "system"][-max_messages:]
        if not non_system:
            return "(none)"
        lines: list[str] = []
        for msg in non_system:
            role = msg.get("role", "unknown")
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                lines.append(f"{role}: {content.strip()}")
            elif msg.get("tool_calls"):
                called = [
                    tc.get("function", {}).get("name", "")
                    for tc in msg["tool_calls"]
                    if isinstance(tc, dict)
                ]
                lines.append(f"{role}: called tools {', '.join(called)}")
        return "\n".join(lines) if lines else "(none)"

    def select_tools(
        self,
        query: str,
        history: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        self.last_usage_tokens = 0
        if top_k <= 0 or not self.tools:
            return []

        limit = top_k
        history_block = self._format_history(history, max_messages=6)
        user_prompt = (
            f"Select up to {limit} relevant tools from the catalog below "
            f"(or return an empty list if no tool is needed).\n\n"
            f"Tool Catalog:\n{self._catalog_text}\n\n"
            f"Recent Conversation History:\n{history_block}\n\n"
            f"Current User Message:\n{query}"
        )

        completion = self.client.chat.completions.create(
            model=self.model,
            response_format={"type": "json_object"},
            temperature=0,
            messages=[
                {"role": "system", "content": _SELECTOR_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )

        if completion.usage and completion.usage.total_tokens is not None:
            self.last_usage_tokens = int(completion.usage.total_tokens)

        content = completion.choices[0].message.content or "{}"
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            return []

        raw_tools = parsed.get("tools", []) if isinstance(parsed, dict) else []
        if not isinstance(raw_tools, list):
            return []

        selected: list[dict[str, Any]] = []
        seen: set[str] = set()
        for name in raw_tools:
            if isinstance(name, str) and name in self._by_name and name not in seen:
                seen.add(name)
                selected.append(self._by_name[name])
                if len(selected) >= limit:
                    break
        return selected

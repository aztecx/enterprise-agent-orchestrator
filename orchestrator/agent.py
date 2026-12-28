"""Multi-turn OpenAI tool-calling loop backed by mock_server."""
import json
import time
from typing import Any

import httpx
from openai import OpenAI

from orchestrator.config import Settings
from orchestrator.routers.base import BaseRouter
from orchestrator.routers.grep_router import DEFAULT_GREP_LIMIT, GREP_TOOL_NAME

SYSTEM_PROMPT = (
    "You are an ApexCloud Engineering DevOps assistant. "
    "Use the available tools to investigate, retrieve, or update engineering records "
    "when the user's request requires operational data or actions. "
    "If the user's message does not require any tool (for example, a greeting, "
    "plain acknowledgment, or hypothetical question), answer directly without calling tools. "
    "Destructive actions (delete, terminate, remove, revoke, archive, close) require "
    "confirm=true; handle tool error responses gracefully and explain any issues clearly."
)

STRICT_EXECUTION_ADDENDUM = (
    "\n\nExecution Rules:\n"
    "When the user asks to look up, list, search, investigate, or update engineering records, "
    "you MUST execute the relevant available tool(s) immediately rather than asking for optional "
    "filters first. Pass `{}` when listing or searching records if no specific ID or filter was "
    "given, unless the user explicitly asked not to call tools."
)

DISCOVERY_SYSTEM_ADDENDUM = (
    "\n\nTool Discovery & Execution Rules:\n"
    "1. You start with only `grep_tools`. Calling `grep_tools` ONLY unlocks tools—it does "
    "NOT complete the user's request. As soon as relevant operational tools are unlocked, "
    "you MUST execute them in the next step (pass `{}` when listing or searching records if "
    "no specific ID or filter was given), unless the user explicitly asked not to call tools.\n"
    "2. Search using platform resource or action terms (e.g., `alert`, `incident`, `runbook`, "
    "`ticket`, `issue`, `pull_request`, `workflow`, `deployment`, `ecs`, `lambda`, `s3`, "
    "`bucket`, `channel`, `message`, `dm`, `oncall`, `page`, `postmortem`) or `|`-separated "
    "patterns (`alert|ticket|runbook`), rather than incident-specific topic words.\n"
    "3. If `grep_tools` returns zero matches (`total_matches: 0`) or `truncated: true` without "
    "the tool you need, immediately retry `grep_tools` using broader resource terminology.\n"
    "4. Unlocked tools stay available across all turns in this conversation—call already-"
    "discovered tools directly whenever subsequent turns need them."
)

MAX_OPENAI_TOOLS = 128


class AgentOrchestrator:
    """Runs multi-turn user conversations with OpenAI function calling."""

    def __init__(
        self,
        router: BaseRouter,
        settings: Settings,
        openai_client: OpenAI | None = None,
        http_client: httpx.Client | None = None,
        max_iterations_per_turn: int = 6,
    ) -> None:
        self.router = router
        self.settings = settings
        self._openai_client = openai_client
        self.http_client = http_client or httpx.Client(timeout=15.0)
        self.max_iterations_per_turn = max_iterations_per_turn
        self.last_discovery_stats: dict[str, Any] | None = None

    @property
    def openai_client(self) -> OpenAI:
        if self._openai_client is None:
            self._openai_client = OpenAI(api_key=self.settings.openai_api_key or None)
        return self._openai_client

    def execute_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Execute a tool on mock_server, returning error details on 400 without crashing."""
        url = f"{self.settings.mock_server_url}/tools/{tool_name}"
        try:
            resp = self.http_client.post(url, json={"arguments": arguments}, timeout=15.0)
        except httpx.HTTPError as exc:
            return {"ok": False, "error": f"Tool transport error: {exc}"}

        if resp.status_code == 400:
            try:
                detail = resp.json().get("detail", resp.text)
            except ValueError:
                detail = resp.text
            return {"ok": False, "error": detail}

        if resp.status_code >= 400:
            return {"ok": False, "status_code": resp.status_code, "error": resp.text}

        try:
            return resp.json()
        except ValueError:
            return {"ok": True, "raw": resp.text}

    def _run_discovery_search(self, pattern: str, limit: Any) -> tuple[dict[str, Any], float]:
        """Execute router discovery search and measure discovery latency in ms."""
        t0 = time.perf_counter()
        search_meta_fn = getattr(self.router, "search_with_metadata", None)
        if callable(search_meta_fn):
            meta = search_meta_fn(pattern, limit=limit)
        else:
            matched = self.router.search(pattern, limit=limit)  # type: ignore[attr-defined]
            meta = {
                "pattern": pattern,
                "tools": matched,
                "matched_names": [t["function"]["name"] for t in matched],
                "returned_count": len(matched),
                "total_matches": len(matched),
                "truncated": False,
                "overflow_names": [],
            }
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 3)
        return meta, elapsed_ms

    def run(self, messages: list[str]) -> dict[str, Any]:
        """Run a multi-turn conversation and return recorded tool calls, usage, and final text."""
        supports_discovery = callable(getattr(self.router, "search", None))
        if supports_discovery:
            system_prompt = SYSTEM_PROMPT + DISCOVERY_SYSTEM_ADDENDUM
        elif self.settings.strict_execution_prompt:
            system_prompt = SYSTEM_PROMPT + STRICT_EXECUTION_ADDENDUM
        else:
            system_prompt = SYSTEM_PROMPT
        max_iters = (
            max(self.max_iterations_per_turn, 10)
            if supports_discovery
            else self.max_iterations_per_turn
        )

        history: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        discovered_tools: dict[str, dict[str, Any]] = {}
        discovery_searches: list[dict[str, Any]] = []
        total_discovery_latency_ms = 0.0
        recorded_tool_calls: list[dict[str, Any]] = []
        total_tokens = 0
        final_response = ""

        rich_desc_fn = getattr(self.router, "get_rich_description", None)

        for turn_index, user_message in enumerate(messages):
            active_tools = self.router.select_tools(
                query=user_message,
                history=history,
                top_k=self.settings.top_k,
            )
            total_tokens += getattr(self.router, "last_usage_tokens", 0) or 0
            history.append({"role": "user", "content": user_message})

            for _ in range(max_iters):
                if supports_discovery:
                    base_names = {t["function"]["name"] for t in active_tools}
                    extra_tools = [
                        schema
                        for name, schema in discovered_tools.items()
                        if name not in base_names
                    ]
                    turn_tools = (active_tools + extra_tools)[:MAX_OPENAI_TOOLS]
                else:
                    turn_tools = active_tools

                request_kwargs: dict[str, Any] = {
                    "model": self.settings.openai_model,
                    "messages": history,
                    "temperature": 0,
                }
                if turn_tools:
                    request_kwargs["tools"] = turn_tools

                completion = self.openai_client.chat.completions.create(**request_kwargs)
                if completion.usage and completion.usage.total_tokens is not None:
                    total_tokens += completion.usage.total_tokens

                assistant_msg = completion.choices[0].message

                if assistant_msg.tool_calls:
                    history.append(
                        {
                            "role": "assistant",
                            "content": assistant_msg.content,
                            "tool_calls": [
                                {
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.function.name,
                                        "arguments": tc.function.arguments,
                                    },
                                }
                                for tc in assistant_msg.tool_calls
                            ],
                        }
                    )

                    for tc in assistant_msg.tool_calls:
                        raw_args = tc.function.arguments or "{}"
                        try:
                            parsed_args = json.loads(raw_args)
                            if not isinstance(parsed_args, dict):
                                parsed_args = {}
                        except json.JSONDecodeError:
                            parsed_args = {}

                        if supports_discovery and tc.function.name == GREP_TOOL_NAME:
                            pattern = str(parsed_args.get("pattern", ""))
                            limit = parsed_args.get("limit", DEFAULT_GREP_LIMIT)
                            meta, search_latency_ms = self._run_discovery_search(
                                pattern, limit=limit
                            )
                            total_discovery_latency_ms += search_latency_ms

                            matched = meta["tools"]
                            for schema in matched:
                                discovered_tools[schema["function"]["name"]] = schema

                            discovery_searches.append(
                                {
                                    "turn_index": turn_index,
                                    "pattern": pattern,
                                    "limit": limit,
                                    "matched_tools": meta["matched_names"],
                                    "returned_count": meta["returned_count"],
                                    "total_matches": meta["total_matches"],
                                    "truncated": meta["truncated"],
                                    "latency_ms": search_latency_ms,
                                }
                            )

                            tool_entries = []
                            for t in matched:
                                t_name = t["function"]["name"]
                                default_desc = t["function"].get("description", "")
                                desc = (
                                    rich_desc_fn(t_name, default_desc)
                                    if callable(rich_desc_fn)
                                    else default_desc
                                )
                                tool_entries.append({"name": t_name, "description": desc})

                            tool_result: dict[str, Any] = {
                                "ok": True,
                                "pattern": pattern,
                                "count": meta["returned_count"],
                                "total_matches": meta["total_matches"],
                                "truncated": meta["truncated"],
                                "tools": tool_entries,
                            }
                            if meta["truncated"] and meta.get("overflow_names"):
                                tool_result["additional_matching_names"] = meta["overflow_names"]
                            if meta["total_matches"] == 0:
                                tool_result["hint"] = (
                                    "No tools matched. Retry grep_tools with broader resource "
                                    "terms such as 'alert|incident', 'ticket|issue', 'workflow', "
                                    "'bucket', 'dm|message', 'oncall', or 'runbook'."
                                )
                            else:
                                tool_result["hint"] = (
                                    "Matched tools are now unlocked. Execute the relevant "
                                    "unlocked tool(s) next to fulfill the user's request."
                                )
                        else:
                            recorded_tool_calls.append(
                                {"name": tc.function.name, "arguments": parsed_args}
                            )
                            tool_result = self.execute_tool(tc.function.name, parsed_args)

                        history.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "content": json.dumps(tool_result),
                            }
                        )
                else:
                    final_response = assistant_msg.content or ""
                    history.append({"role": "assistant", "content": final_response})
                    break

        result_payload: dict[str, Any] = {
            "tool_calls": recorded_tool_calls,
            "usage": {"total_tokens": total_tokens},
            "response": final_response,
        }

        if supports_discovery:
            discovery_stats = {
                "search_count": len(discovery_searches),
                "zero_result_count": sum(
                    1 for s in discovery_searches if s["total_matches"] == 0
                ),
                "unsuccessful_patterns": [
                    s["pattern"] for s in discovery_searches if s["total_matches"] == 0
                ],
                "discovered_tool_count": len(discovered_tools),
                "discovered_tools": list(discovered_tools.keys()),
                "discovery_latency_ms": round(total_discovery_latency_ms, 3),
                "searches": discovery_searches,
            }
            self.last_discovery_stats = discovery_stats
            result_payload["discovery"] = discovery_stats
        else:
            self.last_discovery_stats = None

        return result_payload

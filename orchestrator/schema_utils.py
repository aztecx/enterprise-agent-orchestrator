"""Fetch and sanitize tool schemas from mock_server for OpenAI function calling."""
import copy
import json
from pathlib import Path
from typing import Any

import httpx


def _sanitize_property(prop: dict[str, Any]) -> dict[str, Any]:
    """Strip Pydantic v2 anyOf/null/title/default artifacts into clean JSON Schema."""
    cleaned: dict[str, Any] = {}

    if "anyOf" in prop:
        non_null = [branch for branch in prop["anyOf"] if branch.get("type") != "null"]
        if non_null:
            primary = non_null[0]
            cleaned.update(_sanitize_property(primary))
        else:
            cleaned["type"] = "string"
    elif "type" in prop:
        cleaned["type"] = prop["type"]

    if prop.get("description"):
        cleaned["description"] = prop["description"]

    if "enum" in prop:
        cleaned["enum"] = prop["enum"]

    if "items" in prop and isinstance(prop["items"], dict):
        cleaned["items"] = _sanitize_property(prop["items"])

    if "properties" in prop and isinstance(prop["properties"], dict):
        cleaned["properties"] = {
            k: _sanitize_property(v) for k, v in prop["properties"].items()
        }

    # OpenAI function schemas require a concrete type on every property.
    if "type" not in cleaned and "enum" not in cleaned:
        cleaned["type"] = "string"

    return cleaned


def sanitize_tool_schema(tool: dict[str, Any]) -> dict[str, Any]:
    """Convert a mock_server tool schema into a clean OpenAI function-calling schema."""
    fn = tool.get("function", {})
    params = fn.get("parameters", {})
    raw_props = params.get("properties", {})

    sanitized_props = {
        name: _sanitize_property(prop)
        for name, prop in raw_props.items()
        if isinstance(prop, dict)
    }

    return {
        "type": "function",
        "function": {
            "name": fn["name"],
            "description": fn.get("description", ""),
            "parameters": {
                "type": "object",
                "properties": sanitized_props,
                "required": list(params.get("required", [])),
                "additionalProperties": False,
            },
        },
    }


def fetch_tools(
    mock_server_url: str,
    http_client: httpx.Client | None = None,
    timeout: float = 10.0,
) -> list[dict[str, Any]]:
    """Fetch all tools from GET {mock_server_url}/tools and sanitize their schemas."""
    url = f"{mock_server_url.rstrip('/')}/tools"
    if http_client is not None:
        resp = http_client.get(url, timeout=timeout)
    else:
        resp = httpx.get(url, timeout=timeout)
    resp.raise_for_status()
    raw_tools = resp.json().get("tools", [])
    return [sanitize_tool_schema(tool) for tool in raw_tools]


def enrich_tool_descriptions(
    tools: list[dict[str, Any]],
    summaries_path: str | Path = "data/tool_summaries_cache.json",
) -> list[dict[str, Any]]:
    """Return deep copies of tools with cached 1-sentence descriptions applied."""
    path = Path(summaries_path)
    summaries: dict[str, str] = {}
    if path.exists():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                summaries = {
                    k: v.strip()
                    for k, v in payload.items()
                    if isinstance(k, str) and isinstance(v, str) and v.strip()
                }
        except (OSError, ValueError):
            summaries = {}

    enriched: list[dict[str, Any]] = []
    for tool in tools:
        cloned = copy.deepcopy(tool)
        fn = cloned.get("function")
        if isinstance(fn, dict):
            name = fn.get("name", "")
            if name in summaries:
                fn["description"] = summaries[name]
        enriched.append(cloned)
    return enriched

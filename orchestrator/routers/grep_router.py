"""Agentic grep-based tool discovery with summary enrichment, normalization, and ranking."""
import json
import re
from pathlib import Path
from typing import Any

from orchestrator.routers.base import BaseRouter

GREP_TOOL_NAME = "grep_tools"
DEFAULT_GREP_LIMIT = 25
MAX_GREP_LIMIT = 30

GREP_TOOLS_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": GREP_TOOL_NAME,
        "description": (
            "Search the 180-tool ApexCloud catalog by regex or keywords across tool names "
            "and enriched descriptions. Matched tools are immediately unlocked for you to "
            "execute on the next step. Discovering a tool does NOT execute it—you must call "
            "the discovered tool afterward."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": (
                        "Case-insensitive regex, resource noun, or `|`-separated keywords "
                        "(for example: 'alert|incident', 'pull_request|workflow', "
                        "'dm|message', 's3|bucket', 'oncall', 'runbook')."
                    ),
                },
                "limit": {
                    "type": "integer",
                    "description": (
                        f"Maximum number of matching tools to return "
                        f"(default {DEFAULT_GREP_LIMIT}, max {MAX_GREP_LIMIT})."
                    ),
                },
            },
            "required": ["pattern"],
            "additionalProperties": False,
        },
    },
}

_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")
_HYPHEN_COMPOUND_RE = re.compile(r"\b([a-z0-9]+)-([a-z0-9]+)\b")

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "any",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "into",
        "is",
        "it",
        "not",
        "of",
        "on",
        "or",
        "the",
        "to",
        "with",
    }
)

_IRREGULAR_STEMS: dict[str, str] = {
    "dms": "dm",
    "prs": "pr",
    "repos": "repository",
    "repo": "repository",
}

_SYNONYMS: dict[str, tuple[str, ...]] = {
    "ping": ("dm", "message", "slack", "notify"),
    "dm": ("direct", "message", "slack"),
    "direct": ("dm", "message"),
    "notify": ("message", "dm", "slack", "notification", "alert"),
    "notification": ("notify", "message", "alert"),
    "post": ("send", "publish", "message", "comment", "status"),
    "pr": ("pull", "request"),
    "ci": ("workflow", "run"),
    "pipeline": ("workflow", "run", "deployment"),
    "release": ("workflow", "deployment", "deploy", "pull", "request", "status"),
    "ticket": ("issue", "ticket"),
    "issue": ("ticket", "issue"),
    "wiki": ("doc", "page", "runbook"),
    "documentation": ("doc", "page", "architecture", "runbook"),
    "oncall": ("schedule", "escalation", "incident", "oncall"),
    "lock": ("alert", "incident", "runbook"),
    "migration": ("alert", "incident", "runbook"),
    "spike": ("alert", "incident", "cost"),
    "owner": ("user", "assignee", "assign", "bucket", "repository", "oncall"),
    "assignee": ("assign", "user"),
    "thread": ("reply", "message"),
    "history": ("deployment", "commit", "timeline", "channel", "alert"),
    "find": ("search", "list", "get"),
    "lookup": ("get", "list", "search"),
    "inspect": ("get", "list"),
    "check": ("get", "list"),
    "investigate": ("list", "get", "alert", "incident"),
    "destroy": ("delete", "terminate", "remove"),
}


def stem_token(token: str) -> str:
    """Normalize a lowercase alphanumeric token across plurals and irregular abbreviations."""
    tok = token.lower().strip()
    if not tok:
        return ""
    if tok in _IRREGULAR_STEMS:
        return _IRREGULAR_STEMS[tok]
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 4 and tok.endswith(("ses", "xes", "zes", "ches", "shes")):
        return tok[:-2]
    if (
        len(tok) > 3
        and tok.endswith("s")
        and not tok.endswith(("ss", "us", "is"))
        and not any(ch.isdigit() for ch in tok)
    ):
        return tok[:-1]
    return tok


def normalize_tokens(text: str) -> list[str]:
    """Extract normalized stem tokens, preserving hyphenated compounds like 'on-call' -> 'oncall'."""
    lowered = text.lower()
    compounds = [
        stem_token(f"{m.group(1)}{m.group(2)}")
        for m in _HYPHEN_COMPOUND_RE.finditer(lowered)
    ]
    raw_parts = [ tok for tok in _TOKEN_SPLIT_RE.split(lowered) if tok ]
    out: list[str] = []
    seen: set[str] = set()
    for candidate in [*compounds, *(stem_token(p) for p in raw_parts)]:
        if candidate and candidate not in _STOPWORDS and candidate not in seen:
            seen.add(candidate)
            out.append(candidate)
    return out


def expand_synonyms(stems: list[str]) -> set[str]:
    """Return synonym stems associated with query stems (excluding direct stems themselves)."""
    direct = set(stems)
    expanded: set[str] = set()
    for stem in stems:
        for syn in _SYNONYMS.get(stem, ()):
            norm_syn = stem_token(syn)
            if norm_syn and norm_syn not in direct:
                expanded.add(norm_syn)
    return expanded


class GrepDiscoveryRouter(BaseRouter):
    """Exposes grep_tools initially and discovers ranked tools over names + cached summaries."""

    def __init__(
        self,
        tools: list[dict[str, Any]],
        summaries_cache_path: str | Path = "data/tool_summaries_cache.json",
        summaries: dict[str, str] | None = None,
    ) -> None:
        super().__init__(tools)
        self.summaries_cache_path = Path(summaries_cache_path)
        self._summaries: dict[str, str] = (
            dict(summaries) if summaries is not None else self._load_cached_summaries()
        )
        self._entries = [self._build_entry(idx, tool) for idx, tool in enumerate(tools)]

    def _load_cached_summaries(self) -> dict[str, str]:
        if not self.summaries_cache_path.exists():
            return {}
        try:
            payload = json.loads(self.summaries_cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(payload, dict):
            return {}
        return {k: v.strip() for k, v in payload.items() if isinstance(k, str) and isinstance(v, str)}

    def _build_entry(self, idx: int, tool: dict[str, Any]) -> dict[str, Any]:
        fn = tool.get("function", {})
        name = fn.get("name", "")
        spaced_name = name.replace("_", " ")
        description = fn.get("description", "")
        summary = self._summaries.get(name, "")
        name_text = f"{name} {spaced_name}"
        summary_text = f"{description} {summary}".strip()
        full_haystack = f"{name_text} {summary_text}".strip()
        return {
            "idx": idx,
            "tool": tool,
            "name": name,
            "name_lower": name.lower(),
            "spaced_lower": spaced_name.lower(),
            "name_text": name_text,
            "summary_text": summary_text,
            "full_haystack": full_haystack,
            "rich_description": summary or description,
            "name_stems": set(normalize_tokens(name_text)),
            "summary_stems": set(normalize_tokens(summary_text)),
        }

    def get_rich_description(self, tool_name: str, fallback: str = "") -> str:
        """Return the cached 1-sentence summary for a tool if available, else fallback."""
        return self._summaries.get(tool_name) or fallback

    def select_tools(
        self,
        query: str,
        history: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        if top_k <= 0:
            return []
        return [GREP_TOOLS_SCHEMA]

    @staticmethod
    def _clamp_limit(limit: int) -> int:
        try:
            return max(1, min(int(limit), MAX_GREP_LIMIT))
        except (TypeError, ValueError):
            return DEFAULT_GREP_LIMIT

    def search_with_metadata(
        self,
        pattern: str,
        limit: int = DEFAULT_GREP_LIMIT,
    ) -> dict[str, Any]:
        """Search and rank catalog tools, returning matched schemas plus truncation metadata."""
        capped_limit = self._clamp_limit(limit)
        raw_pattern = (pattern or "").strip()

        if not self.tools:
            return {
                "pattern": raw_pattern,
                "tools": [],
                "matched_names": [],
                "returned_count": 0,
                "total_matches": 0,
                "truncated": False,
                "overflow_names": [],
            }

        if not raw_pattern:
            sliced = self.tools[:capped_limit]
            overflow = [
                t["function"]["name"]
                for t in self.tools[capped_limit : capped_limit + 15]
            ]
            return {
                "pattern": raw_pattern,
                "tools": sliced,
                "matched_names": [t["function"]["name"] for t in sliced],
                "returned_count": len(sliced),
                "total_matches": len(self.tools),
                "truncated": len(self.tools) > len(sliced),
                "overflow_names": overflow,
            }

        try:
            regex = re.compile(raw_pattern, re.IGNORECASE)
        except re.error:
            regex = None

        literal = raw_pattern.lower()
        normalized_exact = re.sub(r"[\s\-]+", "_", literal)
        has_regex_meta = any(ch in raw_pattern for ch in ".*+?|^$[]()\\")
        query_stems = normalize_tokens(raw_pattern)
        synonym_stems = expand_synonyms(query_stems)
        query_stem_set = set(query_stems)

        direct_scored: list[tuple[tuple[float, ...], dict[str, Any]]] = []
        fallback_scored: list[tuple[tuple[float, ...], dict[str, Any]]] = []
        exact_count = 0
        meaningful_direct_count = 0

        for entry in self._entries:
            is_exact = int(
                literal == entry["name_lower"]
                or literal == entry["spaced_lower"]
                or normalized_exact == entry["name_lower"]
            )
            if is_exact:
                exact_count += 1
            if regex is not None:
                name_regex_hit = int(bool(regex.search(entry["name_text"])))
                summary_regex_hit = int(bool(regex.search(entry["summary_text"])))
            else:
                name_regex_hit = int(literal in entry["name_text"].lower())
                summary_regex_hit = int(literal in entry["summary_text"].lower())

            direct_name_hits = len(query_stem_set & entry["name_stems"])
            syn_name_hits = len(synonym_stems & entry["name_stems"])
            direct_summary_hits = len(query_stem_set & entry["summary_stems"])
            syn_summary_hits = len(synonym_stems & entry["summary_stems"])

            name_denom = max(1, len(entry["name_stems"]))
            name_coverage = direct_name_hits / name_denom

            # Priority tiers:
            # 3.0  = exact tool-name match
            # 2.0  = tool-name token match (or explicit regex pattern matching tool name)
            # 1.5  = synonym match in tool name
            # 1.25 = partial substring match in tool name (e.g. 'post' inside 'postmortem')
            # 1.0  = summary / description match
            if is_exact:
                tier = 3.0
            elif direct_name_hits > 0 or (has_regex_meta and name_regex_hit > 0):
                tier = 2.0
            elif syn_name_hits > 0:
                tier = 1.5
            elif name_regex_hit > 0:
                tier = 1.25
            elif direct_summary_hits > 0 or summary_regex_hit > 0 or syn_summary_hits > 0:
                tier = 1.0
            else:
                continue

            rank_key = (
                tier,
                float(direct_name_hits),
                round(name_coverage, 4),
                float(name_regex_hit),
                float(syn_name_hits),
                float(direct_summary_hits),
                float(summary_regex_hit),
                float(syn_summary_hits),
                float(-entry["idx"]),
            )

            all_stems = entry["name_stems"] | entry["summary_stems"]
            is_strong_name_hit = bool(
                is_exact
                or (has_regex_meta and name_regex_hit > 0)
                or (query_stem_set and query_stem_set.issubset(entry["name_stems"]))
            )
            is_stem_direct_hit = bool(
                is_strong_name_hit
                or (query_stem_set and query_stem_set.issubset(all_stems))
            )
            if is_stem_direct_hit:
                meaningful_direct_count += 1

            is_direct_hit = bool(
                is_stem_direct_hit
                or name_regex_hit > 0
                or summary_regex_hit > 0
            )
            if is_direct_hit:
                direct_scored.append((rank_key, entry))
            else:
                fallback_scored.append((rank_key, entry))

        # Use strict direct matches when an exact tool matched or >= 3 stem/regex matches exist;
        # otherwise expand with OR-token and synonym fallback matches.
        if exact_count >= 1 or meaningful_direct_count >= 3:
            combined = direct_scored
        else:
            combined = direct_scored + fallback_scored

        combined.sort(key=lambda item: item[0], reverse=True)
        all_tools = [entry["tool"] for _, entry in combined]
        selected = all_tools[:capped_limit]
        total_matches = len(all_tools)
        truncated = total_matches > len(selected)
        overflow_names = [
            t["function"]["name"]
            for t in all_tools[len(selected) : len(selected) + 15]
        ]

        return {
            "pattern": raw_pattern,
            "tools": selected,
            "matched_names": [t["function"]["name"] for t in selected],
            "returned_count": len(selected),
            "total_matches": total_matches,
            "truncated": truncated,
            "overflow_names": overflow_names,
        }

    def search(self, pattern: str, limit: int = DEFAULT_GREP_LIMIT) -> list[dict[str, Any]]:
        """Return up to limit ranked matching tool schemas."""
        return self.search_with_metadata(pattern, limit=limit)["tools"]

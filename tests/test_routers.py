"""Unit tests for tool routing strategies."""
import json
import pathlib
import sys
from types import SimpleNamespace

sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))

import pytest

import benchmark.runner as bench_runner
from mock_server.registry import registry
from orchestrator.agent import STRICT_EXECUTION_ADDENDUM, AgentOrchestrator
from orchestrator.config import Settings
from orchestrator.routers import (
    BM25Router,
    GrepDiscoveryRouter,
    HybridRRFRouter,
    LLMSelectorRouter,
    PassthroughRouter,
    VectorRouter,
    create_router,
)
from orchestrator.routers.bm25_router import tokenize
from orchestrator.routers.grep_router import (
    GREP_TOOLS_SCHEMA,
    MAX_GREP_LIMIT,
    normalize_tokens,
)
from orchestrator.schema_utils import enrich_tool_descriptions, sanitize_tool_schema


def _sanitized_tools():
    return [sanitize_tool_schema(t) for t in registry.schemas()]


class _FakeEmbeddingsAPI:
    """Deterministic offline embeddings mock mapping domain concepts to orthogonal axes."""

    _CONCEPTS = (
        ("github", "pull", "request", "pr", "repo", "workflow"),
        ("slack", "dm", "ping", "message", "channel"),
        ("cloud", "s3", "bucket", "ecs", "lambda"),
        ("incidents", "alert", "oncall", "runbook", "incident"),
        ("tickets", "ticket", "issue", "assign", "sprint"),
    )

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []

    def _embed_text(self, text: str) -> list[float]:
        tokens = set(tokenize(text))
        vec = [float(len(tokens.intersection(group))) for group in self._CONCEPTS]
        # Small non-zero tail dimension so unrelated texts have unit norm instead of zero.
        vec.append(0.01)
        return vec

    def create(self, model: str, input: list[str]):
        self.calls.append((model, list(input)))
        data = [
            SimpleNamespace(index=idx, embedding=self._embed_text(text))
            for idx, text in enumerate(input)
        ]
        return SimpleNamespace(data=data)


class _FakeOpenAIClient:
    def __init__(self) -> None:
        self.embeddings = _FakeEmbeddingsAPI()


def test_tokenize_splits_underscores_and_punctuation():
    assert tokenize("tickets_assign_issue!") == ["tickets", "assign", "issue"]
    assert tokenize("  GitHub: list-pull_requests (PR#842) ") == [
        "github",
        "list",
        "pull",
        "requests",
        "pr",
        "842",
    ]


def test_bm25_router_ranks_expected_tools_top_5():
    router = BM25Router(_sanitized_tools())

    pr_tools = router.select_tools("List the GitHub pull requests", history=[], top_k=5)
    pr_names = [t["function"]["name"] for t in pr_tools]
    assert "github_list_pull_requests" in pr_names

    dm_tools = router.select_tools("Send a Slack DM to the engineer", history=[], top_k=5)
    dm_names = [t["function"]["name"] for t in dm_tools]
    assert "slack_send_dm" in dm_names


def test_vector_router_cosine_ranking_and_history(tmp_path):
    tools = _sanitized_tools()
    client = _FakeOpenAIClient()
    cache_file = tmp_path / "tool_embeddings_cache.json"

    router = VectorRouter(tools, client=client, cache_path=cache_file)

    pr_tools = router.select_tools("Check open PRs in GitHub repo", history=[], top_k=5)
    assert all(t["function"]["name"].startswith("github_") for t in pr_tools)

    # Follow-up message without domain keywords should inherit Slack context from history.
    history = [{"role": "user", "content": "Ping the engineer on Slack DM"}]
    follow_up_tools = router.select_tools("Do it now", history=history, top_k=5)
    assert all(t["function"]["name"].startswith("slack_") for t in follow_up_tools)


def test_vector_router_cache_read_write_and_invalidation(tmp_path):
    tools = _sanitized_tools()
    cache_file = tmp_path / "tool_embeddings_cache.json"

    client_1 = _FakeOpenAIClient()
    VectorRouter(tools, client=client_1, model="text-embedding-3-small", cache_path=cache_file)
    assert cache_file.exists()
    assert len(client_1.embeddings.calls) == 1
    assert len(client_1.embeddings.calls[0][1]) == 180

    # Second initialization with same model + tool list must load from cache (0 API calls).
    client_2 = _FakeOpenAIClient()
    router_2 = VectorRouter(
        tools, client=client_2, model="text-embedding-3-small", cache_path=cache_file
    )
    assert len(client_2.embeddings.calls) == 0

    # Queries still work using cached tool vectors.
    selected = router_2.select_tools("Check S3 bucket", history=[], top_k=3)
    assert len(selected) == 3
    assert len(client_2.embeddings.calls) == 1

    # Different model name invalidates the cache and triggers a fresh batch embedding call.
    client_3 = _FakeOpenAIClient()
    VectorRouter(tools, client=client_3, model="text-embedding-3-large", cache_path=cache_file)
    assert len(client_3.embeddings.calls) == 1


def test_hybrid_rrf_router_fuses_bm25_and_vector_rankings(tmp_path):
    tools = _sanitized_tools()
    client = _FakeOpenAIClient()
    cache_file = tmp_path / "hybrid_cache.json"

    bm25 = BM25Router(tools)
    vector = VectorRouter(tools, client=client, cache_path=cache_file)
    hybrid = HybridRRFRouter(tools, bm25_router=bm25, vector_router=vector)

    query = "List GitHub pull requests"
    bm25_full = [t["function"]["name"] for t in bm25.select_tools(query, [], top_k=len(tools))]
    vec_full = [t["function"]["name"] for t in vector.select_tools(query, [], top_k=len(tools))]

    expected_scores = {
        name: (1.0 / (60 + bm25_full.index(name) + 1)) + (1.0 / (60 + vec_full.index(name) + 1))
        for name in bm25_full
    }
    expected_top_5 = [
        name for name, _ in sorted(expected_scores.items(), key=lambda kv: kv[1], reverse=True)[:5]
    ]

    actual_top_5 = [t["function"]["name"] for t in hybrid.select_tools(query, [], top_k=5)]
    assert actual_top_5 == expected_top_5
    assert "github_list_pull_requests" in actual_top_5


class _FakeChatCompletionsAPI:
    """Offline mock for OpenAI chat.completions.create used by LLMSelectorRouter."""

    def __init__(self, selected_tools: list[str] | None = None, tokens: int = 420) -> None:
        self.calls: list[dict] = []
        self.selected_tools = selected_tools if selected_tools is not None else []
        self.tokens = tokens

    def create(self, **kwargs):
        self.calls.append(kwargs)
        user_content = kwargs["messages"][-1]["content"]

        # Summary generation call vs. tool selection call.
        if "Generate a concise one-sentence description" in user_content:
            summaries = {}
            for line in user_content.splitlines():
                if line.startswith("- "):
                    name = line[2:].split(":", 1)[0].strip()
                    summaries[name] = f"Performs {name.replace('_', ' ')}."
            payload = json.dumps(summaries)
        else:
            payload = json.dumps({"tools": self.selected_tools})

        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=payload))],
            usage=SimpleNamespace(total_tokens=self.tokens),
        )


class _FakeLLMClient:
    def __init__(self, selected_tools: list[str] | None = None, tokens: int = 420) -> None:
        self.chat = SimpleNamespace(
            completions=_FakeChatCompletionsAPI(selected_tools=selected_tools, tokens=tokens)
        )


def test_llm_selector_summary_caching_and_selection(tmp_path):
    tools = _sanitized_tools()
    cache_file = tmp_path / "tool_summaries_cache.json"

    # First init generates summaries in 6 domain batches (30 tools each) and caches them.
    client_1 = _FakeLLMClient()
    LLMSelectorRouter(tools, client=client_1, cache_path=cache_file)
    assert cache_file.exists()
    assert len(client_1.chat.completions.calls) == 6
    cached = json.loads(cache_file.read_text(encoding="utf-8"))
    assert len(cached) == 180

    # Second init loads from cache (0 API calls).
    client_2 = _FakeLLMClient(
        selected_tools=[
            "incidents_search_runbooks",
            "nonexistent_tool",
            "incidents_search_runbooks",
            "slack_send_message",
        ],
        tokens=512,
    )
    router = LLMSelectorRouter(tools, client=client_2, cache_path=cache_file)
    assert len(client_2.chat.completions.calls) == 0

    # Pass 8 history messages; only the last 6 non-system messages should be included.
    history = [{"role": "system", "content": "SYSTEM_SHOULD_BE_EXCLUDED"}] + [
        {"role": "user", "content": f"history-turn-{i}"} for i in range(1, 9)
    ]
    selected = router.select_tools("Find the runbook, not a wiki page.", history=history, top_k=15)
    selected_names = [t["function"]["name"] for t in selected]
    assert selected_names == ["incidents_search_runbooks", "slack_send_message"]
    assert router.last_usage_tokens == 512

    sent_prompt = client_2.chat.completions.calls[0]["messages"][-1]["content"]
    assert "SYSTEM_SHOULD_BE_EXCLUDED" not in sent_prompt
    assert "history-turn-1" not in sent_prompt
    assert "history-turn-2" not in sent_prompt
    assert "history-turn-3" in sent_prompt
    assert "history-turn-8" in sent_prompt

    # Respects top_k limit strictly (does not inflate to 25).
    capped = router.select_tools("Find the runbook", history=[], top_k=1)
    assert [t["function"]["name"] for t in capped] == ["incidents_search_runbooks"]

    # Empty tool selection (e.g. greeting) resets and records usage cleanly.
    client_2.chat.completions.selected_tools = []
    client_2.chat.completions.tokens = 250
    empty_selected = router.select_tools("Hello!", history=[], top_k=15)
    assert empty_selected == []
    assert router.last_usage_tokens == 250


def test_grep_discovery_router_search_and_limit():
    tools = _sanitized_tools()
    router = GrepDiscoveryRouter(tools, summaries={})

    # Initial selection exposes only the grep_tools meta-tool.
    assert router.select_tools("List PRs", history=[], top_k=15) == [GREP_TOOLS_SCHEMA]

    # Valid regex search.
    dm_matches = [t["function"]["name"] for t in router.search(r"slack.*dm", limit=10)]
    assert "slack_send_dm" in dm_matches

    # Invalid regex falls back safely without raising.
    invalid_matches = router.search("[unclosed_regex", limit=10)
    assert invalid_matches == []
    recovered = [t["function"]["name"] for t in router.search("[slack_send_dm", limit=5)]
    assert "slack_send_dm" in recovered

    # Limit is strictly capped at MAX_GREP_LIMIT even when a larger number is passed.
    capped = router.search("list", limit=100)
    assert len(capped) == MAX_GREP_LIMIT


def test_grep_discovery_synonyms_tokens_and_summaries():
    tools = _sanitized_tools()
    summaries = {
        "docs_get_page": "Retrieves an internal Confluence knowledge base article.",
    }
    router = GrepDiscoveryRouter(tools, summaries=summaries)

    # Hyphenated compound + plural normalization.
    assert "oncall" in normalize_tokens("current on-call engineers")
    oncall_names = [t["function"]["name"] for t in router.search("on-call", limit=10)]
    assert "incidents_get_current_oncall" in oncall_names

    # Colloquial synonym matching ('ping' -> slack_send_dm; 'post' -> slack_send_message).
    ping_names = [t["function"]["name"] for t in router.search("ping", limit=10)]
    assert "slack_send_dm" in ping_names

    post_names = [t["function"]["name"] for t in router.search("post", limit=10)]
    assert "slack_send_message" in post_names

    # Multi-word OR / normalized token fallback when contiguous regex returns 0 hits.
    wf_names = [t["function"]["name"] for t in router.search("workflow runs", limit=10)]
    assert "github_get_workflow_run" in wf_names
    assert "github_list_workflows" in wf_names

    deploy_names = [t["function"]["name"] for t in router.search("deployment history", limit=10)]
    assert "cloud_list_deployments" in deploy_names

    # Enriched cached summary haystack matching.
    wiki_names = [t["function"]["name"] for t in router.search("confluence", limit=10)]
    assert "docs_get_page" in wiki_names


def test_grep_discovery_ranking_and_truncation_metadata():
    tools = _sanitized_tools()
    summaries = {
        "github_list_repositories": "Lists repositories and optional runbook metadata links.",
    }
    router = GrepDiscoveryRouter(tools, summaries=summaries)

    # 1. Exact tool-name match ranks #1 ahead of sibling tools.
    exact = [t["function"]["name"] for t in router.search("tickets_get_issue", limit=10)]
    assert exact[0] == "tickets_get_issue"

    # 2. Tool-name token matches rank strictly above summary-only matches.
    runbook_ranked = [t["function"]["name"] for t in router.search("runbook", limit=10)]
    repo_pos = runbook_ranked.index("github_list_repositories")
    for idx in range(repo_pos):
        assert "runbook" in runbook_ranked[idx]
    assert repo_pos >= 5

    # 3. Default limit no longer hides slack_send_dm (#19 in slack catalog).
    slack_default = [t["function"]["name"] for t in router.search("slack")]
    assert "slack_send_dm" in slack_default

    # 4. Truncation metadata accurately reports total_matches, truncated, and overflow_names.
    meta = router.search_with_metadata("list", limit=10)
    assert meta["returned_count"] == 10
    assert len(meta["tools"]) == 10
    assert meta["total_matches"] >= 42
    assert meta["truncated"] is True
    assert len(meta["overflow_names"]) > 0

    narrow = router.search_with_metadata("slack_send_dm", limit=10)
    assert narrow["truncated"] is False
    assert narrow["matched_names"][0] == "slack_send_dm"


def test_agent_excludes_grep_tools_and_tracks_discovery_across_turns():
    tools = _sanitized_tools()
    router = GrepDiscoveryRouter(tools, summaries={})

    class _ScriptedCompletions:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        def create(self, **kwargs):
            self.calls.append(kwargs)
            step = len(self.calls)
            if step == 1:
                # Turn 1, Step 1: unsuccessful search (0 matches).
                tc = SimpleNamespace(
                    id="call_grep_miss",
                    function=SimpleNamespace(
                        name="grep_tools",
                        arguments=json.dumps({"pattern": "zzz_nonexistent_xyz", "limit": 10}),
                    ),
                )
                msg = SimpleNamespace(content=None, tool_calls=[tc])
            elif step == 2:
                # Turn 1, Step 2: broader retry discovers tickets_get_issue + tickets_assign_issue.
                tc = SimpleNamespace(
                    id="call_grep_hit",
                    function=SimpleNamespace(
                        name="grep_tools",
                        arguments=json.dumps({"pattern": "tickets.*issue", "limit": 10}),
                    ),
                )
                msg = SimpleNamespace(content=None, tool_calls=[tc])
            elif step == 3:
                # Turn 1, Step 3: executes discovered tickets_get_issue.
                tc = SimpleNamespace(
                    id="call_get",
                    function=SimpleNamespace(
                        name="tickets_get_issue",
                        arguments=json.dumps({"id": "ticket-1888"}),
                    ),
                )
                msg = SimpleNamespace(content=None, tool_calls=[tc])
            elif step == 4:
                # Turn 1, Step 4: completes Turn 1.
                msg = SimpleNamespace(content="Ticket 1888 is in progress.", tool_calls=None)
            elif step == 5:
                # Turn 2, Step 1: executes tickets_assign_issue directly WITHOUT re-running grep_tools.
                tc = SimpleNamespace(
                    id="call_assign",
                    function=SimpleNamespace(
                        name="tickets_assign_issue",
                        arguments=json.dumps({"id": "ticket-1888", "owner": "u-ben"}),
                    ),
                )
                msg = SimpleNamespace(content=None, tool_calls=[tc])
            else:
                msg = SimpleNamespace(content="Assigned ticket-1888 to u-ben.", tool_calls=None)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=msg)],
                usage=SimpleNamespace(total_tokens=100),
            )

    scripted = _ScriptedCompletions()
    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=scripted))
    settings = Settings(
        openai_api_key="test",
        openai_model="gpt-4o-mini",
        embedding_model="text-embedding-3-small",
        mock_server_url="http://localhost:8000",
        router_strategy="grep_discovery",
        top_k=15,
        port=8001,
    )
    executed_on_server: list[tuple[str, dict]] = []
    agent = AgentOrchestrator(router=router, settings=settings, openai_client=fake_client)
    agent.execute_tool = lambda name, args: (
        executed_on_server.append((name, args)) or {"ok": True, "tool": name, "records": []}
    )

    result = agent.run(["Tell me about ticket-1888.", "Assign it to u-ben."])

    # Only real mock_server tool calls are recorded; grep_tools is excluded.
    assert [c["name"] for c in result["tool_calls"]] == [
        "tickets_get_issue",
        "tickets_assign_issue",
    ]
    assert executed_on_server == [
        ("tickets_get_issue", {"id": "ticket-1888"}),
        ("tickets_assign_issue", {"id": "ticket-1888", "owner": "u-ben"}),
    ]
    assert result["usage"]["total_tokens"] == 600
    assert result["response"] == "Assigned ticket-1888 to u-ben."

    # Discovered tools persisted into Turn 2 (call index 4).
    turn2_tool_names = [t["function"]["name"] for t in scripted.calls[4]["tools"]]
    assert "grep_tools" in turn2_tool_names
    assert "tickets_assign_issue" in turn2_tool_names

    # Discovery instrumentation records patterns, matches, misses, and latency separately.
    disc = result["discovery"]
    assert disc["search_count"] == 2
    assert disc["zero_result_count"] == 1
    assert disc["unsuccessful_patterns"] == ["zzz_nonexistent_xyz"]
    assert "tickets_get_issue" in disc["discovered_tools"]
    assert "tickets_assign_issue" in disc["discovered_tools"]
    assert disc["discovery_latency_ms"] >= 0.0
    assert len(disc["searches"]) == 2
    assert disc["searches"][0]["total_matches"] == 0
    assert disc["searches"][1]["total_matches"] > 0


def test_enrich_tool_descriptions_non_mutating(tmp_path):
    tools = _sanitized_tools()
    orig_desc = tools[0]["function"]["description"]
    target_name = tools[0]["function"]["name"]

    cache = tmp_path / "summaries.json"
    cache.write_text(
        json.dumps({target_name: "Enriched one-sentence summary for testing."}),
        encoding="utf-8",
    )

    enriched = enrich_tool_descriptions(tools, summaries_path=cache)
    assert enriched[0]["function"]["description"] == "Enriched one-sentence summary for testing."
    # Original input list must not be mutated.
    assert tools[0]["function"]["description"] == orig_desc

    # Missing cache file returns unchanged deep copies safely.
    unchanged = enrich_tool_descriptions(tools, summaries_path=tmp_path / "missing.json")
    assert unchanged[0]["function"]["description"] == orig_desc
    assert unchanged[0] is not tools[0]


def test_vector_router_invalidates_cache_on_description_change(tmp_path):
    tools = _sanitized_tools()
    cache_file = tmp_path / "tool_embeddings_cache.json"

    client_1 = _FakeOpenAIClient()
    VectorRouter(tools, client=client_1, model="text-embedding-3-small", cache_path=cache_file)
    assert len(client_1.embeddings.calls) == 1

    # Same model + same tool names, but one tool description changed -> must re-embed.
    cache = tmp_path / "summaries.json"
    cache.write_text(
        json.dumps({tools[0]["function"]["name"]: "Updated rich summary description."}),
        encoding="utf-8",
    )
    enriched_tools = enrich_tool_descriptions(tools, summaries_path=cache)

    client_2 = _FakeOpenAIClient()
    VectorRouter(
        enriched_tools,
        client=client_2,
        model="text-embedding-3-small",
        cache_path=cache_file,
    )
    assert len(client_2.embeddings.calls) == 1

    # Re-initializing with the same enriched tools hits the updated cache (0 API calls).
    client_3 = _FakeOpenAIClient()
    VectorRouter(
        enriched_tools,
        client=client_3,
        model="text-embedding-3-small",
        cache_path=cache_file,
    )
    assert len(client_3.embeddings.calls) == 0


def test_agent_strict_execution_prompt_toggle():
    tools = _sanitized_tools()
    router = BM25Router(tools)

    class _CaptureClient:
        def __init__(self) -> None:
            self.captured_system: list[str] = []
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **kwargs):
            self.captured_system.append(kwargs["messages"][0]["content"])
            msg = SimpleNamespace(content="Done.", tool_calls=None)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=msg)],
                usage=SimpleNamespace(total_tokens=20),
            )

    base_kwargs = {
        "openai_api_key": "test",
        "openai_model": "gpt-4o-mini",
        "embedding_model": "text-embedding-3-small",
        "mock_server_url": "http://localhost:8000",
        "router_strategy": "bm25",
        "top_k": 15,
        "port": 8001,
    }

    client_off = _CaptureClient()
    AgentOrchestrator(
        router=router,
        settings=Settings(**base_kwargs, strict_execution_prompt=False),
        openai_client=client_off,
    ).run(["List repos"])
    assert STRICT_EXECUTION_ADDENDUM not in client_off.captured_system[0]

    client_on = _CaptureClient()
    AgentOrchestrator(
        router=router,
        settings=Settings(**base_kwargs, strict_execution_prompt=True),
        openai_client=client_on,
    ).run(["List repos"])
    assert STRICT_EXECUTION_ADDENDUM in client_on.captured_system[0]


def test_runner_health_strategy_check(monkeypatch, tmp_path):
    assert bench_runner.strategy_matches_health("vector", "vector") is True
    assert bench_runner.strategy_matches_health("vector", "vector_enriched") is True
    assert bench_runner.strategy_matches_health("vector", "bm25_enriched") is False

    eval_file = tmp_path / "eval.json"
    eval_file.write_text(
        json.dumps(
            [
                {
                    "id": "t-1",
                    "category": "single_tool_lookup",
                    "messages": ["hi"],
                    "expected_tools": [],
                }
            ]
        ),
        encoding="utf-8",
    )

    def _fake_http(url, method="GET", payload=None):
        if url.endswith("/health"):
            return {"status": "ok", "strategy": "vector"}
        if url.endswith("/reset"):
            return {"ok": True}
        return {"tool_calls": [], "usage": {"total_tokens": 10}}

    monkeypatch.setattr(bench_runner, "http", _fake_http)

    # Suffixed ablation name matching running base strategy passes pre-flight check.
    summary = bench_runner.run(
        "http://localhost:8001/chat",
        "vector_enriched",
        str(eval_file),
        str(tmp_path / "out.json"),
    )
    assert summary["strategy_name"] == "vector_enriched"

    # Mismatched base strategy fails fast with SystemExit.
    with pytest.raises(SystemExit, match="Strategy mismatch"):
        bench_runner.run(
            "http://localhost:8001/chat",
            "bm25_enriched",
            str(eval_file),
            str(tmp_path / "out2.json"),
        )


def test_bm25_recency_weighted_boosts_turn3_over_history():
    tools = _sanitized_tools()
    history = [
        {"role": "user", "content": "Investigate the cloud cost spike across ECS services."},
        {"role": "user", "content": "Inspect ECS services and Lambda functions in cloud."},
    ]
    turn3_query = "Send a message to the Slack channel."

    flat_router = BM25Router(tools, recency_weighted=False)
    recency_router = BM25Router(tools, recency_weighted=True)

    flat_names = [t["function"]["name"] for t in flat_router.select_tools(turn3_query, history, 180)]
    recency_names = [
        t["function"]["name"] for t in recency_router.select_tools(turn3_query, history, 180)
    ]

    assert recency_names.index("slack_send_message") < flat_names.index("slack_send_message")
    assert "slack_send_message" in recency_names[:5]


def test_vector_recency_weighted_single_batch_and_weighting(tmp_path):
    tools = _sanitized_tools()
    client = _FakeOpenAIClient()
    cache_file = tmp_path / "recency_vec_cache.json"

    router = VectorRouter(
        tools,
        client=client,
        cache_path=cache_file,
        recency_weighted=True,
    )
    # 1 call during init to embed 180 tools.
    assert len(client.embeddings.calls) == 1

    history = [
        {"role": "user", "content": "Check GitHub pull request repo workflow PR"},
        {"role": "user", "content": "Check GitHub pull request repo workflow PR"},
    ]
    selected = router.select_tools("Send a Slack DM message", history=history, top_k=5)

    # Exactly 1 batched embeddings.create call for the query with 2 inputs: [curr, context].
    assert len(client.embeddings.calls) == 2
    batch_inputs = client.embeddings.calls[1][1]
    assert len(batch_inputs) == 2
    assert batch_inputs[0] == "Send a Slack DM message"
    assert "GitHub pull request" in batch_inputs[1]

    # Current turn (Slack) outweighs prior heavy GitHub history.
    assert all(t["function"]["name"].startswith("slack_") for t in selected)


def test_hybrid_rrf_propagates_recency_weighted(tmp_path):
    tools = _sanitized_tools()
    client = _FakeOpenAIClient()
    cache_file = tmp_path / "hybrid_recency_cache.json"

    hybrid = HybridRRFRouter(
        tools,
        client=client,
        cache_path=cache_file,
        recency_weighted=True,
    )
    assert hybrid.recency_weighted is True
    assert hybrid.bm25_router.recency_weighted is True
    assert hybrid.vector_router.recency_weighted is True

    settings = Settings(
        openai_api_key="test",
        openai_model="gpt-4o-mini",
        embedding_model="text-embedding-3-small",
        mock_server_url="http://localhost:8000",
        router_strategy="hybrid_rrf",
        top_k=15,
        port=8001,
        recency_weighted_routing=True,
    )
    from_factory = create_router(
        "hybrid_rrf",
        tools,
        settings=settings,
        client=client,
        cache_path=cache_file,
    )
    assert isinstance(from_factory, HybridRRFRouter)
    assert from_factory.bm25_router.recency_weighted is True
    assert from_factory.vector_router.recency_weighted is True


def test_create_router_factory(tmp_path):
    tools = _sanitized_tools()
    client = _FakeOpenAIClient()
    llm_client = _FakeLLMClient()
    assert isinstance(create_router("bm25", tools), BM25Router)
    assert isinstance(create_router("grep_discovery", tools), GrepDiscoveryRouter)
    assert isinstance(create_router("passthrough", tools), PassthroughRouter)
    assert isinstance(
        create_router(
            "vector",
            tools,
            client=client,
            cache_path=tmp_path / "cache.json",
        ),
        VectorRouter,
    )
    assert isinstance(
        create_router(
            "hybrid_rrf",
            tools,
            client=client,
            cache_path=tmp_path / "cache.json",
        ),
        HybridRRFRouter,
    )
    assert isinstance(
        create_router(
            "llm_selector",
            tools,
            client=llm_client,
            cache_path=tmp_path / "summaries.json",
        ),
        LLMSelectorRouter,
    )

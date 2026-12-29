"""Dense vector embedding tool routing strategy."""
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from openai import OpenAI

from orchestrator.routers.base import BaseRouter


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a 1D vector or 2D row-major matrix of vectors."""
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    safe_norms = np.where(norms == 0, 1.0, norms)
    return vectors / safe_norms


def _tool_text(tool: dict[str, Any]) -> str:
    fn = tool.get("function", {})
    name = fn.get("name", "")
    description = fn.get("description", "")
    return f"{name} ({name.replace('_', ' ')}): {description}"


def _content_hash(texts: list[str]) -> str:
    """Compute a deterministic SHA-256 hash over ordered tool texts."""
    encoded = json.dumps(texts, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class VectorRouter(BaseRouter):
    """Selects tools by cosine similarity over dense OpenAI embeddings."""

    def __init__(
        self,
        tools: list[dict[str, Any]],
        client: OpenAI | None = None,
        model: str = "text-embedding-3-small",
        cache_path: str | Path = "data/tool_embeddings_cache.json",
        api_key: str | None = None,
        recency_weighted: bool = False,
    ) -> None:
        super().__init__(tools)
        self._client = client
        self._api_key = api_key
        self.model = model
        self.cache_path = Path(cache_path)
        self.recency_weighted = recency_weighted
        self._matrix: np.ndarray = np.empty((0, 0), dtype=np.float32)

        if self.tools:
            self._matrix = self._load_or_build_embeddings()

    @property
    def client(self) -> OpenAI:
        if self._client is None:
            self._client = OpenAI(api_key=self._api_key or None)
        return self._client

    def _tool_names(self) -> list[str]:
        return [tool.get("function", {}).get("name", "") for tool in self.tools]

    def _try_load_cache(
        self, expected_names: list[str], expected_hash: str
    ) -> np.ndarray | None:
        if not self.cache_path.exists():
            return None
        try:
            payload = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

        if (
            payload.get("model") != self.model
            or payload.get("tool_names") != expected_names
            or payload.get("content_hash") != expected_hash
            or not isinstance(payload.get("embeddings"), list)
            or len(payload["embeddings"]) != len(expected_names)
        ):
            return None

        matrix = np.asarray(payload["embeddings"], dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(expected_names):
            return None
        return _l2_normalize(matrix)

    def _save_cache(
        self, tool_names: list[str], content_hash: str, matrix: np.ndarray
    ) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self.model,
            "tool_names": tool_names,
            "content_hash": content_hash,
            "embeddings": matrix.tolist(),
        }
        self.cache_path.write_text(json.dumps(payload), encoding="utf-8")

    def _load_or_build_embeddings(self) -> np.ndarray:
        tool_names = self._tool_names()
        texts = [_tool_text(tool) for tool in self.tools]
        content_hash = _content_hash(texts)
        cached = self._try_load_cache(tool_names, content_hash)
        if cached is not None:
            return cached

        response = self.client.embeddings.create(model=self.model, input=texts)
        ordered = sorted(response.data, key=lambda item: item.index)
        matrix = np.asarray([item.embedding for item in ordered], dtype=np.float32)
        normalized = _l2_normalize(matrix)
        self._save_cache(tool_names, content_hash, normalized)
        return normalized

    def select_tools(
        self,
        query: str,
        history: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        if top_k <= 0 or not self.tools or self._matrix.size == 0:
            return []

        recent_user_msgs = [
            msg["content"]
            for msg in history
            if msg.get("role") == "user" and isinstance(msg.get("content"), str)
        ][-2:]
        context_query = " ".join([*recent_user_msgs, query]).strip()
        curr_query = query.strip()
        if not context_query:
            return self.tools[:top_k]

        if self.recency_weighted and recent_user_msgs and curr_query:
            response = self.client.embeddings.create(
                model=self.model, input=[curr_query, context_query]
            )
            ordered = sorted(response.data, key=lambda item: item.index)
            vec_curr = _l2_normalize(np.asarray(ordered[0].embedding, dtype=np.float32))
            vec_ctx = _l2_normalize(np.asarray(ordered[1].embedding, dtype=np.float32))
            scores = 0.75 * (self._matrix @ vec_curr) + 0.25 * (self._matrix @ vec_ctx)
        else:
            response = self.client.embeddings.create(model=self.model, input=[context_query])
            query_vec = _l2_normalize(np.asarray(response.data[0].embedding, dtype=np.float32))
            scores = self._matrix @ query_vec

        ranked_indices = sorted(
            range(len(self.tools)),
            key=lambda idx: float(scores[idx]),
            reverse=True,
        )
        return [self.tools[idx] for idx in ranked_indices[:top_k]]

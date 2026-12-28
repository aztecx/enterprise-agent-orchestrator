"""Configuration loaded from environment variables and .env."""
import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the orchestrator service."""

    openai_api_key: str
    openai_model: str
    embedding_model: str
    mock_server_url: str
    router_strategy: str
    top_k: int
    port: int


def load_settings() -> Settings:
    """Load settings from .env and process environment."""
    load_dotenv()
    return Settings(
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
        mock_server_url=os.getenv("MOCK_SERVER_URL", "http://localhost:8000").rstrip("/"),
        router_strategy=os.getenv("ROUTER_STRATEGY", "passthrough"),
        top_k=int(os.getenv("TOP_K", "15")),
        port=int(os.getenv("ORCHESTRATOR_PORT", "8001")),
    )

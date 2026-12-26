"""Configuration loading and validation for production-rag-example."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

from dotenv import dotenv_values

_VALID_PROVIDERS = frozenset({"fake", "ollama", "openai"})
DEFAULT_CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_VALID_RERANKERS = frozenset({"none", "lexical", "ollama", "cross-encoder"})


class ConfigError(ValueError):
    """Raised when production RAG configuration is invalid."""


class ProviderError(RuntimeError):
    """Raised when an external LLM/embedding/reranker provider fails or is missing."""


def _validate_url(raw: str, env_name: str) -> str:
    cleaned = raw.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.username is not None or parsed.password is not None:
        raise ConfigError(
            f"Invalid {env_name}: embedded URL credentials are not allowed (credentials redacted)."
        )
    try:
        parsed.port
    except ValueError:
        raise ConfigError(f"Invalid {env_name}: the port must be a number from 0 to 65535.") from None
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ConfigError(
            f"Invalid {env_name}: must be an http:// or https:// URL with a valid host."
        )
    return cleaned


@dataclass(frozen=True)
class Settings:
    provider: str = "fake"
    docs_dir: Path = Path("data/docs")
    index_dir: Path = Path(".index")
    traces_file: Path = Path("traces/rag_traces.jsonl")
    reranker: str = "lexical"
    cross_encoder_model: str = DEFAULT_CROSS_ENCODER_MODEL
    temperature: float = 0.1
    top_k_retrieve: int = 8
    top_k_final: int = 3
    timeout_seconds: float = 60.0
    ollama_base_url: str = "http://127.0.0.1:11434"
    chat_model: str = "qwen2.5:3b"
    embed_model: str = "nomic-embed-text"
    rerank_model: str = "qwen2.5:3b"
    openai_api_key: str | None = field(default=None, repr=False)
    openai_base_url: str | None = None
    langfuse_host: str | None = None
    langfuse_public_key: str | None = field(default=None, repr=False)
    langfuse_secret_key: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.provider not in _VALID_PROVIDERS:
            raise ConfigError(f"Invalid RAG_PROVIDER={self.provider!r}. Expected one of {sorted(_VALID_PROVIDERS)}.")
        if self.reranker not in _VALID_RERANKERS:
            raise ConfigError(f"Invalid RAG_RERANKER={self.reranker!r}. Expected one of {sorted(_VALID_RERANKERS)}.")
        if self.top_k_retrieve <= 0:
            raise ConfigError(f"Invalid RAG_TOP_K_RETRIEVE={self.top_k_retrieve}. Must be > 0.")
        if self.top_k_final <= 0:
            raise ConfigError(f"Invalid RAG_TOP_K_FINAL={self.top_k_final}. Must be > 0.")
        if not math.isfinite(self.temperature) or not 0.0 <= self.temperature <= 2.0:
            raise ConfigError(f"Invalid RAG_TEMPERATURE={self.temperature!r}. Must be between 0 and 2.")
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ConfigError(f"Invalid RAG_TIMEOUT_SECONDS={self.timeout_seconds!r}. Must be finite > 0.")
        object.__setattr__(self, "ollama_base_url", _validate_url(self.ollama_base_url, "OLLAMA_BASE_URL"))
        if self.openai_base_url:
            object.__setattr__(self, "openai_base_url", _validate_url(self.openai_base_url, "OPENAI_BASE_URL"))
        if self.langfuse_host:
            object.__setattr__(self, "langfuse_host", _validate_url(self.langfuse_host, "LANGFUSE_HOST"))


def _get(env: dict[str, str], name: str, default: str = "") -> str:
    return env.get(name, default).strip()


def _parse_int(env: dict[str, str], name: str, default: int) -> int:
    raw = _get(env, name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"Invalid integer for {name}={raw!r}.") from exc


def _parse_float(env: dict[str, str], name: str, default: float, *, allow_zero: bool = False) -> float:
    raw = _get(env, name)
    if not raw:
        return default
    try:
        val = float(raw)
    except ValueError as exc:
        raise ConfigError(f"Invalid float for {name}={raw!r}.") from exc
    if not math.isfinite(val) or val < 0 or (val == 0 and not allow_zero):
        raise ConfigError(f"Invalid {name}={raw!r}. Must be finite {'>=' if allow_zero else '>'} 0.")
    return val


def load_settings(env_file: Path | None = None) -> Settings:
    """Load settings from optional `.env` and process env without mutating `os.environ`."""
    if env_file is not None:
        target = env_file
    else:
        override = os.getenv("RAG_ENV_FILE", "").strip()
        target = Path(override) if override else Path(".env")

    merged: dict[str, str] = {}
    if target.is_file():
        for k, v in dotenv_values(target).items():
            if v is not None:
                merged[k] = v
    merged.update(os.environ)

    provider = (_get(merged, "RAG_PROVIDER", "fake") or "fake").lower()
    default_chat = "gpt-4o-mini" if provider == "openai" else "qwen2.5:3b"
    default_embed = "text-embedding-3-small" if provider == "openai" else "nomic-embed-text"

    chat_model = _get(merged, "RAG_CHAT_MODEL") or default_chat
    # The Ollama reranker always calls Ollama, so an OpenAI chat model name must not reach it
    default_rerank = "qwen2.5:3b" if provider == "openai" else chat_model

    return Settings(
        provider=provider,
        docs_dir=Path(_get(merged, "RAG_DOCS_DIR") or "data/docs"),
        index_dir=Path(_get(merged, "RAG_INDEX_DIR") or ".index"),
        traces_file=Path(_get(merged, "RAG_TRACES_FILE") or "traces/rag_traces.jsonl"),
        reranker=(_get(merged, "RAG_RERANKER", "lexical") or "lexical").lower(),
        cross_encoder_model=_get(merged, "RAG_CROSS_ENCODER_MODEL") or DEFAULT_CROSS_ENCODER_MODEL,
        temperature=_parse_float(merged, "RAG_TEMPERATURE", 0.1, allow_zero=True),
        top_k_retrieve=_parse_int(merged, "RAG_TOP_K_RETRIEVE", 8),
        top_k_final=_parse_int(merged, "RAG_TOP_K_FINAL", 3),
        timeout_seconds=_parse_float(merged, "RAG_TIMEOUT_SECONDS", 60.0),
        ollama_base_url=_get(merged, "OLLAMA_BASE_URL", "http://127.0.0.1:11434") or "http://127.0.0.1:11434",
        chat_model=chat_model,
        embed_model=_get(merged, "RAG_EMBED_MODEL", default_embed) or default_embed,
        rerank_model=_get(merged, "RAG_RERANK_MODEL") or default_rerank,
        openai_api_key=_get(merged, "OPENAI_API_KEY") or None,
        openai_base_url=_get(merged, "OPENAI_BASE_URL") or None,
        langfuse_host=_get(merged, "LANGFUSE_HOST") or None,
        langfuse_public_key=_get(merged, "LANGFUSE_PUBLIC_KEY") or None,
        langfuse_secret_key=_get(merged, "LANGFUSE_SECRET_KEY") or None,
    )

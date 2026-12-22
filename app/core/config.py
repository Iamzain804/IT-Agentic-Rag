"""Centralized, type-safe runtime configuration for Nova Retail IT Support Co-Pilot."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or a local .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # Application & Server
    APP_NAME: str = Field(default="Nova Retail IT Support Co-Pilot", min_length=1)
    APP_ENV: Literal["development", "staging", "production"] = "development"
    HOST: str = Field(default="0.0.0.0", min_length=1)
    PORT: int = Field(default=8080, ge=1, le=65535)
    LOG_LEVEL: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    ADMIN_API_KEY: SecretStr = Field(default=SecretStr("change-me-local-admin-key"))

    # Free-Tier Tiered LLM Routing
    GROQ_API_KEY: SecretStr = Field(default=SecretStr(""))
    GROQ_FAST_MODEL: str = Field(default="llama-3.1-8b-instant", min_length=1)
    GROQ_PRIMARY_MODEL: str = Field(default="llama-3.3-70b-versatile", min_length=1)
    GEMINI_API_KEY: SecretStr = Field(default=SecretStr(""))
    GEMINI_PRIMARY_MODEL: str = Field(default="gemini-2.5-flash", min_length=1)
    OLLAMA_BASE_URL: str = Field(default="http://localhost:11434", min_length=1)
    OLLAMA_FALLBACK_MODEL: str = Field(default="qwen2.5:3b", min_length=1)
    ENABLE_OLLAMA_FALLBACK: bool = False

    # Embeddings & Pinecone Vector Store
    EMBEDDING_MODEL_NAME: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        min_length=1,
    )
    EMBEDDING_DIMENSION: int = Field(default=384, ge=64, le=4096)
    PINECONE_API_KEY: SecretStr = Field(default=SecretStr(""))
    PINECONE_INDEX_NAME: str = Field(default="fde-it-support-rag", min_length=1)
    PINECONE_NAMESPACE: str = Field(default="company_it_kb", min_length=1)
    RETRIEVAL_TOP_K: int = Field(default=4, ge=1, le=20)
    KB_HIGH_CONFIDENCE_THRESHOLD: float = Field(default=0.82, ge=0.0, le=1.0)

    # Web Search Fallback (Tavily Free Tier)
    TAVILY_API_KEY: SecretStr = Field(default=SecretStr(""))
    TAVILY_MAX_RESULTS: int = Field(default=5, ge=1, le=20)

    # Observability (LangFuse Free Tier)
    LANGFUSE_PUBLIC_KEY: str = ""
    LANGFUSE_SECRET_KEY: SecretStr = Field(default=SecretStr(""))
    LANGFUSE_HOST: str = Field(default="https://cloud.langfuse.com", min_length=1)
    ENABLE_LANGFUSE: bool = False

    # Latency Budgets, Guardrails & Loop Caps
    LLM_TIMEOUT_SECONDS: float = Field(default=8.0, gt=0.5, le=60.0)
    PINECONE_TIMEOUT_SECONDS: float = Field(default=3.0, gt=0.5, le=30.0)
    TAVILY_TIMEOUT_SECONDS: float = Field(default=4.0, gt=0.5, le=30.0)
    MAX_VERIFIER_RETRIES: int = Field(default=2, ge=0, le=3)
    MAX_TOOL_CALLS_PER_TURN: int = Field(default=6, ge=1, le=20)
    RATE_LIMIT_REQUESTS_PER_MINUTE: int = Field(default=30, ge=1, le=600)
    EVAL_PASS_THRESHOLD: float = Field(default=0.95, ge=0.5, le=1.0)

    # Persistence Paths
    AUDIT_DB_PATH: str = Field(default="data/audit.db", min_length=1)
    STORE_SYNC_DB_PATH: str = Field(default="data/store_memory.db", min_length=1)
    SEMANTIC_CACHE_TTL_SECONDS: int = Field(default=3600, ge=0)

    @staticmethod
    def _has_secret(value: SecretStr) -> bool:
        return bool(value.get_secret_value().strip())

    @property
    def is_groq_configured(self) -> bool:
        """Return True when a non-empty Groq API key is present."""
        return self._has_secret(self.GROQ_API_KEY)

    @property
    def is_gemini_configured(self) -> bool:
        """Return True when a non-empty Gemini API key is present."""
        return self._has_secret(self.GEMINI_API_KEY)

    @property
    def is_pinecone_configured(self) -> bool:
        """Return True when a non-empty Pinecone API key is present."""
        return self._has_secret(self.PINECONE_API_KEY)

    @property
    def is_tavily_configured(self) -> bool:
        """Return True when a non-empty Tavily API key is present."""
        return self._has_secret(self.TAVILY_API_KEY)

    @property
    def is_langfuse_ready(self) -> bool:
        """Return True when LangFuse is enabled and both keys are configured."""
        return (
            self.ENABLE_LANGFUSE
            and bool(self.LANGFUSE_PUBLIC_KEY.strip())
            and self._has_secret(self.LANGFUSE_SECRET_KEY)
        )

    def safe_summary(self) -> dict[str, object]:
        """Return non-sensitive runtime configuration and readiness flags."""
        return {
            "app_name": self.APP_NAME,
            "app_env": self.APP_ENV,
            "host": self.HOST,
            "port": self.PORT,
            "log_level": self.LOG_LEVEL,
            "groq_fast_model": self.GROQ_FAST_MODEL,
            "groq_primary_model": self.GROQ_PRIMARY_MODEL,
            "gemini_primary_model": self.GEMINI_PRIMARY_MODEL,
            "ollama_fallback_model": self.OLLAMA_FALLBACK_MODEL,
            "ollama_fallback_enabled": self.ENABLE_OLLAMA_FALLBACK,
            "embedding_model": self.EMBEDDING_MODEL_NAME,
            "embedding_dimension": self.EMBEDDING_DIMENSION,
            "pinecone_index_name": self.PINECONE_INDEX_NAME,
            "pinecone_namespace": self.PINECONE_NAMESPACE,
            "retrieval_top_k": self.RETRIEVAL_TOP_K,
            "kb_high_confidence_threshold": self.KB_HIGH_CONFIDENCE_THRESHOLD,
            "tavily_max_results": self.TAVILY_MAX_RESULTS,
            "langfuse_host": self.LANGFUSE_HOST,
            "llm_timeout_seconds": self.LLM_TIMEOUT_SECONDS,
            "pinecone_timeout_seconds": self.PINECONE_TIMEOUT_SECONDS,
            "tavily_timeout_seconds": self.TAVILY_TIMEOUT_SECONDS,
            "max_verifier_retries": self.MAX_VERIFIER_RETRIES,
            "max_tool_calls_per_turn": self.MAX_TOOL_CALLS_PER_TURN,
            "rate_limit_requests_per_minute": self.RATE_LIMIT_REQUESTS_PER_MINUTE,
            "eval_pass_threshold": self.EVAL_PASS_THRESHOLD,
            "audit_db_path": self.AUDIT_DB_PATH,
            "store_sync_db_path": self.STORE_SYNC_DB_PATH,
            "semantic_cache_ttl_seconds": self.SEMANTIC_CACHE_TTL_SECONDS,
            "groq_ready": self.is_groq_configured,
            "gemini_ready": self.is_gemini_configured,
            "pinecone_ready": self.is_pinecone_configured,
            "tavily_ready": self.is_tavily_configured,
            "langfuse_ready": self.is_langfuse_ready,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached Settings singleton instance."""
    return Settings()


settings = get_settings()

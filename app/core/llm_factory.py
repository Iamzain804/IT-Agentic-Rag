"""Unified free-tier multi-provider LLM factory with tiered routing and failover."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.guardrails.middleware import StageTimeoutError, run_with_timeout

logger = get_logger(__name__)

ModelTier = Literal["fast", "primary", "local"]
ProviderName = Literal["groq", "gemini", "ollama"]


class LLMProviderUnavailableError(RuntimeError):
    """Raised when a requested LLM provider is unconfigured or missing its SDK."""


class AllLLMProvidersFailedError(RuntimeError):
    """Raised when every provider in a tier fallback chain fails or times out."""


class LLMCallResult(BaseModel):
    """Normalized result returned by an async LLM invocation with failover."""

    content: str
    provider: ProviderName
    model: str
    tier: ModelTier
    latency_ms: float = Field(ge=0.0)
    used_fallback: bool = False


def get_fallback_chain(
    tier: ModelTier,
    settings: Settings | None = None,
) -> list[ProviderName]:
    """Return the ordered provider failover chain for the requested model tier."""
    cfg = settings or get_settings()
    if tier == "fast":
        chain: list[ProviderName] = ["groq", "gemini"]
    elif tier == "primary":
        chain = ["gemini", "groq"]
    elif tier == "local":
        return ["ollama"]
    else:
        raise ValueError(f"Unsupported model tier: {tier!r}")

    if cfg.ENABLE_OLLAMA_FALLBACK:
        chain.append("ollama")
    return chain


def resolve_model_name(
    provider: ProviderName,
    tier: ModelTier,
    settings: Settings | None = None,
) -> str:
    """Resolve the concrete model identifier for a provider and routing tier."""
    cfg = settings or get_settings()
    if provider == "groq":
        return cfg.GROQ_FAST_MODEL if tier == "fast" else cfg.GROQ_PRIMARY_MODEL
    if provider == "gemini":
        return cfg.GEMINI_PRIMARY_MODEL
    if provider == "ollama":
        return cfg.OLLAMA_FALLBACK_MODEL
    raise ValueError(f"Unsupported LLM provider: {provider!r}")


def build_chat_model(
    provider: ProviderName,
    tier: ModelTier = "primary",
    temperature: float = 0.0,
    settings: Settings | None = None,
) -> Any:
    """Lazily instantiate a LangChain chat model for the given provider and tier."""
    cfg = settings or get_settings()
    model_name = resolve_model_name(provider, tier, cfg)

    if provider == "groq":
        if not cfg.is_groq_configured:
            raise LLMProviderUnavailableError("Groq API key is not configured.")
        try:
            from langchain_groq import ChatGroq
        except ImportError as exc:
            raise LLMProviderUnavailableError("langchain-groq package is not installed.") from exc
        return ChatGroq(
            api_key=cfg.GROQ_API_KEY.get_secret_value(),
            model=model_name,
            temperature=temperature,
            timeout=cfg.LLM_TIMEOUT_SECONDS,
            max_retries=1,
        )

    if provider == "gemini":
        if not cfg.is_gemini_configured:
            raise LLMProviderUnavailableError("Gemini API key is not configured.")
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as exc:
            raise LLMProviderUnavailableError(
                "langchain-google-genai package is not installed."
            ) from exc
        return ChatGoogleGenerativeAI(
            google_api_key=cfg.GEMINI_API_KEY.get_secret_value(),
            model=model_name,
            temperature=temperature,
            timeout=cfg.LLM_TIMEOUT_SECONDS,
            max_retries=1,
        )

    if provider == "ollama":
        try:
            from langchain_ollama import ChatOllama
        except ImportError as exc:
            raise LLMProviderUnavailableError("langchain-ollama package is not installed.") from exc
        return ChatOllama(
            base_url=cfg.OLLAMA_BASE_URL,
            model=model_name,
            temperature=temperature,
            client_kwargs={"timeout": cfg.LLM_TIMEOUT_SECONDS},
        )

    raise LLMProviderUnavailableError(f"Unsupported LLM provider: {provider!r}")


def get_chat_model(
    tier: ModelTier = "primary",
    temperature: float = 0.0,
    settings: Settings | None = None,
) -> tuple[Any, ProviderName, str]:
    """Return the first available (model, provider, model_name) for the tier."""
    cfg = settings or get_settings()
    errors: list[str] = []

    for provider in get_fallback_chain(tier, cfg):
        model_name = resolve_model_name(provider, tier, cfg)
        try:
            model = build_chat_model(
                provider,
                tier=tier,
                temperature=temperature,
                settings=cfg,
            )
            return model, provider, model_name
        except LLMProviderUnavailableError as exc:
            errors.append(f"{provider}: {exc}")

    raise AllLLMProvidersFailedError(
        f"No available LLM providers for tier '{tier}': {'; '.join(errors)}"
    )


def _extract_content_text(content: Any) -> str:
    """Normalize string or block-list AIMessage content into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            elif hasattr(item, "text"):
                parts.append(str(item.text))
            else:
                parts.append(str(item))
        return "\n".join(part for part in parts if part)
    return "" if content is None else str(content)


async def ainvoke_with_fallback(
    messages: Any,
    tier: ModelTier = "primary",
    temperature: float = 0.0,
    timeout_seconds: float | None = None,
    model_builder: Callable[..., Any] | None = None,
) -> LLMCallResult:
    """Invoke an LLM asynchronously across the tier fallback chain with strict timeouts."""
    cfg = get_settings()
    timeout = timeout_seconds if timeout_seconds is not None else cfg.LLM_TIMEOUT_SECONDS
    builder = model_builder or build_chat_model
    chain = get_fallback_chain(tier, cfg)
    errors: list[str] = []

    for idx, provider in enumerate(chain):
        model_name = resolve_model_name(provider, tier, cfg)
        used_fallback = idx > 0
        try:
            model = builder(
                provider,
                tier=tier,
                temperature=temperature,
                settings=cfg,
            )
            response, elapsed_ms = await run_with_timeout(
                model.ainvoke(messages),
                timeout_seconds=timeout,
                stage_name=f"llm_{provider}",
            )
            latency_ms = round(elapsed_ms, 2)
            text = _extract_content_text(getattr(response, "content", response))

            logger.info(
                "LLM invocation completed",
                extra={
                    "stage": "llm_invoke",
                    "latency_ms": latency_ms,
                    "metadata": {
                        "provider": provider,
                        "model": model_name,
                        "tier": tier,
                        "used_fallback": used_fallback,
                    },
                },
            )
            return LLMCallResult(
                content=text,
                provider=provider,
                model=model_name,
                tier=tier,
                latency_ms=latency_ms,
                used_fallback=used_fallback,
            )
        except (LLMProviderUnavailableError, StageTimeoutError, Exception) as exc:
            errors.append(f"{provider}: {exc}")
            logger.warning(
                "LLM provider failed; failing over to next candidate",
                extra={
                    "stage": "llm_fallback",
                    "metadata": {
                        "provider": provider,
                        "model": model_name,
                        "tier": tier,
                        "error": str(exc),
                    },
                },
            )

    raise AllLLMProvidersFailedError(
        f"All LLM providers failed for tier '{tier}': {'; '.join(errors)}"
    )


def provider_routing_summary() -> dict[str, Any]:
    """Return non-secret tiered routing chains, resolved models, and readiness flags."""
    cfg = get_settings()
    tiers: tuple[ModelTier, ...] = ("fast", "primary", "local")
    summary: dict[str, Any] = {}
    for tier in tiers:
        chain = get_fallback_chain(tier, cfg)
        summary[tier] = {
            "chain": chain,
            "models": {
                provider: resolve_model_name(provider, tier, cfg) for provider in chain
            },
        }
    summary["readiness"] = {
        "groq_ready": cfg.is_groq_configured,
        "gemini_ready": cfg.is_gemini_configured,
        "ollama_fallback_enabled": cfg.ENABLE_OLLAMA_FALLBACK,
    }
    return summary

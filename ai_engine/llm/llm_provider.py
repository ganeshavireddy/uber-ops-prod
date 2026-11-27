"""Centralized LLM provider abstraction with retries, timeouts, token tracking, and safe fallbacks."""

import os
import time
from typing import Any, Dict, List, Optional
from pydantic import BaseModel

from backend.core.config import get_settings
from backend.core.logging_config import logger


class LLMCallResult(BaseModel):
    content: str
    provider: str
    model: str
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    used_fallback: bool = False
    error: Optional[str] = None


class LLMProvider:
    """Configurable LLM client supporting Groq (primary) with retry, timeout, and fallback."""

    def __init__(
        self,
        provider: Optional[str] = None,
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout_seconds: float = 15.0,
        max_retries: int = 2,
    ) -> None:
        settings = get_settings()
        self.provider = (provider or settings.llm_provider or "groq").lower()
        self.model_name = model_name or settings.llm_model or "llama-3.3-70b-versatile"
        self.api_key = (api_key if api_key is not None else os.getenv("GROQ_API_KEY", settings.groq_api_key)).strip()
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries

    def is_configured(self) -> bool:
        return bool(self.api_key) and "paste" not in self.api_key.lower() and "your_" not in self.api_key.lower()

    @staticmethod
    def _estimate_cost(total_tokens: int) -> float:
        # Approximate blended Groq Llama 3.3 70B pricing (~$0.69 / 1M tokens)
        return round((total_tokens / 1_000_000.0) * 0.69, 6)

    def invoke(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
        fallback_text: Optional[str] = None,
    ) -> LLMCallResult:
        start = time.perf_counter()
        if not self.is_configured():
            latency = round((time.perf_counter() - start) * 1000.0, 2)
            return LLMCallResult(
                content=fallback_text or "LLM provider not configured; returning grounded telemetry fallback.",
                provider=self.provider,
                model=self.model_name,
                latency_ms=latency,
                used_fallback=True,
                error="GROQ_API_KEY missing or placeholder",
            )

        last_err: Optional[str] = None
        for attempt in range(self.max_retries + 1):
            try:
                from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
                from langchain_groq import ChatGroq

                lc_messages = []
                for m in messages:
                    role = m.get("role", "user")
                    txt = m.get("content", "")
                    if role == "system":
                        lc_messages.append(SystemMessage(content=txt))
                    elif role == "assistant":
                        lc_messages.append(AIMessage(content=txt))
                    else:
                        lc_messages.append(HumanMessage(content=txt))

                client = ChatGroq(
                    temperature=temperature,
                    groq_api_key=self.api_key,
                    model_name=self.model_name,
                    timeout=self.timeout_seconds,
                    max_retries=0,
                )
                resp = client.invoke(lc_messages)
                latency = round((time.perf_counter() - start) * 1000.0, 2)
                usage = getattr(resp, "response_metadata", {}).get("token_usage", {}) or {}
                prompt_tok = int(usage.get("prompt_tokens", 0))
                comp_tok = int(usage.get("completion_tokens", 0))
                tot_tok = int(usage.get("total_tokens", prompt_tok + comp_tok))
                if tot_tok == 0:
                    # Fallback char-based estimate if metadata absent
                    tot_tok = max(1, (sum(len(m.get("content", "")) for m in messages) + len(resp.content)) // 4)
                return LLMCallResult(
                    content=resp.content,
                    provider=self.provider,
                    model=self.model_name,
                    latency_ms=latency,
                    prompt_tokens=prompt_tok,
                    completion_tokens=comp_tok,
                    total_tokens=tot_tok,
                    estimated_cost_usd=self._estimate_cost(tot_tok),
                    used_fallback=False,
                )
            except Exception as exc:
                last_err = str(exc)
                logger.warning(f"LLM invoke attempt {attempt + 1} failed: {last_err}")
                if "401" in last_err or "invalid_api_key" in last_err.lower():
                    break
                if attempt < self.max_retries:
                    time.sleep(0.4 * (attempt + 1))

        latency = round((time.perf_counter() - start) * 1000.0, 2)
        return LLMCallResult(
            content=fallback_text or f"LLM fallback activated ({last_err}).",
            provider=self.provider,
            model=self.model_name,
            latency_ms=latency,
            used_fallback=True,
            error=last_err,
        )

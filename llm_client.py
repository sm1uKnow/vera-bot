"""
Lightweight, provider-agnostic LLM client with deterministic settings (temperature=0),
strict timeouts, and support for Gemini, OpenAI, Anthropic, Groq, DeepSeek, OpenRouter,
and Ollama. Uses httpx/urllib so no extra heavy SDKs are required.
"""

from __future__ import annotations

import json
import os
from typing import Any, Optional

import httpx


DEFAULT_MODELS = {
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-sonnet-20241022",
    "groq": "llama-3.3-70b-versatile",
    "deepseek": "deepseek-chat",
    "openrouter": "openai/gpt-4o-mini",
    "ollama": "llama3.1",
}


class LLMConfig:
    """Configuration loaded from environment variables."""

    def __init__(
        self,
        provider: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout_seconds: float = 8.0,
    ) -> None:
        raw_provider = (provider or os.getenv("LLM_PROVIDER", "")).strip().lower()
        self.api_key = (
            api_key
            or os.getenv("LLM_API_KEY", "")
            or os.getenv("GEMINI_API_KEY", "")
            or os.getenv("OPENAI_API_KEY", "")
            or os.getenv("ANTHROPIC_API_KEY", "")
            or os.getenv("GROQ_API_KEY", "")
            or os.getenv("DEEPSEEK_API_KEY", "")
            or os.getenv("OPENROUTER_API_KEY", "")
        ).strip()

        if not raw_provider:
            if os.getenv("GEMINI_API_KEY"):
                raw_provider = "gemini"
            elif os.getenv("OPENAI_API_KEY"):
                raw_provider = "openai"
            elif os.getenv("ANTHROPIC_API_KEY"):
                raw_provider = "anthropic"
            elif os.getenv("GROQ_API_KEY"):
                raw_provider = "groq"
            elif os.getenv("DEEPSEEK_API_KEY"):
                raw_provider = "deepseek"
            elif os.getenv("OPENROUTER_API_KEY"):
                raw_provider = "openrouter"
            elif os.getenv("OLLAMA_URL"):
                raw_provider = "ollama"

        self.provider = raw_provider
        self.model = (
            model
            or os.getenv("LLM_MODEL", "").strip()
            or DEFAULT_MODELS.get(self.provider, "")
        )
        self.ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
        self.timeout_seconds = float(os.getenv("LLM_TIMEOUT_SECONDS", str(timeout_seconds)))

    @property
    def enabled(self) -> bool:
        if not self.provider:
            return False
        if self.provider == "ollama":
            return True
        return bool(self.api_key)

    @property
    def display_model(self) -> str:
        if self.enabled:
            return f"{self.provider}/{self.model}"
        return "vera-grounded-hybrid-v1"


class LLMClient:
    """Async + sync deterministic LLM completion client."""

    def __init__(self, config: Optional[LLMConfig] = None) -> None:
        self.config = config or LLMConfig()

    @property
    def enabled(self) -> bool:
        return self.config.enabled

    def _build_request(self, system: str, prompt: str, max_tokens: int = 700) -> tuple[str, dict[str, str], dict[str, Any]]:
        p = self.config.provider
        m = self.config.model
        key = self.config.api_key

        if p == "gemini":
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={key}"
            headers = {"Content-Type": "application/json"}
            payload = {
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": 0.0,
                    "maxOutputTokens": max_tokens,
                    "responseMimeType": "application/json",
                },
            }
            return url, headers, payload

        if p == "anthropic":
            url = "https://api.anthropic.com/v1/messages"
            headers = {
                "x-api-key": key,
                "Content-Type": "application/json",
                "anthropic-version": "2023-06-01",
            }
            payload = {
                "model": m,
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "system": system,
                "messages": [{"role": "user", "content": prompt}],
            }
            return url, headers, payload

        if p == "ollama":
            url = f"{self.config.ollama_url}/api/chat"
            headers = {"Content-Type": "application/json"}
            payload = {
                "model": m,
                "stream": False,
                "format": "json",
                "options": {"temperature": 0.0},
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
            }
            return url, headers, payload

        # OpenAI-compatible providers: openai, groq, deepseek, openrouter
        endpoint_map = {
            "openai": "https://api.openai.com/v1/chat/completions",
            "groq": "https://api.groq.com/openai/v1/chat/completions",
            "deepseek": "https://api.deepseek.com/v1/chat/completions",
            "openrouter": "https://openrouter.ai/api/v1/chat/completions",
        }
        url = endpoint_map[p]
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        }
        if p == "openrouter":
            headers["HTTP-Referer"] = "https://magicpin.com"
        payload = {
            "model": m,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        }
        return url, headers, payload

    def _extract_text(self, data: dict[str, Any]) -> str:
        p = self.config.provider
        if p == "gemini":
            candidates = data.get("candidates") or []
            if not candidates:
                return ""
            parts = candidates[0].get("content", {}).get("parts", [])
            return "".join(part.get("text", "") for part in parts)
        if p == "anthropic":
            blocks = data.get("content") or []
            return "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        if p == "ollama":
            return data.get("message", {}).get("content", "")
        choices = data.get("choices") or []
        if not choices:
            return ""
        return choices[0].get("message", {}).get("content", "")

    @staticmethod
    def parse_json_object(raw: str) -> Optional[dict[str, Any]]:
        if not raw:
            return None
        raw = raw.strip()
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            pass
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(raw[start : end + 1])
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None
        return None

    async def complete_json_async(
        self, system: str, prompt: str, max_tokens: int = 700
    ) -> Optional[dict[str, Any]]:
        if not self.enabled:
            return None
        url, headers, payload = self._build_request(system, prompt, max_tokens=max_tokens)
        try:
            async with httpx.AsyncClient(timeout=self.config.timeout_seconds) as client:
                resp = await client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                text = self._extract_text(resp.json())
                return self.parse_json_object(text)
        except Exception:
            return None

    def complete_json_sync(
        self, system: str, prompt: str, max_tokens: int = 700
    ) -> Optional[dict[str, Any]]:
        if not self.enabled:
            return None
        url, headers, payload = self._build_request(system, prompt, max_tokens=max_tokens)
        try:
            with httpx.Client(timeout=self.config.timeout_seconds) as client:
                resp = client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                text = self._extract_text(resp.json())
                return self.parse_json_object(text)
        except Exception:
            return None

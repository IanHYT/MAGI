"""Backup Power failover router over free-tier OpenAI-compatible APIs (plus local Ollama)."""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    RateLimitError,
)


@dataclass
class Provider:
    name: str
    base_url: str
    api_key_env: str
    model: str
    cooldown_until: float = 0.0

    def api_key(self) -> str | None:
        if not self.api_key_env:
            return "ollama"  # local endpoints accept any non-empty key
        return os.environ.get(self.api_key_env) or None

    def configured(self) -> bool:
        return self.api_key() is not None


DEFAULT_PROVIDERS: list[Provider] = [
    Provider("groq", "https://api.groq.com/openai/v1", "GROQ_API_KEY", "llama-3.3-70b-versatile"),
    Provider("cerebras", "https://api.cerebras.ai/v1", "CEREBRAS_API_KEY", "llama-3.3-70b"),
    Provider("openrouter", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "qwen/qwen3-coder:free"),
    Provider("gemini", "https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY", "gemini-2.5-flash"),
    Provider("ollama", "http://localhost:11434/v1", "", os.environ.get("OLLAMA_MODEL", "qwen2.5-coder:7b")),
]


def load_providers(repo: Path | None = None) -> list[Provider]:
    """Load <repo>/.harness/backup_power.json if present, else return copies of DEFAULT_PROVIDERS."""
    if repo is not None:
        cfg = Path(repo) / ".harness" / "backup_power.json"
        if cfg.exists():
            data = json.loads(cfg.read_text(encoding="utf-8"))
            return [
                Provider(
                    name=item["name"],
                    base_url=item["base_url"],
                    api_key_env=item.get("api_key_env", ""),
                    model=item["model"],
                )
                for item in data
            ]
    return [Provider(p.name, p.base_url, p.api_key_env, p.model) for p in DEFAULT_PROVIDERS]


def _retry_after(err: Exception, default: float = 60.0) -> float:
    resp = getattr(err, "response", None)
    headers = getattr(resp, "headers", None) if resp is not None else None
    if headers:
        raw = headers.get("retry-after") or headers.get("Retry-After")
        if raw:
            try:
                return max(1.0, float(raw))
            except ValueError:
                pass
    return default


def _default_client_factory(provider: Provider, timeout: float) -> AsyncOpenAI:
    return AsyncOpenAI(
        base_url=provider.base_url,
        api_key=provider.api_key() or "",
        timeout=timeout,
        max_retries=0,
    )


def _extract_json_array(text: str) -> list[dict]:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\[.*\]", cleaned, re.DOTALL)
        if not match:
            raise ValueError(f"model did not return a JSON array: {text[:200]}")
        parsed = json.loads(match.group(0))
    if not isinstance(parsed, list):
        raise ValueError(f"expected JSON array, got {type(parsed).__name__}")
    out = []
    for item in parsed[:5]:
        if isinstance(item, dict) and str(item.get("title", "")).strip():
            out.append({
                "title": str(item["title"]).strip(),
                "description": str(item.get("description", "")).strip(),
            })
    if not out:
        raise ValueError(f"JSON array contained no valid subtasks: {text[:200]}")
    return out


class BackupPowerRouter:
    def __init__(
        self,
        providers: list[Provider] | None = None,
        client_factory: Callable[[Provider, float], AsyncOpenAI] | None = None,
    ):
        self.providers = providers if providers is not None else load_providers()
        self.client_factory = client_factory or _default_client_factory

    def available(self) -> list[tuple[Provider, bool, float]]:
        now = time.monotonic()
        return [(p, p.configured(), max(0.0, p.cooldown_until - now)) for p in self.providers]

    async def chat(
        self,
        messages: list[dict],
        system: str | None = None,
        max_tokens: int = 1024,
        timeout: float = 60,
    ) -> tuple[str, str]:
        full_messages = ([{"role": "system", "content": system}] if system else []) + list(messages)
        now = time.monotonic()
        errors: list[str] = []
        for p in self.providers:
            if not p.configured():
                errors.append(f"{p.name}: missing {p.api_key_env}")
                continue
            if p.cooldown_until > now:
                errors.append(f"{p.name}: cooldown ({p.cooldown_until - now:.0f}s left)")
                continue
            client = self.client_factory(p, timeout)
            try:
                resp = await client.chat.completions.create(
                    model=p.model,
                    messages=full_messages,
                    max_tokens=max_tokens,
                )
                text = (resp.choices[0].message.content or "").strip()
                return p.name, text
            except RateLimitError as e:
                wait = _retry_after(e, 60.0)
                p.cooldown_until = time.monotonic() + wait
                errors.append(f"{p.name}: 429 rate limited (cooldown {wait:.0f}s)")
            except APIStatusError as e:
                if e.status_code >= 500:
                    wait = _retry_after(e, 60.0)
                    p.cooldown_until = time.monotonic() + wait
                    errors.append(f"{p.name}: HTTP {e.status_code} (cooldown {wait:.0f}s)")
                else:
                    raise
            except (APITimeoutError, APIConnectionError) as e:
                p.cooldown_until = time.monotonic() + 60.0
                errors.append(f"{p.name}: {type(e).__name__} (cooldown 60s)")
            finally:
                close = getattr(client, "close", None)
                if close is not None:
                    res = close()
                    if hasattr(res, "__await__"):
                        await res
        raise RuntimeError("all backup power providers failed: " + "; ".join(errors))

    async def decompose(self, goal: str) -> tuple[str, list[dict]]:
        system = (
            "Break the software goal into at most 5 concrete, independent subtasks. "
            "Reply ONLY with a JSON array of objects, each with 'title' and 'description' string keys."
        )
        provider_name, text = await self.chat(
            [{"role": "user", "content": goal}],
            system=system,
            max_tokens=1024,
        )
        return provider_name, _extract_json_array(text)

    async def summarize_diff(self, stat: str, patch: str) -> tuple[str, str]:
        system = "Summarize this git diff concisely in plain text: key changes, risks, and anything needing review."
        body = f"STAT:\n{stat}\n\nDIFF:\n{patch[:6000]}"
        return await self.chat([{"role": "user", "content": body}], system=system, max_tokens=512)

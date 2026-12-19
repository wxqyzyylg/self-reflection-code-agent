"""OpenAI-compatible LLM client for NVIDIA NIM API with retry & token logging."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests


def load_dotenv(env_path: str | Path = ".env") -> dict[str, str]:
    """Load key=value pairs from a .env file without overriding existing env vars."""
    loaded: dict[str, str] = {}
    p = Path(env_path)
    if not p.exists():
        return loaded
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        loaded[k] = v
        if k not in os.environ:
            os.environ[k] = v
    return loaded


@dataclass
class LLMResponse:
    """Structured response metadata from a single chat completion call."""

    content: str
    reasoning_content: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    total_tokens: int
    latency_s: float
    retries: int
    http_status: int
    seed_accepted: bool
    api_error: str = ""


class NVIDIANIMClient:
    """Sequential non-streaming client for NVIDIA NIM OpenAI-compatible endpoint."""

    def __init__(
        self,
        api_base_url: str = "https://integrate.api.nvidia.com/v1/chat/completions",
        api_key: str | None = None,
        request_timeout_s: int = 60,
        request_spacing_s: float = 0.2,
        max_retries: int = 5,
    ) -> None:
        load_dotenv()
        key = api_key or os.environ.get("NVIDIA_API_KEY", "")
        if not key:
            raise RuntimeError("Missing NVIDIA_API_KEY in environment or .env file.")
        self._api_key = key
        self.api_base_url = api_base_url
        self.request_timeout_s = request_timeout_s
        self.request_spacing_s = request_spacing_s
        self.max_retries = max_retries
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            }
        )
        self._seed_supported: dict[str, bool] = {}

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 512,
        seed: int | None = 42,
    ) -> LLMResponse:
        """Send a non-streaming chat completion request with exponential backoff."""
        use_seed = seed is not None and self._seed_supported.get(model, True)
        retries = 0
        last_err = ""
        last_status = 0

        for attempt in range(self.max_retries + 1):
            payload: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": False,
            }
            if use_seed:
                payload["seed"] = seed

            t0 = time.perf_counter()
            try:
                resp = self.session.post(
                    self.api_base_url,
                    json=payload,
                    timeout=self.request_timeout_s,
                )
                latency_s = time.perf_counter() - t0
                last_status = resp.status_code

                # If endpoint rejects seed field with 400/422, disable seed for this model
                if resp.status_code in (400, 422) and use_seed and "seed" in resp.text.lower():
                    self._seed_supported[model] = False
                    use_seed = False
                    continue

                if resp.status_code in (429, 500, 502, 503, 504):
                    last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                    if attempt < self.max_retries:
                        retries += 1
                        backoff = min(30.0, (2 ** attempt) * 1.5)
                        time.sleep(backoff)
                        continue
                    return LLMResponse(
                        content="",
                        reasoning_content="",
                        finish_reason="api_error",
                        prompt_tokens=0,
                        completion_tokens=0,
                        reasoning_tokens=0,
                        total_tokens=0,
                        latency_s=latency_s,
                        retries=retries,
                        http_status=last_status,
                        seed_accepted=use_seed,
                        api_error=last_err,
                    )

                resp.raise_for_status()
                data = resp.json()
                choice = data["choices"][0]
                msg = choice.get("message") or {}
                usage = data.get("usage") or {}
                comp_details = usage.get("completion_tokens_details") or {}

                if self.request_spacing_s > 0:
                    time.sleep(self.request_spacing_s)

                return LLMResponse(
                    content=msg.get("content") or "",
                    reasoning_content=msg.get("reasoning_content") or "",
                    finish_reason=choice.get("finish_reason") or "",
                    prompt_tokens=int(usage.get("prompt_tokens") or 0),
                    completion_tokens=int(usage.get("completion_tokens") or 0),
                    reasoning_tokens=int(comp_details.get("reasoning_tokens") or 0),
                    total_tokens=int(usage.get("total_tokens") or 0),
                    latency_s=round(latency_s, 4),
                    retries=retries,
                    http_status=last_status,
                    seed_accepted=use_seed,
                    api_error="",
                )
            except requests.RequestException as exc:
                latency_s = time.perf_counter() - t0
                # Ensure no secret token can appear in exception string
                last_err = f"{type(exc).__name__}: {str(exc)[:200]}"
                if attempt < self.max_retries:
                    retries += 1
                    backoff = min(30.0, (2 ** attempt) * 1.5)
                    time.sleep(backoff)
                    continue

        return LLMResponse(
            content="",
            reasoning_content="",
            finish_reason="api_error",
            prompt_tokens=0,
            completion_tokens=0,
            reasoning_tokens=0,
            total_tokens=0,
            latency_s=0.0,
            retries=retries,
            http_status=last_status,
            seed_accepted=use_seed,
            api_error=last_err,
        )

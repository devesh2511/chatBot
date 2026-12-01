"""Streaming adapters for Groq, Gemini, and OmniRoute, with multi-key rate limiting.

Consumers should not touch keys or limits: read the keys with `load_provider_keys`
(env) and get a ready provider from `build_provider`. The returned object exposes
only `open_stream` / `chunks`; key rotation, per-key RPM budgets and fallback
happen inside.

Environment, per provider NAME in GROQ / GEMINI / OMNIROUTE:
  NAME_API_KEYS=keyA@15,keyB@30,keyC   ordered keys (priority first), key@rpm
  NAME_DEFAULT_RPM=15                  RPM for keys listed without @rpm
                                       (falls back to LLM_DEFAULT_RPM, then 15)
  NAME_API_KEY=key  [NAME_RPM=15]      single-key form (unthrottled without NAME_RPM)
"""

from __future__ import annotations

import json
import os
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from .core import ChatError
from .keypool import DEFAULT_RPM, KeyConfig, KeyPool, parse_keys

PROVIDERS = ("groq", "gemini", "omniroute")
RETRYABLE = {429, 500, 502, 503, 504}
BAD_KEY = {401, 403}
UNLIMITED_RPM = 10**9
DAILY_QUOTA_WAIT = 3600.0   # per-day quota spent / bad key: retry hourly, not every cooldown
MAX_MINUTE_WAIT = 120.0
OPEN_TIMEOUT = 5.0          # max wait to connect + receive response headers, per key
OPEN_BUDGET = 15.0          # max total time spent opening, across all keys
STREAM_TIMEOUT = 45.0       # max gap between chunks once the answer is streaming
SLOW_OPEN_COOLDOWN = 30.0   # rest a key this long after it failed to open in time


def _float(env, name: str, default: float) -> float:
    raw = (env.get(name) or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number") from None
    if value <= 0:
        raise ValueError(f"{name} must be greater than 0")
    return value


def _set_read_timeout(response, seconds: float) -> None:
    """Widen the socket timeout once headers arrived, so slow-but-alive streams survive."""
    try:
        response.fp.raw._sock.settimeout(seconds)
    except AttributeError:  # not a plain socket-backed response (tests, wrappers)
        pass


def _int(env, name: str, default: int) -> int:
    raw = (env.get(name) or "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer") from None


def load_provider_keys(provider: str, env) -> tuple[KeyConfig, ...]:
    """Read this provider's ordered API keys and per-key RPM limits from `env`."""
    if provider not in PROVIDERS:
        raise ValueError("LLM_PROVIDER must be groq, gemini, or omniroute")
    name = provider.upper()
    default = _int(env, f"{name}_DEFAULT_RPM", _int(env, "LLM_DEFAULT_RPM", DEFAULT_RPM))
    spec = (env.get(f"{name}_API_KEYS") or "").strip()
    if spec:
        return parse_keys(spec, default)
    single = (env.get(f"{name}_API_KEY") or "").strip()
    if not single:
        return ()
    return (KeyConfig(single, _int(env, f"{name}_RPM", UNLIMITED_RPM)),)


def build_provider(provider: str, model: str, keys, *, base_url: str = "", cache=None,
                   cooldown: float = 30.0) -> "HostedProvider":
    """The one entry point consumers need: keys (KeyConfig or (key, rpm)) in, provider out."""
    configs = [k if isinstance(k, KeyConfig) else KeyConfig(*k) for k in keys]
    if not configs:
        raise ValueError(f"No API keys configured for {provider}")
    pool = KeyPool(provider, configs, cache=cache, cooldown=cooldown)
    return HostedProvider(provider, model, base_url=base_url, pool=pool,
                          open_timeout=_float(os.environ, "LLM_OPEN_TIMEOUT", OPEN_TIMEOUT),
                          open_budget=_float(os.environ, "LLM_OPEN_BUDGET", OPEN_BUDGET))


def rejection_wait(error: HTTPError) -> float | None:
    """Seconds to rest a key after an HTTP error, or None to use the pool default.

    Reads Retry-After, then Gemini's google.rpc.RetryInfo body. A per-day quota
    failure ignores the (misleadingly short) retryDelay and rests the key longer.
    """
    if error.code in BAD_KEY:
        return DAILY_QUOTA_WAIT
    after = error.headers.get("Retry-After") if error.headers else None
    try:
        if after:
            return float(after)
    except ValueError:
        pass
    try:
        details = json.loads(error.read(65536) or b"{}").get("error", {}).get("details") or []
    except (ValueError, OSError, AttributeError):
        return None
    delay = None
    for item in details if isinstance(details, list) else []:
        kind = str(item.get("@type", "")) if isinstance(item, dict) else ""
        if kind.endswith("QuotaFailure"):
            for violation in item.get("violations") or []:
                if "perday" in str(violation.get("quotaId", "")).lower().replace("_", ""):
                    return DAILY_QUOTA_WAIT
        elif kind.endswith("RetryInfo"):
            try:
                delay = min(float(str(item.get("retryDelay", "")).rstrip("s")), MAX_MINUTE_WAIT)
            except ValueError:
                pass
    return delay


def sse_data(response):
    """Yield each SSE data payload, including frames with multiple data lines."""
    lines = []
    for raw in response:
        line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
        if not line:
            if lines:
                yield "\n".join(lines)
                lines = []
        elif line.startswith("data:"):
            lines.append(line[5:].lstrip())
    if lines:
        yield "\n".join(lines)


class HostedProvider:
    def __init__(self, provider: str, model: str, api_key: str = "", base_url: str = "",
                 pool: KeyPool | None = None, open_timeout: float = OPEN_TIMEOUT,
                 open_budget: float = OPEN_BUDGET):
        self.open_timeout = open_timeout
        self.open_budget = open_budget
        if provider not in PROVIDERS:
            raise ValueError("LLM_PROVIDER must be groq, gemini, or omniroute")
        self.provider = provider
        self.model = model
        self.pool = pool or KeyPool(provider, [KeyConfig(api_key, UNLIMITED_RPM)])
        self.base_url = base_url.rstrip("/")

    def open_stream(self, prompt: str, history: list[dict], message: str):
        if self.provider == "gemini":
            url = ("https://generativelanguage.googleapis.com/v1beta/models/"
                   f"{quote(self.model, safe='')}:streamGenerateContent?alt=sse")
            contents = [{"role": "model" if turn["role"] == "assistant" else "user",
                         "parts": [{"text": turn["content"]}]} for turn in history]
            contents.append({"role": "user", "parts": [{"text": message}]})
            body = {"systemInstruction": {"parts": [{"text": prompt}]},
                    "contents": contents,
                    "generationConfig": {"temperature": 0.3, "maxOutputTokens": 1200}}
            auth = lambda key: {"x-goog-api-key": key}
        else:
            url = ("https://api.groq.com/openai/v1/chat/completions" if self.provider == "groq"
                   else f"{self.base_url}/chat/completions")
            body = {"model": self.model, "stream": True, "temperature": 0.3,
                    "max_tokens": 1200,
                    "messages": [{"role": "system", "content": prompt}, *history,
                                 {"role": "user", "content": message}]}
            auth = lambda key: {"Authorization": f"Bearer {key}"}
        payload = json.dumps(body).encode()
        deadline = time.monotonic() + self.open_budget
        last_error: Exception | None = None
        for cfg in self.pool.acquire():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            request = Request(url, data=payload, method="POST",
                              headers={"Content-Type": "application/json", **auth(cfg.key)})
            try:
                # Only connecting / waiting for response headers is capped here; the
                # answer body then streams under the longer STREAM_TIMEOUT.
                response = urlopen(request, timeout=min(self.open_timeout, remaining))
                _set_read_timeout(response, STREAM_TIMEOUT)
                return response
            except HTTPError as error:
                if error.code in RETRYABLE or error.code in BAD_KEY:
                    wait = rejection_wait(error)
                    self.pool.penalize(cfg, wait)
                    last_error = error
                    continue  # fall back to the next key
                raise ChatError(502, "model_unavailable", "The model is unavailable. Please retry.") from error
            except (URLError, TimeoutError, OSError) as error:
                # Slow or unreachable: rest this key briefly and try the next one.
                self.pool.penalize(cfg, SLOW_OPEN_COOLDOWN)
                last_error = error
        if isinstance(last_error, (URLError, TimeoutError, OSError)) and not isinstance(last_error, HTTPError):
            raise ChatError(502, "model_unavailable", "The model is unavailable. Please retry.") from last_error
        raise ChatError(503, "model_busy", "The model is busy. Please retry in a minute.")

    def chunks(self, response):
        emitted = False
        try:
            for data in sse_data(response):
                if data == "[DONE]":
                    break
                try:
                    event = json.loads(data)
                except ValueError:
                    continue
                if event.get("error"):
                    raise ChatError(502, "model_unavailable", "The model stopped unexpectedly.")
                if self.provider == "gemini":
                    candidates = event.get("candidates") or []
                    parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
                    text = "".join(part.get("text", "") for part in parts if isinstance(part, dict))
                else:
                    choices = event.get("choices") or []
                    text = choices[0].get("delta", {}).get("content", "") if choices else ""
                if isinstance(text, str) and text:
                    emitted = True
                    yield text
            if not emitted:
                raise ChatError(502, "empty_model_response", "The model did not return an answer.")
        except (OSError, TimeoutError) as error:
            raise ChatError(502, "model_unavailable", "The model stream stopped unexpectedly.") from error
        finally:
            response.close()

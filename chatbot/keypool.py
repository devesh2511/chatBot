"""Multiple API keys per provider with a per-key egress RPM budget and ordered fallback.

Each key has an exact rolling-window budget: at most `rpm` requests in any
trailing `window` seconds, which is how providers count. Keys are tried in
configured order, so when the primary is full requests go to the next key
*without a failed call*, and the primary is used again the moment its oldest
request ages out of the window. Every key's reset time is tracked (status()).
After a provider 429/5xx or 401/403 a key is also cooled down as a safety net.

Budgets live in Redis (atomic Lua script) when the cache supports it, so they
are shared across serverless instances; otherwise, or if Redis fails, they are
tracked per process. Slots are held 1s past the window as a jitter margin. Set the configured RPM slightly below the provider's real
limit to leave room for clock skew between instances.
"""

from __future__ import annotations

import hashlib
import logging
import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass

LOG = logging.getLogger("chatbot.keypool")
DEFAULT_RPM = 15


@dataclass(frozen=True)
class KeyConfig:
    key: str
    rpm: int

    @property
    def ident(self) -> str:
        """Stable non-reversible id, safe for logs and Redis key names."""
        return hashlib.sha256(self.key.encode()).hexdigest()[:10]


def parse_keys(spec: str, default_rpm: int = DEFAULT_RPM) -> tuple[KeyConfig, ...]:
    """Parse 'keyA@15,keyB@30,keyC' (rpm optional; order = priority)."""
    keys = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        key, sep, rpm = item.rpartition("@")
        if not sep:
            key, rpm = item, ""
        key = key.strip()
        if not key:
            raise ValueError("API key list contains an empty key")
        try:
            limit = int(rpm) if rpm.strip() else default_rpm
        except ValueError:
            raise ValueError("API key RPM must be an integer (format: key@rpm)") from None
        if limit < 1:
            raise ValueError("API key RPM must be at least 1")
        keys.append(KeyConfig(key, limit))
    if len({k.key for k in keys}) != len(keys):
        raise ValueError("API key list contains duplicates")
    return tuple(keys)


SLIDING_LUA = """
local k = KEYS[1]
local now = tonumber(ARGV[1])
local win = tonumber(ARGV[2])
local lim = tonumber(ARGV[3])
redis.call('ZREMRANGEBYSCORE', k, 0, now - win)
local c = redis.call('ZCARD', k)
if c < lim then
  redis.call('ZADD', k, now, ARGV[4])
  redis.call('PEXPIRE', k, win)
  return {1, c + 1, 0}
end
local o = redis.call('ZRANGE', k, 0, 0, 'WITHSCORES')
return {0, c, tonumber(o[2]) + win - now}
"""


class KeyPool:
    def __init__(self, provider: str, keys, *, cache=None, window: int = 60,
                 cooldown: float = 30.0, margin: float = 1.0, clock=time.time):
        self.keys = tuple(keys)
        if not self.keys:
            raise ValueError("KeyPool needs at least one key")
        self.provider = provider
        self.window = window
        self.cooldown = cooldown
        # Slots are held `margin` s past the window so network jitter can't make the
        # provider see a request a few ms inside its own window.
        self.hold = window + margin
        self._clock = clock
        self._redis = cache if hasattr(cache, "command") else None
        self._lock = threading.Lock()
        self._hits = {k.ident: deque() for k in self.keys}   # local request times (s)
        self._cooling: dict[str, float] = {}                 # ident -> cooldown expiry
        self._was_full: set[str] = set()
        self.events: list[dict] = []                         # exhausted / available log
        self.stats = {k.ident: {"granted": 0, "limited": 0, "penalized": 0} for k in self.keys}

    def _event(self, cfg: KeyConfig, kind: str, now: float, **extra) -> None:
        self.events.append({"t": round(now, 3), "key_id": cfg.ident, "event": kind, **extra})
        LOG.info("keypool key %s %s", cfg.ident, kind)

    def _take(self, cfg: KeyConfig, now: float) -> tuple[bool, float]:
        """Reserve a slot. Returns (granted, seconds until a slot frees if not)."""
        if self._redis is not None:
            try:
                now_ms = int(now * 1000)
                ok, _, wait_ms = self._redis.command(
                    "EVAL", SLIDING_LUA, 1, f"llmrpm:{self.provider}:{cfg.ident}",
                    now_ms, self.hold * 1000, cfg.rpm, f"{now_ms}:{secrets.token_hex(4)}")
                return bool(int(ok)), max(int(wait_ms), 0) / 1000
            except Exception:  # Redis down: degrade to the per-process budget
                LOG.warning("keypool redis unavailable; using local budget")
        with self._lock:
            hits = self._hits[cfg.ident]
            while hits and hits[0] <= now - self.hold:
                hits.popleft()
            if len(hits) < cfg.rpm:
                hits.append(now)
                return True, 0.0
            return False, hits[0] + self.hold - now

    def acquire(self):
        """Yield KeyConfigs, each with a slot already reserved, in priority order.

        The caller moves to the next yielded key when a request fails with a
        retryable status (call penalize() first). Exhaustion ends the iteration.
        """
        for cfg in self.keys:
            now = self._clock()
            with self._lock:
                if self._cooling.get(cfg.ident, 0) > now:
                    continue
            ok, wait = self._take(cfg, now)
            if ok:
                if cfg.ident in self._was_full:
                    self._was_full.discard(cfg.ident)
                    self._event(cfg, "available", now)
                self.stats[cfg.ident]["granted"] += 1
                yield cfg
            else:
                self.stats[cfg.ident]["limited"] += 1
                if cfg.ident not in self._was_full:
                    self._was_full.add(cfg.ident)
                    self._event(cfg, "exhausted", now, slot_frees_in_s=round(wait, 2))

    def penalize(self, cfg: KeyConfig, retry_after: float | None = None) -> None:
        """Take a key out of rotation after the provider rejected it (429/5xx)."""
        wait = min(max(retry_after or self.cooldown, 1.0), 6 * 3600.0)
        with self._lock:
            self._cooling[cfg.ident] = self._clock() + wait
        self.stats[cfg.ident]["penalized"] += 1
        LOG.warning("keypool key %s cooling down for %.0fs", cfg.ident, wait)

    def status(self) -> list[dict]:
        """Per-key budget snapshot (this process's view): used, remaining, seconds to next slot."""
        now = self._clock()
        out = []
        with self._lock:
            for cfg in self.keys:
                live = [h for h in self._hits[cfg.ident] if h > now - self.hold]
                out.append({"key_id": cfg.ident, "rpm": cfg.rpm, "used": len(live),
                            "remaining": max(cfg.rpm - len(live), 0),
                            "slot_frees_in_s": round(live[0] + self.hold - now, 2)
                            if len(live) >= cfg.rpm else 0.0,
                            "cooling_for_s": round(max(self._cooling.get(cfg.ident, 0) - now, 0), 2)})
        return out

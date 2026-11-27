"""Response cache for external APIs: Redis when REDIS_URL is set, otherwise in-process.

Only successful results are cached. A failed call raises, and nothing is stored.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from typing import Any, Callable

from logger import get_logger

log = get_logger(__name__)

KEY_PREFIX = "tripplanner:"


def _normalise(value: Any) -> Any:
    if isinstance(value, str):
        return " ".join(value.casefold().split())
    return value


def make_key(namespace: str, *args: Any) -> str:
    payload = json.dumps([_normalise(a) for a in args], default=str, sort_keys=True)
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:20]
    return f"{KEY_PREFIX}{namespace}:{digest}"


class BaseCache:
    def __init__(self) -> None:
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Any | None:  # pragma: no cover - interface
        raise NotImplementedError

    def set(self, key: str, value: Any, ttl: int) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    @property
    def stats(self) -> dict:
        total = self.hits + self.misses
        return {
            "backend": type(self).__name__,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 3) if total else None,
        }

    def reset_stats(self) -> None:
        self.hits = self.misses = 0


class MemoryCache(BaseCache):
    def __init__(self, max_entries: int = 2000) -> None:
        super().__init__()
        self._data: dict[str, tuple[float, Any]] = {}
        self._lock = threading.Lock()
        self.max_entries = max_entries

    def get(self, key: str) -> Any | None:
        with self._lock:
            item = self._data.get(key)
            if item is None:
                return None
            expires_at, value = item
            if expires_at < time.monotonic():
                del self._data[key]
                return None
            return value

    def set(self, key: str, value: Any, ttl: int) -> None:
        with self._lock:
            if len(self._data) >= self.max_entries:
                # Evict the entry closest to expiry.
                oldest = min(self._data, key=lambda k: self._data[k][0])
                del self._data[oldest]
            self._data[key] = (time.monotonic() + ttl, value)


class RedisCache(BaseCache):
    def __init__(self, url: str) -> None:
        super().__init__()
        import redis  # imported lazily so Redis is optional

        self._client = redis.Redis.from_url(url, socket_timeout=2, socket_connect_timeout=2)
        self._client.ping()

    def get(self, key: str) -> Any | None:
        try:
            raw = self._client.get(key)
        except Exception as exc:  # a cache outage must never break planning
            log.warning("Redis get failed: %s", exc)
            return None
        return None if raw is None else json.loads(raw)

    def set(self, key: str, value: Any, ttl: int) -> None:
        try:
            self._client.setex(key, ttl, json.dumps(value, default=str))
        except Exception as exc:
            log.warning("Redis set failed: %s", exc)


def build_cache(redis_url: str | None) -> BaseCache:
    if redis_url:
        try:
            cache = RedisCache(redis_url)
            log.info("Using Redis cache")
            return cache
        except Exception as exc:
            log.warning("Redis unavailable (%s). Falling back to in-memory cache.", exc)
    return MemoryCache()


def cached_call(cache: BaseCache, namespace: str, ttl: int, fn: Callable[[], Any], *key_args: Any) -> Any:
    """Return the cached value for (namespace, key_args), or call ``fn`` and cache the result."""
    key = make_key(namespace, *key_args)
    value = cache.get(key)
    if value is not None:
        cache.hits += 1
        return value
    cache.misses += 1
    value = fn()
    if value is not None and value != "":
        cache.set(key, value, ttl)
    return value

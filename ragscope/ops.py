"""Protection and observability for the public demo.

Two costs need guarding: CPU (every search embeds the query and, with reranking, runs a
cross-encoder for 1-3 s) and money (every generated answer is an LLM call). So:

- a per-client **compute** token bucket on every endpoint that retrieves, checked before
  any work is done;
- a per-client **answer** limit plus a global daily cap on LLM answers (over either one,
  the request still gets retrieval results);
- a cap on concurrent retrievals, so a burst gets a fast 503 instead of a pile-up in the
  thread pool;
- request IDs, a JSON access log, Prometheus metrics and security headers.

Client identity: ``X-Forwarded-For`` is only read when ``RAGSCOPE_TRUSTED_PROXY_HOPS`` is
set, and then from the right. Each proxy appends the address it saw, so with N trusted
proxies the client is the N-th entry from the end; everything to its left is
client-controlled and can be forged. Too few hops makes users share a bucket (stricter,
never spoofable); never set more hops than there are proxies.

State is per process, right for one replica. Several replicas would move it to Redis.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import uuid
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")
access_log = logging.getLogger("ragscope.access")
_SAFE_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

BASE_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}
# The UI is served entirely from /static. FastAPI's /docs and /redoc pages load Swagger and
# ReDoc from a CDN with inline scripts, so they get a looser policy than the app.
APP_CSP = ("default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
           "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
DOCS_CSP = ("default-src 'self'; script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
            "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; img-src 'self' data: https:; "
            "worker-src 'self' blob:; frame-ancestors 'none'")


def security_headers(path: str) -> dict[str, str]:
    csp = DOCS_CSP if path.startswith(("/docs", "/redoc")) else APP_CSP
    return {**BASE_HEADERS, "Content-Security-Policy": csp}


def new_request_id(incoming: str | None) -> str:
    return incoming if incoming and _SAFE_ID.match(incoming) else uuid.uuid4().hex


def client_ip(peer: str | None, forwarded_for: str | None, trusted_hops: int) -> str:
    if trusted_hops > 0 and forwarded_for:
        chain = [p.strip() for p in forwarded_for.split(",") if p.strip()]
        if len(chain) >= trusted_hops:
            return chain[-trusted_hops]
    return peer or "unknown"


@dataclass
class _Bucket:
    tokens: float
    updated: float


class TokenBucket:
    """Per-key token bucket. ``take`` returns None, or seconds until a token is free."""

    def __init__(self, per_minute: float, burst: int, clock=time.monotonic, max_keys: int = 10_000):
        self.enabled = per_minute > 0
        self.rate = per_minute / 60.0
        self.burst = max(1, burst)
        self.clock, self.max_keys = clock, max_keys
        self._b: dict[str, _Bucket] = {}
        self._lock = threading.Lock()

    def take(self, key: str) -> float | None:
        if not self.enabled:
            return None
        now = self.clock()
        with self._lock:
            b = self._b.get(key)
            if b is None:
                if len(self._b) >= self.max_keys:
                    self._evict(now)
                b = self._b[key] = _Bucket(float(self.burst), now)
            b.tokens = min(self.burst, b.tokens + (now - b.updated) * self.rate)
            b.updated = now
            if b.tokens >= 1:
                b.tokens -= 1
                return None
            return (1 - b.tokens) / self.rate

    def _evict(self, now: float) -> None:
        full_after = self.burst / self.rate
        for k in [k for k, b in self._b.items() if now - b.updated >= full_after]:
            del self._b[k]
        if len(self._b) >= self.max_keys:
            for k, _ in sorted(self._b.items(), key=lambda kv: kv[1].updated)[: self.max_keys // 2]:
                del self._b[k]


class DailyCap:
    """Global count per UTC day."""

    def __init__(self, cap: int, today=lambda: datetime.now(timezone.utc).date()):
        self.cap, self.today = cap, today
        self.day, self.count = today(), 0
        self._lock = threading.Lock()

    def take(self) -> bool:
        with self._lock:
            if (d := self.today()) != self.day:
                self.day, self.count = d, 0
            if self.count >= self.cap:
                return False
            self.count += 1
            return True


class Slots:
    """Non-blocking cap on concurrent work."""

    def __init__(self, limit: int):
        self.limit, self.in_use = max(1, limit), 0
        self._lock = threading.Lock()

    def acquire(self) -> bool:
        with self._lock:
            if self.in_use >= self.limit:
                return False
            self.in_use += 1
            return True

    def release(self) -> None:
        with self._lock:
            self.in_use = max(0, self.in_use - 1)


class Metrics:
    def __init__(self) -> None:
        r = self.registry = CollectorRegistry()
        self.requests = Counter("ragscope_http_requests_total", "HTTP requests",
                                ["method", "route", "status"], registry=r)
        self.latency = Histogram("ragscope_http_request_duration_seconds", "Request latency", ["route"],
                                 registry=r, buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10))
        self.answers = Counter("ragscope_answers_total", "/api/ask outcomes", ["outcome"], registry=r)
        self.rejected = Counter("ragscope_rejected_total", "Requests refused by a guard", ["reason"], registry=r)
        self.in_flight = Gauge("ragscope_retrievals_in_flight", "Retrievals running now", registry=r)
        self.llm_cost = Counter("ragscope_llm_cost_usd_total", "LLM spend in USD", registry=r)


class Guards:
    def __init__(self, s) -> None:
        self.compute = TokenBucket(s.compute_rate_per_minute, s.compute_burst)
        self.answers = TokenBucket(s.rate_limit_per_minute, s.rate_limit_per_minute)
        self.daily = DailyCap(s.daily_answer_cap)
        self.slots = Slots(s.max_concurrent_retrievals)
        self.metrics = Metrics()
        self.trusted_hops = s.trusted_proxy_hops


def log_access(method: str, route: str, status: int, ms: float, client: str) -> None:
    access_log.info(json.dumps({
        "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "request_id": request_id_var.get(),
        "method": method, "route": route, "status": status, "duration_ms": round(ms, 1), "client": client}))

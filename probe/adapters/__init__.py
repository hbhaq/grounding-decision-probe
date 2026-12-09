"""One adapter per system: build the request, send it, return the raw exchange.

Adapters never parse answers and never retry (manual 14.3). The request hash covers
the method, path, pinned model, any API-version header and the body in canonical
form; credentials, request IDs, idempotency keys and timestamps are excluded.
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from ..config import Config
from ..util import canonical_json, iso_ms, sha256_bytes


@dataclass
class BuiltRequest:
    system: str
    method: str
    path: str
    model: str
    headers: dict            # non-secret headers that are part of the experiment (e.g. API version)
    body: dict               # body, key order as sent
    request_sha256: str = ""
    body_bytes: bytes = b""

    def finalize(self) -> "BuiltRequest":
        self.body_bytes = json.dumps(self.body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        canon = {
            "method": self.method,
            "path": self.path,
            "model": self.model,
            "headers": {k.lower(): v for k, v in sorted(self.headers.items())},
            "body": self.body,
        }
        self.request_sha256 = sha256_bytes(canonical_json(canon))
        return self


def _question(cfg: Config, wording: str) -> str:
    return cfg.prompts["wordings"][wording]


def _labels(cfg: Config) -> tuple[str, str]:
    d = cfg.prompts.get("decision", {})
    return d.get("document_label", "DOCUMENT"), d.get("claim_label", "CLAIM")


def build_request(cfg: Config, system: str, doc: str, claim: str, wording: str) -> BuiltRequest:
    sc = cfg.system(system)
    q = _question(cfg, wording)
    dl, cl = _labels(cfg)
    model = sc["model"]
    a = sc["adapter"]
    qname = sc.get("question_name", "supported")
    if a == "jev":
        # TypeSafe native API: POST /v1/systemone {model, state, questions{name:{type:noul,instructions}}}
        body = {"model": model, "state": {dl: doc, cl: claim},
                "questions": {qname: {"type": "noul", "instructions": q}}}
    elif a == "gemini_decision":
        # Gemini API: POST /v1beta/decisions {model, input[blocks], questions{name:{type:noul,instructions}}}
        body = {"model": model,
                "input": [{"type": "text", "text": f"{dl}:\n{doc}"}, {"type": "text", "text": f"{cl}:\n{claim}"}],
                "questions": {qname: {"type": "noul", "instructions": q}}}
    elif a == "openai_decisions":
        # OpenAI: POST /v1/decisions {model, input[messages], questions[{type:predicate,name,instructions}]}
        body = {"model": model,
                "input": [{"role": "user", "content": [
                    {"type": "input_text", "text": f"{dl}:\n{doc}"},
                    {"type": "input_text", "text": f"{cl}:\n{claim}"}]}],
                "questions": [{"type": "predicate", "name": qname, "instructions": q}]}
    elif a in ("openai_chat_logprobs", "openai_chat_confidence"):
        sysmsg = cfg.prompts["chat"]["system_D" if a == "openai_chat_logprobs" else "system_E"]
        user = cfg.prompts["chat"]["user_template"].format(document=doc, claim=claim, question=q)
        body = {"model": model, "messages": [{"role": "system", "content": sysmsg}, {"role": "user", "content": user}]}
        body.update(sc.get("params", {}))
        if a == "openai_chat_confidence":
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "grounding_verdict",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {"answer": {"type": "string", "enum": ["yes", "no"]},
                                       "confidence": {"type": "integer"}},
                        "required": ["answer", "confidence"],
                        "additionalProperties": False,
                    },
                },
            }
    else:
        raise ValueError(f"unknown adapter {a}")
    return BuiltRequest(system, "POST", sc["path"], model, dict(sc.get("headers") or {}), body).finalize()


# --------------------------------------------------------------------------- auth + send
def auth_headers(cfg: Config, system: str, key_env: str | None = None) -> dict:
    v = cfg.vendor_of(system)
    key = os.environ.get(key_env or cfg.vendor(v)["key_env"], "")
    if v == "google":
        return {"x-goog-api-key": key}
    return {"Authorization": f"Bearer {key}"}


SECRET_HEADERS = {"authorization", "x-goog-api-key", "api-key", "x-api-key", "cookie", "set-cookie"}


def redact(headers: dict) -> dict:
    return {k: ("<redacted>" if k.lower() in SECRET_HEADERS else v) for k, v in headers.items()}


VENDOR_REQUEST_ID_HEADERS = ("x-request-id", "request-id", "x-goog-request-id", "x-cloud-trace-context", "cf-ray")


@dataclass
class Exchange:
    url: str
    request_headers: dict
    body_bytes: bytes
    status: int | None = None
    response_headers: dict = field(default_factory=dict)
    response_bytes: bytes = b""
    error: str | None = None          # transport exception, if any
    error_kind: str | None = None     # timeout | network
    t_sent: str = ""
    t_received: str = ""
    latency_ms: float | None = None
    connect_ms: float | None = None
    ttfb_ms: float | None = None

    @property
    def vendor_request_id(self) -> str | None:
        low = {k.lower(): v for k, v in self.response_headers.items()}
        for h in VENDOR_REQUEST_ID_HEADERS:
            if h in low:
                return low[h]
        return None

    def to_archive(self) -> dict:
        return {
            "request": {"method": "POST", "url": self.url, "headers": redact(self.request_headers),
                        "body_b64": base64.b64encode(self.body_bytes).decode()},
            "response": None if self.status is None else {
                "status": self.status, "headers": self.response_headers,
                "body_b64": base64.b64encode(self.response_bytes).decode()},
            "error": self.error, "error_kind": self.error_kind,
            "timings": {"t_sent": self.t_sent, "t_received": self.t_received, "latency_ms": self.latency_ms,
                        "connect_ms": self.connect_ms, "ttfb_ms": self.ttfb_ms},
        }


def make_client(cfg: Config, concurrency: int = 32) -> httpx.AsyncClient:
    r = cfg.runner
    timeout = httpx.Timeout(r["timeout_s"], connect=r["connect_timeout_s"])
    limits = httpx.Limits(max_connections=concurrency * 2, max_keepalive_connections=concurrency * 2)
    # httpx never retries on its own; the harness owns every retry (manual 9.4).
    return httpx.AsyncClient(timeout=timeout, limits=limits, http2=False,
                             transport=httpx.AsyncHTTPTransport(retries=0, limits=limits))


async def send(client: httpx.AsyncClient, cfg: Config, req: BuiltRequest, extra_headers: dict | None = None,
               key_env: str | None = None) -> Exchange:
    url = cfg.endpoint_base(req.system) + req.path
    headers = {"Content-Type": "application/json", **req.headers, **(extra_headers or {}), **auth_headers(cfg, req.system, key_env)}
    ex = Exchange(url=url, request_headers=headers, body_bytes=req.body_bytes)
    t0 = time.perf_counter()
    ex.t_sent = iso_ms()
    try:
        async with client.stream("POST", url, content=req.body_bytes, headers=headers) as resp:
            ex.ttfb_ms = (time.perf_counter() - t0) * 1000
            ex.response_bytes = await resp.aread()
            ex.status = resp.status_code
            ex.response_headers = dict(resp.headers)
    except httpx.TimeoutException as e:
        ex.error, ex.error_kind = f"{type(e).__name__}: {e}", "timeout"
    except httpx.HTTPError as e:
        ex.error, ex.error_kind = f"{type(e).__name__}: {e}", "network"
    ex.t_received = iso_ms()
    ex.latency_ms = round((time.perf_counter() - t0) * 1000, 3)
    return ex


# --------------------------------------------------------------------------- error classes
RETRYABLE = {"rate_limited", "server", "timeout", "network"}
PAUSING = {"quota_exhausted", "auth", "model_changed", "harness_budget"}
INVALID = {"refused", "invalid_output", "model_changed"}


def classify_http(cfg: Config, system: str, status: int, body: bytes) -> str | None:
    """Map a non-2xx response to an error class with the config's error map (first match wins)."""
    text = body.decode("utf-8", errors="replace")
    vendor = cfg.vendor_of(system)
    rules = list(cfg.error_map.get("vendors", {}).get(vendor, [])) + list(cfg.error_map.get("defaults", []))
    for rule in rules:
        if rule.get("status") != status:
            continue
        if "body" in rule and not re.search(rule["body"], text, re.IGNORECASE):
            continue
        return rule["class"]
    if 500 <= status < 600:
        return "server"
    if 400 <= status < 500:
        return "bad_request"
    return None


def retry_after_s(headers: dict, cap: float) -> float | None:
    low = {k.lower(): v for k, v in headers.items()}
    v = low.get("retry-after")
    if v is None:
        return None
    try:
        return min(float(v), cap)
    except ValueError:
        return None


def request_hash_from_archive(archive: dict) -> str | None:
    """Recompute the canonical request hash from the archived bytes and request metadata."""
    meta = archive.get("request_meta") or {}
    try:
        body = json.loads(base64.b64decode(archive["request"]["body_b64"]).decode("utf-8"))
    except Exception:
        return None
    canon = {"method": archive["request"].get("method", "POST"), "path": meta.get("path"), "model": meta.get("model"),
             "headers": {k.lower(): v for k, v in sorted((meta.get("headers") or {}).items())}, "body": body}
    return sha256_bytes(canonical_json(canon))

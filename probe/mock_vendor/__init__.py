"""A local server that imitates each vendor's API and injects faults (manual 22).

No paid calls: every harness test runs against this. It serves:
  POST /v1/systemone        TypeSafe Jev       {model, state, questions{name:{type:noul}}}
  POST /v1beta/decisions    Gemini Decision    {model, input, questions{name:{type:noul}}}
  POST /v1/decisions        OpenAI Decisions   {model, input, questions[{type:predicate}]}
  POST /v1/chat/completions OpenAI chat (D: logprobs, E: JSON answer + confidence)

Answers are deterministic functions of the request bytes, so a resumed run gives
results identical to an uninterrupted one. Faults come from a JSON file named by
MOCK_FAULTS (re-read on change). Each 2xx ("billed") response is appended to
MOCK_BILL_LOG with fsync, so tests can count billed calls exactly.

Fault rule fields: path (prefix), model, kind, every (n), prob, after (billed calls
of this path before the fault starts), retry_after, until (stop after n faults),
auth (fault only when the Authorization header contains this text).
kinds: 429, quota, 500, slow, hang, malformed, wrong_model, refusal, 400, 401.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import threading
import time

_lock = threading.Lock()
_state = {"faults": [], "mtime": None, "counts": {}, "fired": {}, "billed": {}}


def _load_faults():
    path = os.environ.get("MOCK_FAULTS")
    if not path or not os.path.exists(path):
        _state["faults"] = []
        return
    m = os.path.getmtime(path)
    if m != _state["mtime"]:
        with open(path) as f:
            _state["faults"] = json.load(f).get("rules", [])
        _state["mtime"] = m


def _h(b: bytes, salt: str = "") -> float:
    return int.from_bytes(hashlib.sha256(salt.encode() + b).digest()[:8], "big") / 2**64


def _p_from_text(body: dict, raw: bytes) -> float:
    """Deterministic probability; claims containing 'UNSUPPORTED' lean low, 'SUPPORTED' lean high,
    so the mock produces a usable signal for scorer smoke tests."""
    text = json.dumps(body)
    base = _h(raw)
    if "UNSUPPORTED" in text:
        return round(0.02 + 0.45 * base, 6)
    if "SUPPORTED" in text:
        return round(0.53 + 0.45 * base, 6)
    return round(base, 6)


def _bill(path: str, raw: bytes):
    log = os.environ.get("MOCK_BILL_LOG")
    with _lock:
        _state["billed"][path] = _state["billed"].get(path, 0) + 1
    if log:
        line = json.dumps({"t": time.time(), "path": path, "sha": hashlib.sha256(raw).hexdigest()}) + "\n"
        with _lock:
            fd = os.open(log, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
            try:
                os.write(fd, line.encode())
                os.fsync(fd)
            finally:
                os.close(fd)


def _pick_fault(path: str, model: str | None, raw: bytes, auth: str = ""):
    with _lock:
        _load_faults()
        for i, r in enumerate(_state["faults"]):
            if "path" in r and not path.startswith(r["path"]):
                continue
            if "auth" in r and r["auth"] not in auth:
                continue
            if "model" in r and r["model"] != model:
                continue
            if "after" in r and _state["billed"].get(path, 0) < r["after"]:
                continue
            if "until" in r and _state["fired"].get(i, 0) >= r["until"]:
                continue
            key = (i, path)
            _state["counts"][key] = _state["counts"].get(key, 0) + 1
            hit = False
            if "every" in r and _state["counts"][key] % r["every"] == 0:
                hit = True
            elif "prob" in r and _h(raw, f"fault{i}{_state['counts'][key]}") < r["prob"]:
                hit = True
            elif "every" not in r and "prob" not in r:
                hit = True
            if hit:
                _state["fired"][i] = _state["fired"].get(i, 0) + 1
                return r
    return None


def _usage_tokens(raw: bytes) -> int:
    return max(1, len(raw) // 4)


def respond(path: str, body: dict, raw: bytes, wrong_model: bool = False) -> dict:
    model = body.get("model")
    rmodel = (model + "-CHANGED") if wrong_model else model
    p = _p_from_text(body, raw)
    n_in = _usage_tokens(raw)
    if path.startswith("/v1/systemone"):
        q = next(iter(body["questions"]))
        return {"model": rmodel, "answers": {q: {"type": "noul", "noul": p}},
                "usage": {"input_tokens": n_in, "output_tokens": 3}}
    if path.startswith("/v1beta/decisions"):
        q = next(iter(body["questions"]))
        out = {"answers": {q: {"type": "noul", "noul": p, "confidence": max(p, 1 - p)}},
               "usage": {"total_tokens": n_in, "total_input_tokens": n_in,
                         "input_tokens_by_modality": [{"modality": "text", "tokens": n_in}], "total_output_tokens": 0}}
        if wrong_model:
            out["model"] = rmodel
        return out
    if path.startswith("/v1/decisions"):
        q = body["questions"][0]
        return {"id": "dec_" + hashlib.sha256(raw).hexdigest()[:12], "model": rmodel,
                "answers": [{"type": "predicate", "name": q.get("name"), "probability": p}],
                "usage": {"input_tokens": n_in, "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                          "output_tokens": 0, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": n_in}}
    if path.startswith("/v1/chat/completions"):
        usage = {"prompt_tokens": n_in, "completion_tokens": 1, "total_tokens": n_in + 1,
                 "prompt_tokens_details": {"cached_tokens": 0}, "completion_tokens_details": {"reasoning_tokens": 0}}
        if body.get("logprobs"):
            ly = math.log(max(p, 1e-9))
            ln = math.log(max(1 - p, 1e-9))
            top = sorted([{"token": "yes", "logprob": ly}, {"token": "no", "logprob": ln},
                          {"token": " Yes", "logprob": ly - 6}, {"token": "No", "logprob": ln - 6},
                          {"token": "maybe", "logprob": -12.0}], key=lambda d: -d["logprob"])
            msg = {"role": "assistant", "content": top[0]["token"]}
            lp = {"content": [{"token": top[0]["token"], "logprob": top[0]["logprob"], "top_logprobs": top}]}
        else:
            ans = "yes" if p >= 0.5 else "no"
            conf = int(round(100 * max(p, 1 - p)))
            msg = {"role": "assistant", "content": json.dumps({"answer": ans, "confidence": conf}), "refusal": None}
            lp = None
            usage["completion_tokens"] = 12
        return {"id": "chatcmpl-" + hashlib.sha256(raw).hexdigest()[:12], "object": "chat.completion", "model": rmodel,
                "choices": [{"index": 0, "message": msg, "logprobs": lp, "finish_reason": "stop"}], "usage": usage}
    raise KeyError(path)


async def app(scope, receive, send):
    if scope["type"] == "lifespan":
        while True:
            m = await receive()
            if m["type"] == "lifespan.startup":
                await send({"type": "lifespan.startup.complete"})
            elif m["type"] == "lifespan.shutdown":
                await send({"type": "lifespan.shutdown.complete"})
                return
    path = scope["path"]
    raw = b""
    while True:
        m = await receive()
        raw += m.get("body", b"")
        if not m.get("more_body"):
            break

    async def reply(status: int, obj=None, headers=None, body: bytes | None = None):
        data = body if body is not None else json.dumps(obj).encode()
        h = [(b"content-type", b"application/json"), (b"x-request-id", hashlib.sha256(raw).hexdigest()[:16].encode())]
        for k, v in (headers or {}).items():
            h.append((k.encode(), str(v).encode()))
        await send({"type": "http.response.start", "status": status, "headers": h})
        await send({"type": "http.response.body", "body": data})

    if path == "/_mock/billed":
        await reply(200, _state["billed"])
        return
    try:
        body = json.loads(raw)
    except Exception:
        await reply(400, {"error": {"message": "invalid json"}})
        return
    await asyncio.sleep(float(os.environ.get("MOCK_LATENCY_MS", "2")) / 1000)
    auth = dict(scope.get("headers") or []).get(b"authorization", b"").decode()
    fault = _pick_fault(path, body.get("model"), raw, auth)
    kind = fault["kind"] if fault else None
    if kind == "429":
        await reply(429, {"error": {"message": "Rate limit reached", "type": "rate_limit_error", "code": "rate_limit_exceeded"}},
                    headers={"retry-after": fault.get("retry_after", 0)} if "retry_after" in fault else None)
        return
    if kind == "quota":
        if path.startswith("/v1/systemone"):
            await reply(402, {"detail": "out of credits"})
        elif path.startswith("/v1beta"):
            await reply(403, {"error": {"code": 403, "message": "Billing account disabled", "status": "BILLING_DISABLED"}})
        else:
            await reply(429, {"error": {"message": "You exceeded your current quota", "type": "insufficient_quota",
                                        "code": "insufficient_quota"}})
        return
    if kind == "500":
        await reply(500, {"error": {"message": "internal error"}})
        return
    if kind == "400":
        await reply(400, {"error": {"message": "bad request"}})
        return
    if kind == "401":
        await reply(401, {"error": {"message": "invalid key"}})
        return
    if kind == "slow":
        await asyncio.sleep(float(fault.get("seconds", 2)))
    if kind == "hang":
        await asyncio.sleep(float(fault.get("seconds", 3600)))
    if kind == "malformed":
        _bill(path, raw)
        await reply(200, body=b'{"answers": {"supported": {"type": "noul", "noul": ')
        return
    if kind == "refusal" and path.startswith("/v1/decisions"):
        _bill(path, raw)
        await reply(200, {"model": body.get("model"), "answers": [{"type": "refusal", "name": "supported"}],
                          "usage": {"input_tokens": _usage_tokens(raw), "output_tokens": 0}})
        return
    try:
        out = respond(path, body, raw, wrong_model=(kind == "wrong_model"))
    except KeyError:
        await reply(404, {"error": {"message": "not found"}})
        return
    _bill(path, raw)
    await reply(200, out)


def serve(host: str = "127.0.0.1", port: int = 8799):
    import uvicorn

    uvicorn.run(app, host=host, port=port, log_level="warning", access_log=False)

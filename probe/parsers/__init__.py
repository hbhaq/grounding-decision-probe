"""Turn an archived raw response into p_supported, tokens and model ID (manual 13.6).

Parsing reads only the archived bytes, is versioned, and never calls an API, so a
parser fix is applied offline with `probe reparse`.
"""

from __future__ import annotations

import base64
import json
import math
from dataclasses import asdict, dataclass, field

PARSER_VERSIONS = {
    "jev": "jev-v1",
    "gemini_decision": "gemini_decision-v1",
    "openai_decisions": "openai_decisions-v1",
    "openai_chat_logprobs": "openai_chat_logprobs-v1",
    "openai_chat_confidence": "openai_chat_confidence-v1",
}


@dataclass
class Parsed:
    p_supported: float | None = None
    model_id_returned: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    error_class: str | None = None     # refused | invalid_output (validity is decided by the runner)
    reason: str | None = None
    flags: list = field(default_factory=list)
    parser_version: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _num(x) -> float | None:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    if math.isnan(x) or math.isinf(x):
        return None
    return float(x)


def _decision_answer(answers, qname: str):
    if isinstance(answers, dict):
        if qname in answers:
            return answers[qname]
        if len(answers) == 1:
            return next(iter(answers.values()))
        return None
    if isinstance(answers, list):
        for a in answers:
            if isinstance(a, dict) and a.get("name") == qname:
                return a
        return answers[0] if len(answers) == 1 else None
    return None


def parse_jev(js: dict, qname: str) -> Parsed:
    out = Parsed(model_id_returned=js.get("model"))
    u = js.get("usage") or {}
    out.input_tokens, out.output_tokens = u.get("input_tokens"), u.get("output_tokens") or 0
    a = _decision_answer(js.get("answers"), qname)
    if a is None:
        out.error_class, out.reason = "invalid_output", "no answer for question"
        return out
    if a.get("type") == "refusal":
        out.error_class, out.reason = "refused", "refusal"
        return out
    p = _num(a.get("noul"))
    if p is None:
        out.error_class, out.reason = "invalid_output", "noul missing or not a number"
        return out
    out.p_supported = p
    return out


def parse_gemini(js: dict, qname: str) -> Parsed:
    out = Parsed(model_id_returned=js.get("model") or js.get("modelVersion") or js.get("model_version"))
    u = js.get("usage") or js.get("usageMetadata") or {}
    out.input_tokens = u.get("total_input_tokens", u.get("input_tokens"))
    out.output_tokens = u.get("total_output_tokens", u.get("output_tokens")) or 0
    out.cached_tokens = u.get("cached_input_tokens", 0) or 0
    a = _decision_answer(js.get("answers"), qname)
    if a is None:
        out.error_class, out.reason = "invalid_output", "no answer for question"
        return out
    if a.get("type") == "refusal":
        out.error_class, out.reason = "refused", "refusal"
        return out
    p = _num(a.get("noul"))
    if p is None:
        out.error_class, out.reason = "invalid_output", "noul missing or not a number"
        return out
    out.p_supported = p
    return out


def parse_openai_decisions(js: dict, qname: str) -> Parsed:
    out = Parsed(model_id_returned=js.get("model"))
    u = js.get("usage") or {}
    out.input_tokens = u.get("input_tokens")
    out.output_tokens = u.get("output_tokens") or 0
    d = u.get("input_tokens_details") or {}
    out.cached_tokens = d.get("cached_tokens", 0) or 0
    out.cache_write_tokens = d.get("cache_write_tokens", 0) or 0
    out.reasoning_tokens = (u.get("output_tokens_details") or {}).get("reasoning_tokens", 0) or 0
    a = _decision_answer(js.get("answers"), qname)
    if a is None:
        out.error_class, out.reason = "invalid_output", "no answer for question"
        return out
    if a.get("type") == "refusal":
        out.error_class, out.reason = "refused", "refusal"
        return out
    if a.get("type") not in (None, "predicate"):
        out.error_class, out.reason = "invalid_output", f"unexpected answer type {a.get('type')}"
        return out
    p = _num(a.get("probability"))
    if p is None:
        out.error_class, out.reason = "invalid_output", "probability missing or not a number"
        return out
    out.p_supported = p
    return out


def _chat_usage(js: dict, out: Parsed) -> None:
    u = js.get("usage") or {}
    out.input_tokens = u.get("prompt_tokens")
    out.output_tokens = u.get("completion_tokens") or 0
    out.cached_tokens = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
    out.reasoning_tokens = (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0


def _logsumexp(xs: list[float]) -> float:
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def parse_chat_logprobs(js: dict) -> Parsed:
    out = Parsed(model_id_returned=js.get("model"))
    _chat_usage(js, out)
    try:
        choice = js["choices"][0]
    except (KeyError, IndexError, TypeError):
        out.error_class, out.reason = "invalid_output", "no choices"
        return out
    msg = choice.get("message") or {}
    if msg.get("refusal"):
        out.error_class, out.reason = "refused", "refusal"
        return out
    lp = (choice.get("logprobs") or {}).get("content")
    if not lp:
        out.error_class, out.reason = "invalid_output", "no logprobs returned"
        return out
    first = lp[0]
    cands = list(first.get("top_logprobs") or [])
    if not cands:
        cands = [{"token": first.get("token"), "logprob": first.get("logprob")}]
    yes, no = [], []
    for c in cands[:5]:
        tok = (c.get("token") or "").strip().lower()
        v = _num(c.get("logprob"))
        if v is None:
            continue
        if tok == "yes":
            yes.append(v)
        elif tok == "no":
            no.append(v)
    if not yes and not no:
        out.p_supported = 0.5
        out.flags.append("no_yes_no_in_top5")
        return out
    ly = _logsumexp(yes) if yes else -math.inf
    ln = _logsumexp(no) if no else -math.inf
    m = max(ly, ln)
    ey = math.exp(ly - m) if ly > -math.inf else 0.0
    en = math.exp(ln - m) if ln > -math.inf else 0.0
    out.p_supported = ey / (ey + en)
    if not yes or not no:
        out.flags.append("one_side_missing_in_top5")
    return out


def parse_chat_confidence(js: dict) -> Parsed:
    out = Parsed(model_id_returned=js.get("model"))
    _chat_usage(js, out)
    try:
        msg = js["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        out.error_class, out.reason = "invalid_output", "no choices"
        return out
    if msg.get("refusal"):
        out.error_class, out.reason = "refused", "refusal"
        return out
    content = msg.get("content")
    if not content:
        out.error_class, out.reason = "refused", "empty answer"
        return out
    try:
        obj = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        out.error_class, out.reason = "invalid_output", "content is not JSON"
        return out
    ans = str(obj.get("answer", "")).strip().lower() if isinstance(obj, dict) else ""
    conf = _num(obj.get("confidence")) if isinstance(obj, dict) else None
    if ans not in ("yes", "no") or conf is None or not (0 <= conf <= 100):
        out.error_class, out.reason = "invalid_output", f"bad answer/confidence: {content[:80]!r}"
        return out
    out.p_supported = conf / 100 if ans == "yes" else 1 - conf / 100
    return out


def parse_response(parser: str, body: bytes, qname: str = "supported") -> Parsed:
    version = PARSER_VERSIONS[parser]
    try:
        js = json.loads(body.decode("utf-8"))
        if not isinstance(js, dict):
            raise ValueError("not an object")
    except (ValueError, UnicodeDecodeError):
        return Parsed(error_class="invalid_output", reason="response is not JSON", parser_version=version)
    fn = {
        "jev": lambda: parse_jev(js, qname),
        "gemini_decision": lambda: parse_gemini(js, qname),
        "openai_decisions": lambda: parse_openai_decisions(js, qname),
        "openai_chat_logprobs": lambda: parse_chat_logprobs(js),
        "openai_chat_confidence": lambda: parse_chat_confidence(js),
    }[parser]
    out = fn()
    out.parser_version = version
    return out


def parse_archive(parser: str, archive: dict, qname: str = "supported") -> Parsed:
    resp = archive.get("response") or {}
    return parse_response(parser, base64.b64decode(resp.get("body_b64", "")), qname)

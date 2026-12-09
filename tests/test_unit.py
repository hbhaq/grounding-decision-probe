"""Unit tests: request canonicalisation, parsers, scorer metrics against hand calculations,
sampler allocation, error classes (manual 22)."""

import json
import math

import numpy as np
import pytest

from conftest import REPO, write_config
from probe.adapters import build_request, classify_http
from probe.config import load_config
from probe.parsers import parse_response
from probe.sampler.sample import label_split
from probe.scorer import metrics as M


@pytest.fixture
def cfg(tmp_path):
    return load_config(write_config(tmp_path))


# --------------------------------------------------------------------------- canonicalisation
def test_request_hash_ignores_keys_and_ids(cfg, monkeypatch):
    for s in "ABCE":
        monkeypatch.setenv("OPENAI_API_KEY", "k1")
        r1 = build_request(cfg, s, "doc text", "claim text", "A")
        monkeypatch.setenv("OPENAI_API_KEY", "k2")
        r2 = build_request(cfg, s, "doc text", "claim text", "A")
        assert r1.request_sha256 == r2.request_sha256
        assert r1.body_bytes == r2.body_bytes


def test_request_hash_changes_with_prompt_model_param(tmp_path):
    base = load_config(write_config(tmp_path))
    h = {s: build_request(base, s, "d", "c", "A").request_sha256 for s in "ABCE"}
    assert len(set(h.values())) == 4
    assert build_request(base, "A", "d", "c", "B").request_sha256 != h["A"]   # wording
    assert build_request(base, "A", "d2", "c", "A").request_sha256 != h["A"]  # input
    (tmp_path / "x").mkdir()
    c2 = load_config(write_config(tmp_path / "x", {"systems": {"A": {"model": "jev-1.14.1"},
                                                                "E": {"params": {"reasoning_effort": "medium"}}}}))
    assert build_request(c2, "A", "d", "c", "A").request_sha256 != h["A"]
    assert build_request(c2, "E", "d", "c", "A").request_sha256 != h["E"]


def test_field_order_document_then_claim(cfg):
    for s in "ABCE":
        b = build_request(cfg, s, "THE_DOC", "THE_CLAIM", "A").body_bytes.decode()
        assert b.index("THE_DOC") < b.index("THE_CLAIM") < b.index("Is every statement")


def test_floating_alias_refused(tmp_path):
    with pytest.raises(ValueError):
        load_config(write_config(tmp_path, {"systems": {"A": {"model": "jev-latest"}}}))


# --------------------------------------------------------------------------- parsers
def test_parse_jev_gemini_decisions():
    j = parse_response("jev", json.dumps({"model": "jev-1.14.0", "answers": {"supported": {"type": "noul", "noul": 0.83}},
                                          "usage": {"input_tokens": 120, "output_tokens": 0}}).encode())
    assert j.p_supported == 0.83 and j.model_id_returned == "jev-1.14.0" and j.input_tokens == 120
    g = parse_response("gemini_decision", json.dumps({"answers": {"supported": {"confidence": 0.99, "noul": 0.99, "type": "noul"}},
                                                      "usage": {"total_input_tokens": 100, "total_output_tokens": 0}}).encode())
    assert g.p_supported == 0.99 and g.input_tokens == 100 and g.model_id_returned is None
    c = parse_response("openai_decisions", json.dumps({"model": "gpt-6-luna", "answers": [{"type": "predicate", "name": "supported", "probability": 0.12}],
                                                       "usage": {"input_tokens": 42, "input_tokens_details": {"cached_tokens": 2}, "output_tokens": 0}}).encode())
    assert c.p_supported == 0.12 and c.cached_tokens == 2
    r = parse_response("openai_decisions", json.dumps({"model": "gpt-6-luna", "answers": [{"type": "refusal", "name": "supported"}]}).encode())
    assert r.error_class == "refused"
    assert parse_response("jev", b'{"answers": {"supported": {"noul": ').error_class == "invalid_output"


def _chat(top, model="gpt-6-luna"):
    return json.dumps({"model": model, "choices": [{"message": {"content": top[0]["token"]},
                       "logprobs": {"content": [{"token": top[0]["token"], "logprob": top[0]["logprob"], "top_logprobs": top}]}}],
                       "usage": {"prompt_tokens": 10, "completion_tokens": 1}}).encode()


def test_parse_logsumexp_by_hand():
    top = [{"token": "yes", "logprob": math.log(0.6)}, {"token": " Yes", "logprob": math.log(0.1)},
           {"token": "no", "logprob": math.log(0.2)}, {"token": "NO", "logprob": math.log(0.05)},
           {"token": "maybe", "logprob": math.log(0.05)}]
    p = parse_response("openai_chat_logprobs", _chat(top))
    assert p.p_supported == pytest.approx(0.7 / 0.95)
    none = parse_response("openai_chat_logprobs", _chat([{"token": "x", "logprob": -0.1}]))
    assert none.p_supported == 0.5 and "no_yes_no_in_top5" in none.flags


def test_parse_chat_confidence():
    def mk(content):
        return json.dumps({"model": "gpt-6.1-sol", "choices": [{"message": {"content": content}}],
                           "usage": {"prompt_tokens": 9, "completion_tokens": 20}}).encode()
    assert parse_response("openai_chat_confidence", mk('{"answer":"yes","confidence":80}')).p_supported == pytest.approx(0.8)
    assert parse_response("openai_chat_confidence", mk('{"answer":"no","confidence":90}')).p_supported == pytest.approx(0.1)
    assert parse_response("openai_chat_confidence", mk('{"answer":"maybe","confidence":90}')).error_class == "invalid_output"
    assert parse_response("openai_chat_confidence", mk("")).error_class == "refused"


# --------------------------------------------------------------------------- scorer by hand
def test_metrics_by_hand():
    y = np.array([1, 1, 1, 0, 0, 0])
    p = np.array([0.9, 0.6, 0.3, 0.2, 0.7, 0.1])
    # TPR 2/3, TNR 2/3
    assert M.balanced_accuracy(y, p) == pytest.approx(2 / 3)
    # Brier: (.01+.16+.49+.04+.49+.01)/6
    assert M.brier(y, p) == pytest.approx(1.2 / 6)
    # ECE, 3 equal-count bins over confidence [0.9,0.6,0.7,0.8,0.7,0.9] sorted -> (.6,.7),(.7,.8),(.9,.9)
    # correctness sorted by confidence (stable): .6 ok, .7(idx2 wrong) .7(idx4 wrong) .8 ok .9 ok .9 ok
    e = M.ece_equal_count(y, p, n_bins=3)
    hand = (2 / 6) * abs(0.5 - 0.65) + (2 / 6) * abs(0.5 - 0.75) + (2 / 6) * abs(1.0 - 0.9)
    assert e == pytest.approx(hand)
    assert M.ece_equal_count_batch(y[None, :], p[None, :], 3)[0] == pytest.approx(hand)
    assert M.auroc(y, p) == pytest.approx(7 / 9)
    a = M.automation(y, p, t_pass=0.6, t_block=0.2)
    # passed: .9 .6 .7 (one unsupported) ; blocked: .2 .1
    assert a["n_pass"] == 3 and a["n_block"] == 2
    assert a["share_automated"] == pytest.approx(5 / 6)
    assert a["slip"] == pytest.approx(1 / 3)
    rw = M.reweight(a, 0.2)
    assert rw["slip"] == pytest.approx(0.2 * (1 / 3) / (0.2 * (1 / 3) + 0.8 * (2 / 3)))


def test_thresholds_and_invalid_goes_to_second_check():
    y = np.array([1] * 30 + [0] * 30)
    p = np.concatenate([np.linspace(0.6, 0.99, 30), np.linspace(0.01, 0.5, 30)])
    th = M.choose_thresholds(y, p)
    assert th["t_pass"] == pytest.approx(0.6) and th["t_block"] == pytest.approx(0.5)
    p2 = p.copy()
    p2[0] = np.nan
    a = M.automation(y, p2, th["t_pass"], th["t_block"])
    assert a["share_automated"] == pytest.approx(59 / 60)


def test_holm():
    adj = M.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03) and adj["c"] == pytest.approx(0.06) and adj["b"] == pytest.approx(0.06)


def test_label_split_scarce():
    assert label_split(273, 500, 500) == (137, 136)
    assert label_split(273, 517, 56) == (217, 56)    # AggreFact-CNN-like
    assert label_split(272, 111, 247) == (111, 161)  # WiCE-like


def test_error_classes(cfg):
    assert classify_http(cfg, "C", 429, b'{"error":{"code":"insufficient_quota"}}') == "quota_exhausted"
    assert classify_http(cfg, "C", 429, b'{"error":{"code":"rate_limit_exceeded"}}') == "rate_limited"
    assert classify_http(cfg, "B", 400, b'{"error":{"code":"safety","message":"x"}}') == "refused"
    assert classify_http(cfg, "B", 403, b'{"error":{"status":"BILLING_DISABLED"}}') == "quota_exhausted"
    assert classify_http(cfg, "A", 402, b'{"detail":"out of credits"}') == "quota_exhausted"
    assert classify_http(cfg, "A", 422, b'{"detail":[]}') == "bad_request"
    assert classify_http(cfg, "E", 503, b"") == "server"
    assert classify_http(cfg, "E", 401, b"") == "auth"

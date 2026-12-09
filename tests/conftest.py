"""Shared fixtures: a synthetic LLM-AggreFact-shaped dataset, a probe home in a temp dir,
and the mock vendor in a subprocess. No test makes a paid call."""

from __future__ import annotations

import json
import os
import random
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
PARTS = ["RAGTruth", "ClaimVerify", "FactCheck-GPT", "Reveal", "Lfqa", "ExpertQA", "AggreFact-CNN",
         "AggreFact-XSum", "TofuEval-MediaS", "TofuEval-MeetB", "Wice"]


def make_dataset(raw_dir: Path, n_test: int = 300, n_dev: int = 110, seed: int = 7) -> None:
    rng = random.Random(seed)
    raw_dir.mkdir(parents=True, exist_ok=True)
    for split, n in (("test", n_test), ("dev", n_dev)):
        lines = []
        i = 0
        for part in PARTS:
            for label in (0, 1):
                for k in range(n):
                    words = " ".join(rng.choice(["alpha", "beta", "gamma", "delta", "council", "news"])
                                     for _ in range(rng.randint(20, 400)))
                    hint = "SUPPORTED" if label == 1 else "UNSUPPORTED"
                    # a little label noise so the mock is not perfect
                    if rng.random() < 0.08:
                        hint = "UNSUPPORTED" if label == 1 else "SUPPORTED"
                    lines.append(json.dumps({"row_index": i, "dataset": part, "doc": f"{part} document {k}: {words}",
                                             "claim": f"claim {k} {hint} {rng.random():.6f}", "label": label}))
                    i += 1
        # one duplicate and one empty row to exercise eligibility
        lines.append(json.dumps({"row_index": i, "dataset": PARTS[0], "doc": "", "claim": "x", "label": 1}))
        lines.append(lines[0].replace('"row_index": 0', f'"row_index": {i + 1}'))
        (raw_dir / f"{split}.jsonl").write_text("\n".join(lines) + "\n")


def write_config(home: Path, overrides: dict | None = None) -> Path:
    base = yaml.safe_load((REPO / "probe.yaml").read_text())
    base["paths"] = {"home": str(home), "prompts": str(REPO / "prompts.yaml"),
                     "price_table": str(REPO / "prices/prices-2026-12-09.yaml"), "error_map": str(REPO / "errors.yaml")}
    base["dataset"]["revision"] = "synthetic"
    base["dataset"]["tokenizer"] = "chars4"
    base["runner"].update({"retry_delays_s": [0.01, 0.02, 0.04], "retry_wait_s": 0.3, "breaker_cooldown_s": 0.5,
                           "breaker_max_s": 30, "timeout_s": 2, "connect_timeout_s": 1, "watchdog_s": 3,
                           "heartbeat_s": 0.5, "progress_s": 3600, "metrics_s": 1, "stall_s": 60})
    base["bootstrap_resamples"] = 200

    def merge(a, b):
        for k, v in b.items():
            if isinstance(v, dict) and isinstance(a.get(k), dict):
                merge(a[k], v)
            else:
                a[k] = v
    merge(base, overrides or {})
    p = home / "probe.yaml"
    p.write_text(yaml.safe_dump(base, sort_keys=False))
    return p


SMALL = {"dataset": {"parts": {p: {"test_k": 30, "threshold_k": 10} for p in PARTS}, "subset_size": 22},
         "phases": [{"name": "warmup", "examples": 4, "concurrency": 4}, {"name": "main", "concurrency": 4},
                    {"name": "latency", "concurrency": 1}, {"name": "consistency", "concurrency": 4, "runs": [2, 3]},
                    {"name": "wording", "concurrency": 4}],
         "smoke_examples_per_label": 3}


def deep(base_parts, small):
    return small


@pytest.fixture
def home(tmp_path):
    h = tmp_path / "home"
    h.mkdir()
    make_dataset(h / "data" / "raw")
    return h


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class Mock:
    def __init__(self, tmp: Path, latency_ms: float = 1):
        self.port = free_port()
        self.faults = tmp / "faults.json"
        self.bill = tmp / "billed.log"
        self.faults.write_text(json.dumps({"rules": []}))
        env = {**os.environ, "MOCK_FAULTS": str(self.faults), "MOCK_BILL_LOG": str(self.bill),
               "MOCK_LATENCY_MS": str(latency_ms)}
        self.proc = subprocess.Popen([sys.executable, "-m", "probe.cli", "mock", "--port", str(self.port)],
                                     cwd=REPO, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", self.port), timeout=0.2).close()
                break
            except OSError:
                time.sleep(0.05)
        self.url = f"http://127.0.0.1:{self.port}"

    def set_faults(self, rules):
        self.faults.write_text(json.dumps({"rules": rules}))
        os.utime(self.faults, (time.time() + 1, time.time() + 1))

    def billed(self) -> list[dict]:
        if not self.bill.exists():
            return []
        return [json.loads(x) for x in self.bill.read_text().splitlines() if x.strip()]

    def stop(self):
        self.proc.send_signal(signal.SIGTERM)
        self.proc.wait(5)


@pytest.fixture
def mock(tmp_path, monkeypatch):
    m = Mock(tmp_path)
    monkeypatch.setenv("PROBE_ENDPOINT_OVERRIDE", m.url)
    for k in ("JEV_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.setenv(k, "test-key-not-real")
    yield m
    m.stop()


def probe(cfg_path: Path, *args, check=True, timeout=600, env=None) -> subprocess.CompletedProcess:
    r = subprocess.run([sys.executable, "-m", "probe.cli", "--config", str(cfg_path), *args], cwd=REPO,
                       capture_output=True, text=True, timeout=timeout, env={**os.environ, **(env or {})})
    if check and r.returncode not in (0,):
        raise AssertionError(f"probe {' '.join(args)} exited {r.returncode}\n{r.stdout}\n{r.stderr}")
    return r

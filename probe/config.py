"""Load probe.yaml, prompts.yaml, the price table and the error map, with their hashes."""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .util import sha256_file

SYSTEMS = ["A", "B", "C", "D", "E"]


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


@dataclass
class Config:
    path: Path
    raw: dict
    prompts: dict
    prices: dict
    error_map: dict
    hashes: dict = field(default_factory=dict)

    # -- convenience accessors -------------------------------------------------
    @property
    def home(self) -> Path:
        h = Path(self.raw["paths"].get("home", "."))
        return h if h.is_absolute() else (self.path.parent / h).resolve()

    @property
    def runs_dir(self) -> Path:
        return self.home / "runs"

    @property
    def cache_dir(self) -> Path:
        return self.home / "cache"

    @property
    def data_dir(self) -> Path:
        return self.home / "data"

    @property
    def runner(self) -> dict:
        return self.raw["runner"]

    @property
    def systems(self) -> dict:
        return self.raw["systems"]

    def system(self, s: str) -> dict:
        return self.raw["systems"][s]

    def vendor_of(self, s: str) -> str:
        return self.raw["systems"][s]["vendor"]

    def vendor(self, v: str) -> dict:
        return self.raw["vendors"][v]

    def vendor_keys(self, v: str) -> list[dict]:
        """Primary key first, then fallback keys in order (used when one runs out of credit)."""
        vc = self.vendor(v)
        return [{"key_env": vc["key_env"], "key_alias": vc["key_alias"]}] + list(vc.get("fallback_keys") or [])

    def systems_of_vendor(self, v: str) -> list[str]:
        return [s for s in SYSTEMS if s in self.systems and self.vendor_of(s) == v]

    def price(self, s: str) -> dict:
        return self.prices["systems"][s]

    def endpoint_base(self, s: str) -> str:
        """Base URL actually used for sending. PROBE_ENDPOINT_OVERRIDE points every system at a
        mock vendor for harness tests; it is recorded in the run manifest and in every cache entry,
        and never changes a request hash (only the path is hashed)."""
        override = os.environ.get("PROBE_ENDPOINT_OVERRIDE")
        return override.rstrip("/") if override else self.system(s)["base_url"].rstrip("/")

    def phase(self, name: str) -> dict:
        for p in self.raw["phases"]:
            if p["name"] == name:
                return p
        raise KeyError(name)

    @property
    def phase_names(self) -> list[str]:
        return [p["name"] for p in self.raw["phases"]]


def _resolve(base: Path, p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else (base / q)


def load_config(path: str | Path, overrides: dict | None = None) -> Config:
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text())
    if overrides:
        raw = deep_merge(raw, overrides)
    base = path.parent
    p = raw["paths"]
    prompts_path = _resolve(base, p["prompts"])
    prices_path = _resolve(base, p["price_table"])
    errors_path = _resolve(base, p["error_map"])
    prompts = yaml.safe_load(prompts_path.read_text())
    prices = yaml.safe_load(prices_path.read_text())
    error_map = yaml.safe_load(errors_path.read_text())
    from .util import canonical_json, sha256_bytes

    hashes = {
        # The effective config (after overrides) is what is hashed, so a test override is visible.
        "config": sha256_bytes(canonical_json(raw)),
        "config_file": sha256_file(path),
        "prompts": sha256_file(prompts_path),
        "price_table": sha256_file(prices_path),
        "error_map": sha256_file(errors_path),
    }
    cfg = Config(path=path, raw=raw, prompts=prompts, prices=prices, error_map=error_map, hashes=hashes)
    validate(cfg)
    return cfg


def validate(cfg: Config) -> None:
    errs = []
    for s, sc in cfg.systems.items():
        if s not in SYSTEMS:
            errs.append(f"unknown system {s}")
        for k in ("vendor", "adapter", "parser", "base_url", "path", "model"):
            if k not in sc:
                errs.append(f"system {s}: missing {k}")
        if sc.get("vendor") not in cfg.raw["vendors"]:
            errs.append(f"system {s}: vendor {sc.get('vendor')} not configured")
        if s not in cfg.prices.get("systems", {}):
            errs.append(f"system {s}: no price in price table")
        m = str(sc.get("model", ""))
        if "latest" in m:
            errs.append(f"system {s}: floating alias {m!r} is not allowed; pin a model ID")
    for w in ("A", "B"):
        if w not in cfg.prompts.get("wordings", {}):
            errs.append(f"prompts: wording {w} missing")
    caps = sum(v["cap_usd"] for v in cfg.raw["vendors"].values())
    if caps > cfg.raw["total_cap_usd"] + 1e-9:
        # Allowed by the spec (2 + 3 + 25 = 30), but never more than the total.
        errs.append(f"vendor caps sum to {caps} > total cap {cfg.raw['total_cap_usd']}")
    if errs:
        raise ValueError("config invalid:\n  " + "\n  ".join(errs))

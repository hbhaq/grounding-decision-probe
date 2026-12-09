"""Fetch, eligibility, token counts and the seeded, stratified sample (manual 10.5 to 10.8).

The sampler is deterministic: the same dataset commit, config and seed give a
byte-identical manifest.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..config import Config
from ..pipeline import StageStore
from ..util import canonical_json, fsync_write, sha256_file, sha256_text
from .tokens import TokenCounter

SAMPLER_VERSION = "sampler-v1"


def _rng(seed: int, *parts) -> np.random.Generator:
    tag = "|".join(str(p) for p in parts)
    sub = int.from_bytes(hashlib.sha256(tag.encode()).digest()[:8], "big")
    return np.random.default_rng([seed, sub])


# --------------------------------------------------------------------------- fetch
def fetch_dataset(cfg: Config) -> list[Path]:
    """Download both splits at the pinned revision into data/ as JSONL (read-only).

    Uses a local export if data/raw/<split>.jsonl already exists (tests and offline VMs)."""
    ds = cfg.raw["dataset"]
    raw_dir = cfg.data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for split in (ds["test_split"], ds["dev_split"]):
        p = raw_dir / f"{split}.jsonl"
        if not p.exists():
            if not ds.get("revision"):
                raise SystemExit(
                    "dataset.revision is not set in probe.yaml. Accept the LLM-AggreFact terms on Hugging Face, "
                    "record the dataset commit hash there, then run again."
                )
            from datasets import load_dataset  # optional extra: `uv sync --extra data`

            d = load_dataset(ds["name"], split=split, revision=ds["revision"], token=os.environ.get("HF_TOKEN"))
            lines = []
            for i, r in enumerate(d):
                lines.append(json.dumps({"row_index": i, "dataset": r["dataset"], "doc": r["doc"],
                                         "claim": r["claim"], "label": r["label"]}, ensure_ascii=False))
            fsync_write(p, ("\n".join(lines) + "\n").encode("utf-8"))
        out.append(p)
    return out


def load_split(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if line.strip():
                r = json.loads(line)
                r.setdefault("row_index", i)
                rows.append(r)
    return rows


# --------------------------------------------------------------------------- eligibility + tokens
def eligibility(rows: list[dict], parts: dict) -> tuple[list[dict], dict]:
    """Non-empty doc and claim, label 0/1, configured part, exact (doc, claim) duplicates removed."""
    excl = defaultdict(lambda: defaultdict(int))
    seen = set()
    keep = []
    for r in rows:
        part = r.get("dataset")
        if part not in parts:
            excl[str(part)]["part_not_in_scope"] += 1
            continue
        if not isinstance(r.get("doc"), str) or not r["doc"].strip() or not isinstance(r.get("claim"), str) or not r["claim"].strip():
            excl[part]["empty_doc_or_claim"] += 1
            continue
        if r.get("label") not in (0, 1):
            excl[part]["bad_label"] += 1
            continue
        key = (r["doc"], r["claim"])
        if key in seen:
            excl[part]["duplicate"] += 1
            continue
        seen.add(key)
        keep.append(r)
    return keep, {k: dict(v) for k, v in excl.items()}


def add_tokens(rows: list[dict], tc: TokenCounter, max_tokens: int) -> None:
    for r in rows:
        dt, ct = tc.count(r["doc"]), tc.count(r["claim"])
        r["truncated"] = False
        if dt + ct > max_tokens:
            r["doc"] = tc.truncate(r["doc"], max(1, max_tokens - ct))
            r["truncated"] = True
            dt = tc.count(r["doc"])
        r["doc_tokens"], r["claim_tokens"] = dt, ct


def add_terciles(rows: list[dict]) -> None:
    by_part = defaultdict(list)
    for r in rows:
        by_part[r["dataset"]].append(r)
    for part_rows in by_part.values():
        part_rows.sort(key=lambda r: (r["doc_tokens"], r["row_index"]))
        n = len(part_rows)
        for rank, r in enumerate(part_rows):
            r["length_tercile"] = min(2, (3 * rank) // max(1, n))


# --------------------------------------------------------------------------- allocation
def label_split(k: int, n_sup: int, n_uns: int) -> tuple[int, int]:
    k_sup, k_uns = math.ceil(k / 2), k // 2
    if n_uns < k_uns:
        k_uns, k_sup = n_uns, k - n_uns
    elif n_sup < k_sup:
        k_sup, k_uns = n_sup, k - n_sup
    if k_sup > n_sup or k_uns > n_uns:
        raise ValueError(f"not enough rows: need {k}, have {n_sup}+{n_uns}")
    return k_sup, k_uns


def take_stratum(rows: list[dict], k: int, rng: np.random.Generator) -> tuple[list[dict], list[dict]]:
    """Shuffle within length terciles and take k, proportionally across terciles.
    Returns (chosen, reserve-in-replacement-order)."""
    by_t = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["row_index"]):
        by_t[r["length_tercile"]].append(r)
    terc = sorted(by_t)
    for t in terc:
        idx = rng.permutation(len(by_t[t]))
        by_t[t] = [by_t[t][i] for i in idx]
    n = sum(len(by_t[t]) for t in terc)
    if k > n:
        raise ValueError(f"stratum too small: need {k}, have {n}")
    exact = {t: k * len(by_t[t]) / n for t in terc}
    quota = {t: min(len(by_t[t]), int(math.floor(exact[t]))) for t in terc}
    rem = k - sum(quota.values())
    for t in sorted(terc, key=lambda t: (-(exact[t] - math.floor(exact[t])), t)):
        if rem == 0:
            break
        if quota[t] < len(by_t[t]):
            quota[t] += 1
            rem -= 1
    while rem > 0:  # capacity spill-over
        for t in terc:
            if rem and quota[t] < len(by_t[t]):
                quota[t] += 1
                rem -= 1
    chosen, reserve = [], []
    for t in terc:
        chosen += by_t[t][: quota[t]]
        reserve += by_t[t][quota[t]:]
    return chosen, reserve


def draw(cfg: Config, test_rows: list[dict], dev_rows: list[dict]) -> tuple[list[dict], dict]:
    seed = cfg.raw["seed"]
    parts = cfg.raw["dataset"]["parts"]
    report = {"parts": {}, "seed": seed}
    sampled = []
    reserves = {}
    for split_name, rows, set_name, kkey in (("test", test_rows, "test", "test_k"), ("dev", dev_rows, "threshold", "threshold_k")):
        by_pl = defaultdict(list)
        for r in rows:
            by_pl[(r["dataset"], r["label"])].append(r)
        for part, pc in parts.items():
            k = pc[kkey]
            sup, uns = by_pl.get((part, 1), []), by_pl.get((part, 0), [])
            k_sup, k_uns = label_split(k, len(sup), len(uns))
            for label, pool, kk in ((1, sup, k_sup), (0, uns, k_uns)):
                chosen, reserve = take_stratum(pool, kk, _rng(seed, split_name, part, label))
                reserves[f"{set_name}|{part}|{label}"] = [r["row_index"] for r in reserve]
                for r in chosen:
                    sampled.append({**r, "set": set_name, "split": split_name})
            rep = report["parts"].setdefault(pc["display"], {})
            n_avail = len(sup) + len(uns)
            rep[set_name] = {"k": k, "supported": k_sup, "unsupported": k_uns, "eligible": n_avail,
                             "eligible_supported_share": round(len(sup) / n_avail, 4) if n_avail else None}
    # Subsets from the test set, stratified by part and label (they may overlap).
    test_sample = [r for r in sampled if r["set"] == "test"]
    by_pl = defaultdict(list)
    for r in test_sample:
        by_pl[(r["dataset"], r["label"])].append(r)
    n_sub = cfg.raw["dataset"]["subset_size"]
    plist = list(parts)
    base, extra = divmod(n_sub, len(plist))
    for sub in ("consistency", "wording", "latency"):
        for i, part in enumerate(plist):
            k = base + (1 if i < extra else 0)
            sup, uns = by_pl[(part, 1)], by_pl[(part, 0)]
            ks, ku = label_split(k, len(sup), len(uns))
            for label, pool, kk in ((1, sup, ks), (0, uns, ku)):
                pool = sorted(pool, key=lambda r: r["row_index"])
                idx = _rng(seed, "subset", sub, part, label).permutation(len(pool))[:kk]
                for j in idx:
                    pool[j].setdefault("subsets", []).append(sub)
    # Seeded run order over every sampled example.
    sampled.sort(key=lambda r: (r["set"], r["dataset"], r["row_index"]))
    order = _rng(seed, "order").permutation(len(sampled))
    manifest = []
    for pos, j in enumerate(order):
        r = sampled[j]
        pc = parts[r["dataset"]]
        subsets = sorted(r.get("subsets", []))
        manifest.append({
            "claim_id": f"{pc['display']}-{r['split']}-{r['row_index']:05d}",
            "set": r["set"],
            "subsets": subsets,
            "consistency": "consistency" in subsets,
            "wording": "wording" in subsets,
            "latency": "latency" in subsets,
            "dataset": r["dataset"],
            "part": pc["display"],
            "group": pc["group"],
            "split": r["split"],
            "row_index": r["row_index"],
            "label": int(r["label"]),
            "doc_tokens": r["doc_tokens"],
            "claim_tokens": r["claim_tokens"],
            "length_tercile": r["length_tercile"],
            "truncated": bool(r["truncated"]),
            "doc_sha256": sha256_text(r["doc"]),
            "claim_sha256": sha256_text(r["claim"]),
            "order_position": pos,
            "doc": r["doc"],
            "claim": r["claim"],
        })
    for r in sampled:
        r.pop("subsets", None)
    report["reserves"] = {k: v[:50] for k, v in reserves.items()}  # first replacements per stratum
    report["n_test"] = sum(1 for m in manifest if m["set"] == "test")
    report["n_threshold"] = sum(1 for m in manifest if m["set"] == "threshold")
    report["subsets"] = {s: sum(1 for m in manifest if m[s]) for s in ("consistency", "wording", "latency")}
    return manifest, report


# --------------------------------------------------------------------------- stage driver
def manifest_path(cfg: Config) -> Path:
    rev = (cfg.raw["dataset"].get("revision") or "local")[:12]
    return cfg.data_dir / "sample" / f"manifest-{cfg.raw['seed']}-{rev}.jsonl"


def run_sampler(cfg: Config, force: bool = False, on_event=None) -> Path:
    """fetch -> eligibility -> tokenize -> sample, each an idempotent stage."""
    store = StageStore(cfg.home / "pipeline.sqlite", on_event)
    ds = cfg.raw["dataset"]
    work = cfg.data_dir / "work"
    work.mkdir(parents=True, exist_ok=True)

    _, fetched = store.run("fetch", SAMPLER_VERSION, {"dataset": ds["name"], "revision": ds.get("revision")},
                           lambda: fetch_dataset(cfg), force=force)

    elig_out = work / "eligible.jsonl"
    excl_out = work / "exclusions.json"

    def _elig():
        out_rows, excl = [], {}
        for split in (ds["test_split"], ds["dev_split"]):
            rows = load_split(cfg.data_dir / "raw" / f"{split}.jsonl")
            found = sorted({str(r.get("dataset")) for r in rows})
            missing = [p for p in ds["parts"] if p not in found]
            if missing:
                raise SystemExit(f"parts {missing} not found in split {split}; names found: {found}")
            keep, ex = eligibility(rows, ds["parts"])
            excl[split] = ex
            for r in keep:
                out_rows.append({**r, "split_name": split})
        fsync_write(elig_out, b"".join(canonical_json(r) + b"\n" for r in out_rows), mode=None)
        fsync_write(excl_out, canonical_json(excl), mode=None)
        return [elig_out, excl_out]

    _, elig = store.run("eligibility", SAMPLER_VERSION, {"fetched": fetched, "parts": ds["parts"]}, _elig, force=force)

    tok_out = work / "tokenized.jsonl"

    def _tok():
        tc = TokenCounter(cfg.cache_dir / "tokens.sqlite", ds["tokenizer"])
        rows = load_split(elig_out)
        add_tokens(rows, tc, ds["max_tokens"])
        tc.close()
        fsync_write(tok_out, b"".join(canonical_json(r) + b"\n" for r in rows), mode=None)
        return [tok_out]

    _, toks = store.run("tokenize", SAMPLER_VERSION, {"eligible": elig, "tokenizer": ds["tokenizer"],
                                                       "max_tokens": ds["max_tokens"]}, _tok, force=force)

    mpath = manifest_path(cfg)
    rpath = mpath.with_suffix(".report.json")

    def _sample():
        rows = load_split(tok_out)
        test = [r for r in rows if r["split_name"] == ds["test_split"]]
        dev = [r for r in rows if r["split_name"] == ds["dev_split"]]
        for group in (test, dev):
            add_terciles(group)
        manifest, report = draw(cfg, test, dev)
        report["exclusions"] = json.loads(excl_out.read_text())
        if mpath.exists():
            os.chmod(mpath, 0o644)
        fsync_write(mpath, b"".join(canonical_json(m) + b"\n" for m in manifest))  # read-only
        if rpath.exists():
            os.chmod(rpath, 0o644)
        fsync_write(rpath, json.dumps(report, indent=2, sort_keys=True).encode())
        return [mpath, rpath]

    store.run("sample", SAMPLER_VERSION, {"tokenized": toks, "seed": cfg.raw["seed"], "parts": ds["parts"],
                                          "subset_size": ds["subset_size"]}, _sample, force=force)
    store.close()
    return mpath


def load_manifest(path: str | Path) -> list[dict]:
    return load_split(Path(path))


def manifest_hash(path: str | Path) -> str:
    return sha256_file(path)

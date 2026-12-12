"""Per-batch checkpoints for model runs, so a container restart loses at most one batch.

A batch result is stored under a SHA-256 of everything that determines it (model id and revision,
patch layer, prompts, positions, patch vectors, decode length). A rerun with identical inputs loads
the stored result instead of recomputing it, so resumed runs give the same numbers as uninterrupted
ones. Set LAB_MEMO=0 to disable. Files live in cache/memo/ (gitignored; delete freely).
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MEMO_DIR = os.environ.get("LAB_MEMO_DIR", os.path.join(ROOT, "cache", "memo"))
VERSION = "v1"  # bump if the decode/patch semantics change


def enabled() -> bool:
    return os.environ.get("LAB_MEMO", "1") != "0"


def key(*parts) -> str:
    h = hashlib.sha256(VERSION.encode())
    for p in parts:
        if isinstance(p, np.ndarray):
            h.update(str(p.dtype).encode() + str(p.shape).encode())
            h.update(np.ascontiguousarray(p).tobytes())
        else:
            h.update(json.dumps(p, sort_keys=True, default=str).encode())
        h.update(b"\x00")
    return h.hexdigest()


def _path(k: str) -> str:
    return os.path.join(MEMO_DIR, k[:2], k + ".json")


def load(k: str):
    if not enabled():
        return None
    p = _path(k)
    if not os.path.exists(p):
        return None
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):  # partial write from a killed process
        return None


def save(k: str, value) -> None:
    if not enabled():
        return
    p = _path(k)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + f".tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(value, f)
    os.replace(tmp, p)  # atomic: a kill never leaves a half-written checkpoint

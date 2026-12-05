"""Frozen parameter set (spec §25). Read-only: changing a value means a new version v11.1.x."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import MappingProxyType

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


def load_params(name: str = "11.1-MANUAL") -> MappingProxyType:
    raw = (CONFIG_DIR / f"{name}.json").read_bytes()
    data = json.loads(raw)
    data["_hash"] = hashlib.sha256(raw).hexdigest()[:12]
    return MappingProxyType(data)


P = load_params()

PAIRS_ALL = list(P["universe_execute"]) + list(P["universe_observe"])
CURRENCIES = ["USD", "EUR", "GBP", "JPY", "CHF", "AUD"]


def split(pair: str) -> tuple[str, str]:
    base, quote = pair.split("/")
    return base, quote


def pip_size(pair: str) -> float:
    return 0.01 if pair.endswith("JPY") else 0.0001

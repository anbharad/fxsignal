"""Phase 0A research variants (controlled ablation, 2021–2023 only). Pre-registered 5 Dec 2026 BEFORE any run.

A  control: v11.1 as frozen.
B  formation window only: the sweep search (scan open) starts earlier; entry windows, clocks (P08/P09/P10),
   latest order 16:00, hard exit 17:00 and every check unchanged. Setup freshness = the unchanged clocks:
   a sweep older than 12 M15 without BOS expires; nothing carries across windows or days.
   Formation starts: NY windows 12:00 (all pairs); EUR/CHF, EUR/AUD London 07:00; USD/JPY London 06:00.
C  target model only: objective = nearest unswept level of PDH, PWH or H4 swing high (20 trading days).
   Asian/London highs, H1 swings and H1 equal highs are ignored as targets (no intervening-obstacle rule).
   Still pre-registered at BOS close, R:R >= 2.0, TP = objective - 1 spread. Nothing else changes.
D  B + C.
"""
from __future__ import annotations

import copy

from .params import P  # frozen original; never mutated

_FORMATION_NY = "12:00"
_FORMATION_LDN = {"EUR/CHF": "07:00", "EUR/AUD": "07:00", "USD/JPY": "06:00"}
_EXTERNAL = ["PDH", "PWH", "H4_SWING_HIGH"]

VARIANTS = {"A": {}, "B": {"formation": True}, "C": {"targets": _EXTERNAL}, "D": {"formation": True, "targets": _EXTERNAL}}
_ORIG = dict(P)


def apply(name: str) -> dict:
    """Swap in a research P-set for one variant by rebinding P in the engine modules (workers only; the frozen
    11.1-MANUAL P-set object itself is never modified, and the live app never calls this)."""
    import importlib
    from types import MappingProxyType
    v = VARIANTS[name]
    data = copy.deepcopy(_ORIG)
    data["_hash"] = f"{_ORIG['_hash']}-research-{name}"
    if v.get("formation"):
        for pair, wins in data["windows"].items():
            new = []
            for start, end, scan in wins:
                scan = _FORMATION_LDN.get(pair, scan) if start < "12:00" else _FORMATION_NY
                new.append([start, end, scan])
            data["windows"][pair] = new
    if v.get("targets"):
        data["X_objective_kinds"] = list(v["targets"])
    newp = MappingProxyType(data)
    for m in ("params", "engine", "levels", "risk", "indicators", "daily", "signal", "macro", "replay"):
        mod = importlib.import_module(f"fxsignal.{m}")
        if hasattr(mod, "P"):
            mod.P = newp
    return {"variant": name, "hash": data["_hash"], "windows": data["windows"], "objective_kinds": data.get("X_objective_kinds")}

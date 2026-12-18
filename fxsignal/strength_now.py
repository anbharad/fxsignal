"""Currency strength now — hourly "fundamental strength" gauge (DISPLAY ONLY, not a forecast, never trades).

What it shows per currency (USD EUR GBP JPY CHF AUD), for the last 1h and 4h:
  * price move    — the currency's strength change vs the six-currency mean, in bp (measured)
  * driver-implied — the move that the market drivers explain: own bond future, own stock index vs the others,
                     global risk mood (VIX, US 500, gold) x safe-haven weight, copper+oil (AUD), dollar index (USD)
  * why           — the drivers that contributed most (path attributions of the tree model)
Research basis (repo research/lab/fs2_run.py, fs1h_run.py; project docs FS2, RANK01): the same-window description
gets ~62-64% of currency pairs in the right order (chance 50%) in every year 2015-2025; forecasting the NEXT 1h/4h
does not work (51%). So nothing here is a prediction.

The feature code below is shared by the offline training script (research/lab/sn_train.py, Dukascopy history) and
the live app (Capital.com candles), so both build the inputs identically. The model is stored as plain JSON trees
(data/models/strength_now_{1h,4h}.json) and evaluated with numpy — no LightGBM needed at runtime.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

CCY = ["USD", "EUR", "GBP", "JPY", "CHF", "AUD"]
HAVEN = {"JPY": 1.0, "CHF": 1.0, "USD": 0.5, "EUR": 0.0, "GBP": -0.5, "AUD": -1.0}
BOND = {"USD": "BOND_USD", "EUR": "BOND_EUR", "GBP": "BOND_GBP"}
EQ = {"USD": "EQ_USD", "EUR": "EQ_EUR", "GBP": "EQ_GBP", "JPY": "EQ_JPY", "CHF": "EQ_CHF", "AUD": "EQ_AUD"}
FFILL_LIMIT = 3          # hours a driver price may be carried forward (same as training)

# driver key -> Dukascopy instrument (training) and Capital.com search terms + name pattern (live)
DRIVERS = {
    "BOND_USD": ("ustbondtrusd", ["US Treasury Bond", "Treasury Bond"], r"treasury bond", r"ultra|t-note|note"),
    "BOND_EUR": ("bundtreur", ["German Bund", "Bund"], r"\bbund\b", r"buxl|bobl|schatz"),
    "BOND_GBP": ("ukgilttrgbp", ["Long Gilt", "Gilt"], r"gilt", r"short|medium"),
    "EQ_USD": ("usa500idxusd", ["US 500", "US500"], r"\bus ?500\b", r"equal|vix"),
    "EQ_EUR": ("deuidxeur", ["Germany 40", "DE40"], r"germany ?40|\bde ?40\b", r"mid|tech"),
    "EQ_GBP": ("gbridxgbp", ["UK 100", "UK100"], r"\buk ?100\b", r""),
    "EQ_JPY": ("jpnidxjpy", ["Japan 225", "J225"], r"japan ?225|\bj ?225\b", r""),
    "EQ_CHF": ("cheidxchf", ["Switzerland 20", "Swiss 20", "SMI"], r"(switzerland|swiss) ?20|\bsmi\b", r"mid"),
    "EQ_AUD": ("ausidxaud", ["Australia 200", "AU200"], r"australia ?200|\bau ?200\b", r""),
    "VIX": ("volidxusd", ["VIX", "Volatility Index"], r"\bvix\b|volatility index", r"etf|short|long"),
    "GOLD": ("xauusd", ["Gold"], r"^gold\b", r"miner|etf|trust|fields|corp|resources"),
    "BRENT": ("brentcmdusd", ["Brent"], r"brent", r"etf"),
    "COPPER": ("coppercmdusd", ["Copper"], r"^copper\b", r"miner|etf|corp"),
    "DXY": ("dollaridxusd", ["US Dollar Index", "Dollar Index"], r"dollar index", r"etf"),
}
LABEL = {"bond": "Own bonds", "bond_rel": "Own bonds vs others", "eq_rel": "Own stocks vs others",
         "vix_h": "Risk mood: VIX", "spx_h": "Risk mood: US stocks", "gold_h": "Risk mood: gold",
         "comm": "Copper & oil", "dxy": "Dollar index", "hour": "Time of day", "wday": "Weekday"}
FEATURE_BASES = ["bond", "bond_rel", "eq_rel", "vix_h", "spx_h", "gold_h", "comm", "dxy"]


def features(k: int) -> list[str]:
    return [f"{b}{k}" for b in FEATURE_BASES] + ["hour", "wday"]


# ------------------------------------------------------------------ shared feature code
def strength_index(close: dict[str, pd.Series]) -> pd.DataFrame:
    """bp strength vs the equal-weight six-currency mean from EURUSD, GBPUSD, USDJPY, USDCHF, EURAUD closes."""
    idx = None
    for s in close.values():
        idx = s.index if idx is None else idx.union(s.index)
    c = {p: s.reindex(idx).ffill() for p, s in close.items()}
    L = pd.DataFrame({"USD": 0.0, "EUR": np.log(c["EURUSD"]), "GBP": np.log(c["GBPUSD"]), "JPY": -np.log(c["USDJPY"]),
                      "CHF": -np.log(c["USDCHF"]), "AUD": np.log(c["EURUSD"]) - np.log(c["EURAUD"])}, index=idx)
    L = L[(L.index.dayofweek < 5) & L.notna().all(axis=1).to_numpy()]
    return L.sub(L.mean(axis=1), axis=0) * 1e4


def align_drivers(logp: dict[str, pd.Series], index: pd.DatetimeIndex) -> pd.DataFrame:
    """Log prices of each driver on the FX hour grid, carried forward at most FFILL_LIMIT hours."""
    out = {}
    for k in DRIVERS:
        s = logp.get(k)
        if s is None or not len(s):
            out[k] = pd.Series(np.nan, index=index)
            continue
        s = s[~s.index.duplicated(keep="last")].sort_index()
        out[k] = s.reindex(index.union(s.index)).ffill(limit=FFILL_LIMIT).reindex(index)
    return pd.DataFrame(out, index=index)


def driver_features(D: pd.DataFrame, k: int) -> dict[str, pd.DataFrame]:
    """Per-currency driver moves over the last k hours (bp). D = align_drivers(...)."""
    chg = (D - D.shift(k)) * 1e4
    f = {}
    ball = pd.DataFrame({c: chg[BOND[c]] for c in BOND})
    f["bond"] = pd.DataFrame({c: ball[c] if c in BOND else np.nan for c in CCY}, index=D.index)
    f["bond_rel"] = f["bond"].sub(ball.mean(axis=1), axis=0)
    eq = pd.DataFrame({c: chg[EQ[c]] for c in CCY})
    f["eq_rel"] = eq.sub(eq.mean(axis=1), axis=0)
    for n, key in (("vix_h", "VIX"), ("spx_h", "EQ_USD"), ("gold_h", "GOLD")):
        f[n] = pd.DataFrame({c: chg[key] * HAVEN[c] for c in CCY})
    comm = (chg["COPPER"] + chg["BRENT"]) / 2
    f["comm"] = pd.DataFrame({c: comm if c == "AUD" else 0.0 * comm for c in CCY})
    f["dxy"] = pd.DataFrame({c: chg["DXY"] if c == "USD" else 0.0 * chg["DXY"] for c in CCY})
    return {f"{n}{k}": v for n, v in f.items()}


def long_frame(feats: dict[str, pd.DataFrame], index: pd.DatetimeIndex, y: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """One row per (hour, currency). Berlin hour and weekday of the bar's open time, as in training."""
    loc = index.tz_convert("Europe/Berlin")
    rows = []
    for j, c in enumerate(CCY):
        d = pd.DataFrame({n: v[c].to_numpy() for n, v in feats.items()})
        d["hour"], d["wday"] = np.asarray(loc.hour), np.asarray(loc.dayofweek)
        d["t"], d["ccy"], d["ci"] = np.arange(len(index)), c, j
        if y is not None:
            d["y"] = y[c].to_numpy()
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


# ------------------------------------------------------------------ numpy tree model (exported from LightGBM)
@dataclass
class TreeModel:
    features: list[str]
    trees: list[dict]                      # arrays: feat, thr, dleft, mtype, left, right, value (node), leaf
    meta: dict = field(default_factory=dict)

    @staticmethod
    def from_lightgbm(booster, meta: Optional[dict] = None) -> "TreeModel":
        dump = booster.dump_model()
        names = dump["feature_names"]
        trees = []
        for t in dump["tree_info"]:
            nodes = []

            def walk(n):
                i = len(nodes)
                nodes.append(None)
                if "leaf_value" in n:
                    nodes[i] = (-1, 0.0, 1, 0, -1, -1, float(n["leaf_value"]))
                else:
                    li = walk(n["left_child"])
                    ri = walk(n["right_child"])
                    mt = {"None": 0, "Zero": 1, "NaN": 2}[n.get("missing_type", "None")]
                    nodes[i] = (int(n["split_feature"]), float(n["threshold"]), int(bool(n["default_left"])), mt,
                                li, ri, float(n["internal_value"]))
                return i

            walk(t["tree_structure"])
            arr = list(zip(*nodes))
            trees.append({"feat": list(arr[0]), "thr": list(arr[1]), "dleft": list(arr[2]), "mtype": list(arr[3]),
                          "left": list(arr[4]), "right": list(arr[5]), "value": list(arr[6])})
        return TreeModel(names, trees, meta or {})

    def save(self, path: Path):
        Path(path).write_text(json.dumps({"features": self.features, "trees": self.trees, "meta": self.meta},
                                         separators=(",", ":")))

    @staticmethod
    def load(path: Path) -> "TreeModel":
        j = json.loads(Path(path).read_text())
        return TreeModel(j["features"], j["trees"], j.get("meta", {}))

    def _go_left(self, x: float, thr: float, dleft: int, mtype: int) -> bool:
        if np.isnan(x):
            if mtype == 2:
                return bool(dleft)
            x = 0.0
        if mtype == 1 and abs(x) <= 1e-35:
            return bool(dleft)
        return x <= thr

    def predict(self, X: pd.DataFrame, contrib: bool = False):
        """Prediction per row; with contrib=True also path attributions per feature (sum + bias = prediction)."""
        A = X[self.features].to_numpy(dtype=float)
        n, m = A.shape
        pred = np.zeros(n)
        C = np.zeros((n, m)) if contrib else None
        bias = 0.0
        for t in self.trees:
            feat, thr, dl, mt, lf, rt, val = t["feat"], t["thr"], t["dleft"], t["mtype"], t["left"], t["right"], t["value"]
            bias += val[0] if feat[0] >= 0 else 0.0
            for r in range(n):
                i = 0
                while feat[i] >= 0:
                    nxt = lf[i] if self._go_left(A[r, feat[i]], thr[i], dl[i], mt[i]) else rt[i]
                    if contrib:
                        C[r, feat[i]] += val[nxt] - val[i]
                    i = nxt
                pred[r] += val[i]
        if contrib:
            return pred, C, bias
        return pred


def explain(model: TreeModel, X: pd.DataFrame, top: int = 2) -> list[str]:
    """Top drivers per row, grouped by input family, e.g. 'Own bonds +3.1 · Risk mood: US stocks −1.2'."""
    _, C, _ = model.predict(X, contrib=True)
    fams = [re.sub(r"\d+$", "", f) for f in model.features]
    out = []
    for r in range(len(X)):
        g: dict[str, float] = {}
        for f, v in zip(fams, C[r]):
            g[f] = g.get(f, 0.0) + v
        best = sorted(g.items(), key=lambda kv: -abs(kv[1]))[:top]
        out.append(" · ".join(f"{LABEL.get(f, f)} {v:+.1f}" for f, v in best if abs(v) >= 0.05) or "—")
    return out


# ------------------------------------------------------------------ live (Capital.com) helpers
def pick_market(markets: list[dict], pattern: str, exclude: str) -> Optional[dict]:
    """Choose the Capital.com market for a driver: name matches, not excluded; undated/spot first, then nearest expiry."""
    cand = []
    for m in markets:
        name = str(m.get("instrumentName", ""))
        if not re.search(pattern, name, re.I) or (exclude and re.search(exclude, name, re.I)):
            continue
        exp = str(m.get("expiry", "-") or "-")
        dated = exp not in ("-", "", "DFB", "None")
        spot = "spot" in name.lower() or not dated
        try:
            exp_ts = pd.Timestamp(exp) if dated else pd.Timestamp.min
        except Exception:
            exp_ts = pd.Timestamp.max
        cand.append((0 if spot else 1, exp_ts, len(name), m))
    if not cand:
        return None
    cand.sort(key=lambda c: (c[0], c[1], c[2]))
    return cand[0][3]


def resolve_epics(client, overrides: Optional[dict] = None) -> dict[str, dict]:
    """driver key -> {'epic', 'name', 'how'}; overrides = {'BOND_EUR': 'FGBL...'} from data/strength_epics.json."""
    overrides = overrides or {}
    out = {}
    for key, (_, terms, pat, exc) in DRIVERS.items():
        if overrides.get(key):
            out[key] = {"epic": overrides[key], "name": "(override)", "how": "override"}
            continue
        found = None
        for term in terms:
            try:
                found = pick_market(client.search_markets(term), pat, exc)
            except Exception as e:  # network / API error: report, do not guess
                out[key] = {"epic": None, "name": "", "how": f"SOURCE_ERROR {str(e)[:80]}"}
                break
            if found:
                break
        if key not in out:
            out[key] = ({"epic": found["epic"], "name": found.get("instrumentName", ""), "how": "search"} if found
                        else {"epic": None, "name": "", "how": "MISSING (no matching market)"})
    return out


def driver_status(series: Optional[pd.Series], now: pd.Timestamp) -> tuple[str, str]:
    if series is None or not len(series):
        return "MISSING", "—"
    age_h = (now - series.index[-1]).total_seconds() / 3600 - 1      # candle open time -> close
    last = series.index[-1].tz_convert("Europe/Berlin").strftime("%a %d %b %H:%M")
    if age_h <= 1.5:
        return "FRESH", last
    if age_h <= FFILL_LIMIT:
        return "DELAYED", last
    return "STALE (not used)", last


def snapshot(model1: TreeModel, model4: TreeModel, si: pd.DataFrame, D: pd.DataFrame) -> pd.DataFrame:
    """Table for the latest complete hour: price move and driver-implied move for 1h/4h, 24h price move, reasons."""
    rows = {}
    for k, model in ((1, model1), (4, model4)):
        feats = driver_features(D, k)
        X = long_frame(feats, D.index)
        X = X[X.t == len(D.index) - 1].sort_values("ci")
        pred = model.predict(X)
        why = explain(model, X)
        for c, p, w in zip(CCY, pred, why):
            r = rows.setdefault(c, {})
            r[f"{k}h price"] = si[c].iloc[-1] - si[c].iloc[-1 - k] if len(si) > k else np.nan
            r[f"{k}h drivers"] = p
            r[f"why ({k}h)"] = w
    for c in CCY:
        rows[c]["24h price"] = si[c].iloc[-1] - si[c].iloc[-25] if len(si) > 24 else np.nan
    t = pd.DataFrame(rows).T
    return t.sort_values("4h drivers", ascending=False)


# ------------------------------------------------------------------ next-4h forecast (weak tilt, with confidence)
NEXT4_FEATURES = ["m1", "m2", "m4", "m8", "m24", "m120", "hour", "wday"]
CONF_LABELS = ["very low", "low", "medium", "high", "very high"]


def clean_features(si: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Each currency's own strength change over the last 1/2/4/8/24/120 hours (bp) — the only next-4h inputs."""
    return {f"m{k}": si - si.shift(k) for k in (1, 2, 4, 8, 24, 120)}


def next4h_forecast(model: TreeModel, si: pd.DataFrame) -> pd.Series:
    """Forecast score per currency for the next 4 hours, made at the close of the last bar in si (bp scale)."""
    X = long_frame(clean_features(si), si.index)
    X = X[X.t == len(si.index) - 1].sort_values("ci")
    return pd.Series(model.predict(X), index=CCY)


def confidence(gap: float, edges: list[float]) -> int:
    """0..4 bucket from the size of a forecast gap, using the frozen quintile edges stored with the model."""
    return int(np.searchsorted(np.asarray(edges, dtype=float), abs(gap)))


def pair_tilt(fc: pd.Series, pair: str) -> float:
    """Forecast gap for a pair 'BASE/QUOTE': > 0 = base expected to gain vs quote over the next 4h."""
    b, q = pair.split("/")
    return float(fc[b] - fc[q])

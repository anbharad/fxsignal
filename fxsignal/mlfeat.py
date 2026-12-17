"""Shared dataset for ML01/ML03: OHLC-only features, triple-barrier labels (engine), per-bar sequence inputs."""
import numpy as np
import pandas as pd
from fxsignal import tech


def build(H1, t_run):
    USDSIGN = {"EURUSD": -1, "GBPUSD": -1, "USDJPY": 1, "USDCHF": 1, "EURCHF": 0, "EURAUD": 0}   # + = pair up when USD up
    bars, arr, feats = {}, {}, {}
    for p in tech.PAIRS:
        b = tech.build_bars(tech.load_h1(H1, p), p)
        bars[p], arr[p] = b, t_run.arrays(b)
        h4 = b.h4
        o, h, l, c = h4["open"], h4["high"], h4["low"], h4["close"]
        A = tech.atr(h, l, c, 14)
        an = A / c
        m_, up, lo = tech.bollinger(c)
        f = pd.DataFrame(index=h4.index)
        lr = np.log(c)
        for k in (1, 2, 4, 8, 20):
            f[f"ret{k}"] = (lr - lr.shift(k)) / an
        f["atr_pct"] = an.rolling(500, min_periods=100).rank(pct=True)
        f["rsi2"], f["rsi14"] = tech.rsi(c, 2), tech.rsi(c, 14)
        f["bbw_pct"] = ((up - lo) / m_).rolling(500, min_periods=100).rank(pct=True)
        for n in (20, 50, 200):
            f[f"d_ema{n}"] = (c - tech.ema(c, n)) / A
        f["adx"] = tech.adx(h, l, c, 14)
        f["range_atr"] = (h - l) / A
        f["clv"] = ((c - l) / (h - l)).where(h > l, 0.5)
        f["hour"] = pd.DatetimeIndex(h4.index).hour
        f["wday"] = pd.DatetimeIndex(h4.index).dayofweek
        f["r1raw"], f["r4raw"] = lr.diff(), lr.diff(4)
        feats[p] = f
    # cross-pair features aligned on the H4 key
    R1 = pd.DataFrame({p: feats[p]["r1raw"] for p in tech.PAIRS})
    R4 = pd.DataFrame({p: feats[p]["r4raw"] for p in tech.PAIRS})
    usd1 = sum(USDSIGN[p] * R1[p] for p in tech.PAIRS if USDSIGN[p]) / 4
    usd4 = sum(USDSIGN[p] * R4[p] for p in tech.PAIRS if USDSIGN[p]) / 4
    act4 = R4.abs().mean(axis=1)
    for p in tech.PAIRS:
        f = feats[p]
        f["usd_mom1"] = usd1.reindex(f.index) * 1e4 * (USDSIGN[p] if USDSIGN[p] else 0)
        f["usd_mom4"] = usd4.reindex(f.index) * 1e4 * (USDSIGN[p] if USDSIGN[p] else 0)
        f["mkt_act4"] = act4.reindex(f.index).rolling(500, min_periods=100).rank(pct=True)
    FE = [c for c in feats[tech.PAIRS[0]].columns if c not in ("r1raw", "r4raw")]

    # labels: long trade outcome from every bar (engine, stop/target 1.5 ATR, 30 bars)
    rows = []
    for p in tech.PAIRS:
        A = arr[p]
        n = len(bars[p].h4)
        ts = np.arange(n - 1, dtype=np.int64)
        F0 = np.zeros(n, bool)
        rl = tech.run_random(ts, np.ones(len(ts), np.int64), 1.5, A["o4"], A["h4h"], A["l4l"], A["c4"], A["atr4"],
                             A["h1s"], A["h1e"], A["mo"], A["mh"], A["ml"], F0, F0, 0, 0.0, 1.0, 30)
        d = feats[p].iloc[:-1].copy()
        d["rl"] = rl
        d["pair"], d["t"] = p, ts
        d["time"] = pd.DatetimeIndex(bars[p].h4["t_open"].values[:-1])
        rows.append(d)
    X = pd.concat(rows, ignore_index=True)
    X["time"] = pd.to_datetime(X["time"], utc=True)
    X = X[X.time >= "2010-01-01"].dropna(subset=FE + ["rl"]).reset_index(drop=True)
    X["y"] = (X.rl > 0).astype(int)
    X["yr"] = X.time.dt.year
    print(f"ML01 dataset: {len(X):,} bar-samples, 6 pairs, {X.time.min().date()} .. {X.time.max().date()}, "
        f"label mean {X.y.mean():.3f}")

    # per-bar sequence inputs for RNNs (ATR-normalised, clipped)
    seq = {}
    for p in tech.PAIRS:
        h4 = bars[p].h4
        o, h, l, c = (np.log(h4[k]) for k in ("open", "high", "low", "close"))
        an = (tech.atr(h4["high"], h4["low"], h4["close"], 14) / h4["close"]).shift(1)
        pc = c.shift(1)
        hr = pd.DatetimeIndex(h4.index).hour
        S = pd.DataFrame({"rc": (c - pc) / an, "hi": (h - c) / an, "lo": (c - l) / an, "gap": (o - pc) / an,
                          "rng": (h - l) / an, "usd": feats[p]["usd_mom1"] / 10,
                          "hs": np.sin(2 * np.pi * hr / 24), "hc": np.cos(2 * np.pi * hr / 24)})
        seq[p] = S.clip(-5, 5).fillna(0.0).to_numpy(np.float32)
    return bars, arr, feats, X, FE, seq

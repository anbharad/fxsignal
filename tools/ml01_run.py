"""ML01 (exploratory, rulebook parked): ML direction model on OHLC price data only (no v10, no T-rules).

Data: Dukascopy H1 -> H4 Berlin bars, 6 pairs, 2010-2023. Pooled model across pairs.
Label (triple barrier via the trade engine): long from next H4 open, stop -1.5 ATR, target +1.5 ATR (1:1), max 30 bars;
  y = 1 if that long trade ends positive.
Features (~25, all from OHLC, normalised): returns over 1/2/4/8/20 bars in ATR units, ATR percentile, RSI(2), RSI(14),
  Bollinger-width percentile, distance to EMA20/50/200 in ATR, ADX, bar range / ATR, close location in bar, hour,
  weekday, USD-basket momentum (1/4 bars, signed for the pair), market-wide activity (mean |4-bar move| across pairs).
Walk-forward: retrain each January on all bars before it minus a 31-bar purge; first test year 2013.
Trading: long if p >= 0.55, short if p <= 0.45; stop/target +-1.5 ATR, max 30 bars; one position per pair per model.
Filters: skip entries with ATR percentile > 0.80 or entry spread > 1.2x recent median.
Account: EUR 10k, risk 1.5% / 2%, max 10 open, compounding; broker cost models as tools/tx_brokers.py.
usage: python tools/ml01_run.py <h1_dir> <out_dir>
"""
import dataclasses
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fxsignal import tech  # noqa: E402
import t_run  # noqa: E402

H1, OUTD = sys.argv[1], Path(sys.argv[2])
OUTD.mkdir(parents=True, exist_ok=True)
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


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
log(f"ML01 dataset: {len(X):,} bar-samples, 6 pairs, {X.time.min().date()} .. {X.time.max().date()}, "
    f"label mean {X.y.mean():.3f}")

MODELS = {"logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)),
          "LightGBM": lambda: LGBMClassifier(n_estimators=300, learning_rate=0.03, max_depth=4, num_leaves=15,
                                             min_child_samples=200, subsample=0.8, subsample_freq=1,
                                             colsample_bytree=0.8, random_state=42, verbose=-1, n_jobs=2)}


def walk(make, ycol="y"):
    pr = pd.Series(np.nan, index=X.index)
    for yr in range(2013, 2024):
        s0 = pd.Timestamp(f"{yr}-01-01", tz="UTC")
        trn = X[X.time < s0 - pd.Timedelta(days=6)]          # ~31 H4 bars purge
        te = X[X.yr == yr]
        m = make().fit(trn[FE], trn[ycol])
        pr.loc[te.index] = m.predict_proba(te[FE])[:, 1]
    return pr


# plant test: label = known weak function of features + noise -> pipeline must recover it
rng = np.random.default_rng(3)
z = 0.3 * X.ret4.clip(-3, 3) / 3 - 0.3 * (X.rsi14 - 50) / 50 * (X.adx < 20) + 0.2 * X.usd_mom4.clip(-50, 50) / 50
X["yplant"] = (z + rng.normal(0, 1, len(X)) > 0).astype(int)
pp = walk(MODELS["LightGBM"], "yplant")
mk = pp.notna()
log(f"Plant test (LightGBM): recovered AUC {roc_auc_score(X.yplant[mk], pp[mk]):.3f} vs oracle "
    f"{roc_auc_score(X.yplant[mk], z[mk]):.3f}")

preds = {}
for name, make in MODELS.items():
    p_ = walk(make)
    preds[name] = p_
    mk = p_.notna()
    act = mk & ((p_ >= 0.55) | (p_ <= 0.45))
    hit = ((p_[act] >= 0.5).astype(int) == X.y[act]).mean()
    log(f"{name:9} OOS 2013-23: AUC {roc_auc_score(X.y[mk], p_[mk]):.3f} | accuracy {((p_[mk] >= .5) == X.y[mk]).mean():.3f}"
        f" | active {act.sum() / mk.sum():.1%} of bars | hit rate when active {hit:.3f}")
    X[f"p_{name}"] = p_

# ------------------------------------------------------------------ trade the signals with the engine
_orig = tech.make_spec
cache = {}


def ml_spec(name, b):
    p = b.pair
    n = len(b.h4)
    g = X[X.pair == p]
    pv = np.full(n, np.nan)
    pv[g.t.to_numpy()] = g[f"p_{name}"].to_numpy()
    with np.errstate(invalid="ignore"):
        el, es = pv >= 0.55, pv <= 0.45
    F0 = np.zeros(n, bool)
    return tech.Spec(el, es, np.full(n, np.inf), np.full(n, -np.inf), 1.5, F0, F0, 0, 0.0, 1.0)


tech.make_spec = ml_spec
TR = []
for name in MODELS:
    for p in tech.PAIRS:
        t = t_run.trades_for(p, bars[p], arr[p], name)
        TR.append(t)
TR = pd.concat([t for t in TR if len(t)], ignore_index=True)
TR["t_entry"] = pd.to_datetime(TR.t_entry, utc=True)
TR["t_exit"] = pd.to_datetime(TR.t_exit, utc=True)
TR = TR[TR.t_entry >= "2013-01-01"].reset_index(drop=True)
# filters
TR["atr_pct"] = np.nan
TR["spr_ratio"] = np.nan
for p in tech.PAIRS:
    b = bars[p]
    m = TR.pair == p
    TR.loc[m, "atr_pct"] = feats[p]["atr_pct"].to_numpy()[TR.loc[m, "t"].to_numpy()]
    hs = (b.h1["a_open"] - b.h1["b_open"]) / 2
    ratio = (hs / hs.rolling(720, min_periods=100).median().shift(1)).to_numpy()
    TR.loc[m, "spr_ratio"] = ratio[b.h4_h1_start[TR.loc[m, "t"].to_numpy() + 1]]
TR["filt_ok"] = ~((TR.atr_pct > 0.80) | (TR.spr_ratio > 1.2))
TR["spread_R"], TR["fin_R"] = TR.cost_spread_R, TR.cost_fin_R
TR["markup_R"] = 2 * 0.3 * np.where(TR.pair.str.endswith("JPY"), 0.01, 0.0001) / TR.R
TR["stop_frac"] = TR.R / TR.entry
TR.to_csv(OUTD / "ml01_trades.csv.gz", index=False)

START, MAXO = 10000.0, 10


def sim(df, risk, fixed, bp, mn):
    ev = pd.concat([pd.DataFrame({"t": df.t_entry, "k": 1, "i": df.index}),
                    pd.DataFrame({"t": df.t_exit, "k": np.where(df.t_exit <= df.t_entry, 2, 0), "i": df.index})])
    ev = ev.sort_values(["t", "k"])
    eq, open_r, pts = START, {}, []
    for t, k, i in ev.itertuples(index=False):
        if k == 1:
            if len(open_r) < MAXO:
                open_r[i] = risk * eq
        elif i in open_r:
            r_eur = open_r.pop(i)
            comm = 2 * max(bp * r_eur / df.at[i, "stop_frac"], mn) if (bp or mn) else 0.0
            eq += r_eur * (df.at[i, "R_gross"] - fixed[i]) - comm
            if eq <= 0:
                eq = 0.0
                pts.append((t, eq))
                break
            pts.append((t, eq))
    c = pd.Series([e for _, e in pts], index=pd.DatetimeIndex([t for t, _ in pts]))
    dd = (c / c.cummax().clip(lower=START) - 1).min() if len(c) else 0.0
    return eq, (max(eq, 1) / START) ** (1 / 11) - 1, dd


def brokers(df):
    sp, fin, mk = df.spread_R.to_numpy(), df.fin_R.to_numpy(), df.markup_R.to_numpy()
    return {"No costs": (np.zeros(len(df)), 0.0, 0.0), "Capital.com": (sp + mk + fin, 0.0, 0.0),
            "IC Markets / Pepperstone": (sp + fin, 0.35e-4, 0.0), "IBKR spot": (sp + fin, 0.2e-4, 1.85),
            "Raw ECN best case": (0.5 * sp + fin / 3, 0.35e-4, 0.0)}


variants = {}
for name in MODELS:
    g = TR[TR.strategy == name]
    variants[f"{name} (no filter)"] = g.reset_index(drop=True)
    variants[f"{name} + filters"] = g[g.filt_ok].reset_index(drop=True)
for vname, df in variants.items():
    w = df.R_gross > 0
    log(f"  {vname:24}: {len(df):5} trades ({len(df) / 11:.0f}/yr) | win {w.mean():.0%} | gross R/trade "
        f"{df.R_gross.mean():+.4f} | Capital.com net R/trade {(df.R_gross - df.spread_R - df.markup_R - df.fin_R).mean():+.4f}"
        f" | 2013-17 gross {df[df.t_entry < '2018-01-01'].R_gross.mean():+.4f} | 2018-23 gross {df[df.t_entry >= '2018-01-01'].R_gross.mean():+.4f}")
for risk in (0.015, 0.02):
    log(f"\nEUR 10,000, 2013-2023, risk {risk:.1%}, max 10 open, compounding")
    for vname in [v for v in variants if "filters" in v]:
        df = variants[vname]
        log(f"  {vname}")
        for bn, (fx, bp, mn) in brokers(df).items():
            eq, cg, dd = sim(df, risk, fx, bp, mn)
            log(f"     {bn:26} " + ("wiped out" if eq == 0 else f"EUR {eq:>9,.0f} | {cg:+6.1%}/yr | max DD {dd:5.0%}"))
(OUTD / "ml01_result.txt").write_text("\n".join(lines))

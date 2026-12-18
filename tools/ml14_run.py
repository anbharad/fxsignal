"""ML14 (exploratory, rulebook parked): can extra inputs and the app's currency direction improve the ML models at
1:2 / 1:3 R:R with 3% risk, after Capital.com costs incl. overnight financing?

Periods: TRAIN/DEV 2013-2020 (choose here) · TEST 2021-2023 (confirm the choice) · HOLDOUT 2024-2026 (predictions are
computed but NOT reported here; one frozen config gets one shot later). Models retrained every January on all earlier
data (6-day purge), so every prediction is out-of-sample.

Models: neural net (MLP 64-32) and LightGBM, label = 1:1 direction (as ML01/ML13 A).
Feature sets: BASE (ML01 OHLC features) · +STR (base-minus-quote currency strength change over 4h / 24h / 120h) ·
              +STR+DRV (plus base-minus-quote market-driver moves over 4h / 24h: own bonds, own stock index vs others,
              VIX / US500 / gold x safe-haven weight, copper+oil, dollar index; missing drivers = 0).
App direction filters (trade only when the app agrees with the trade direction):
  none · F24 = 24h strength base > quote for longs (< for shorts) · FDRV = app 4h driver reading (walk-forward
  LightGBM describe model, as in the app) base > quote · FN4 = app next-4h guess (walk-forward) base > quote.
Trades: long p >= 0.55, short p <= 0.45; stop 1.5 ATR (1R), target 2R or 3R, max hold 30 H4 bars (5 days);
volatility + spread filters (ML01). Account per period: EUR 10k, 3% risk, max 10 open, compounding.
Selection rule (fixed before running): best DEV Capital.com net R/trade among variants with >= 30 trades/yr.
usage: python tools/ml14_run.py <h1_dir 2009-2026> <driver_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fxsignal import tech, mlfeat  # noqa: E402
import t_run  # noqa: E402
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("strength_now", "/home/claude/appmain/fxsignal/strength_now.py")
SN = importlib.util.module_from_spec(_spec)
sys.modules["strength_now"] = SN
_spec.loader.exec_module(SN)

H1, DRV = sys.argv[1], sys.argv[2]
OUT = Path("reports/ml14")
OUT.mkdir(parents=True, exist_ok=True)
RISK, START_EQ, MAXO = 0.03, 10000.0, 10
PERIODS = {"DEV 2013-20": ("2013-01-01", "2021-01-01"), "TEST 2021-23": ("2021-01-01", "2024-01-01")}
HOLD = ("2024-01-01", "2027-01-01")
BQ = {"EURUSD": ("EUR", "USD"), "GBPUSD": ("GBP", "USD"), "USDJPY": ("USD", "JPY"), "USDCHF": ("USD", "CHF"),
      "EURCHF": ("EUR", "CHF"), "EURAUD": ("EUR", "AUD")}
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


t_run.END = pd.Timestamp("2027-01-01", tz="UTC")
bars, arr, feats, X, FE, seq = mlfeat.build(H1, t_run)
log(f"Dataset: {len(X):,} H4 samples, {X.time.min().date()} .. {X.time.max().date()}")

# ---------------- currency strength index (H1) and market drivers
import glob, gzip, io  # noqa: E401,E402

close = {p: bars[p].h1["m_close"] for p in ("EURUSD", "GBPUSD", "USDJPY", "USDCHF", "EURAUD")}
SI = SN.strength_index(close)
SI = SI[SI.index >= "2009-06-01"]


def read_drv(inst):
    parts = []
    for f in sorted(glob.glob(f"{DRV}/{inst}-h1-bid-*.csv*")):
        b = gzip.open(f).read() if f.endswith(".gz") else open(f, "rb").read()
        if len(b) > 50:
            parts.append(pd.read_csv(io.BytesIO(b)))
    d = pd.concat(parts).drop_duplicates("timestamp")
    d = d[d.volume > 0] if "volume" in d else d
    return pd.Series(np.log(d.close.to_numpy()), index=pd.to_datetime(d.timestamp, unit="ms", utc=True))


D = SN.align_drivers({k: read_drv(v[0]) for k, v in SN.DRIVERS.items()}, SI.index)
TI = len(SI)
YR = np.asarray(SI.index.year)


def walk_reg(feat_frames, y, fe):
    """Walk-forward LightGBM regression per currency-hour (as in the app), retrained each January from 2012."""
    L = SN.long_frame(feat_frames, SI.index, y)
    L["yr"] = YR[L.t.to_numpy()]
    P = np.full((TI, 6), np.nan)
    for yr in range(2012, 2027):
        tr, te = L[(L.yr < yr) & L.y.notna()], L[L.yr == yr]
        if len(tr) < 5000 or not len(te):
            continue
        m = LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31, min_child_samples=500, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1, n_jobs=2)
        m.fit(tr[fe], tr.y.clip(-100, 100))
        P[te.t.to_numpy(), te.ci.to_numpy()] = m.predict(te[fe])
    return pd.DataFrame(P, index=SI.index, columns=SN.CCY)


drv4 = SN.driver_features(D, 4)
APP_DRV = walk_reg(drv4, SI - SI.shift(4), SN.features(4))              # app panel: 4h driver reading
APP_N4 = walk_reg(SN.clean_features(SI), SI.shift(-4) - SI, SN.NEXT4_FEATURES)   # app: next-4h guess
log("App readings rebuilt walk-forward (no look-ahead): 4h driver reading, next-4h guess")

# ---------------- map to H4 bar close: last complete H1 bar at or before the H4 bar's close
pos = np.searchsorted(SI.index.values, (X.time + pd.Timedelta(hours=3)).values, side="right") - 1
pos = np.clip(pos, 0, TI - 1)
b_ = X.pair.map(lambda p: BQ[p][0]).to_numpy()
q_ = X.pair.map(lambda p: BQ[p][1]).to_numpy()
ci = {c: i for i, c in enumerate(SN.CCY)}
bi, qi = np.array([ci[c] for c in b_]), np.array([ci[c] for c in q_])


def pair_diff(frame):
    a = frame.to_numpy()
    return a[pos, bi] - a[pos, qi]


STRF = []
for k in (4, 24, 120):
    X[f"s{k}"] = pair_diff(SI - SI.shift(k))
    STRF.append(f"s{k}")
DRVF = []
for k in (4, 24):
    for n, fr in SN.driver_features(D, k).items():
        X[f"d_{n}"] = np.nan_to_num(pair_diff(fr.fillna(0.0)))
        DRVF.append(f"d_{n}")
X["app_drv"] = pair_diff(APP_DRV)
X["app_n4"] = pair_diff(APP_N4)
X[STRF] = X[STRF].fillna(0.0)
FSETS = {"BASE": FE, "+STR": FE + STRF, "+STR+DRV": FE + STRF + DRVF}
log(f"Feature sets: BASE {len(FE)}, +STR {len(FE) + 3}, +STR+DRV {len(FE) + 3 + len(DRVF)}")

MAKE = {"NeuralNet": lambda: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3,
                                                                          early_stopping=True, max_iter=200,
                                                                          random_state=42)),
        "LightGBM": lambda: LGBMClassifier(n_estimators=300, learning_rate=0.03, max_depth=4, num_leaves=15,
                                           min_child_samples=200, subsample=0.8, subsample_freq=1,
                                           colsample_bytree=0.8, random_state=42, verbose=-1, n_jobs=2)}
PRED = {}
for mname, make in MAKE.items():
    for fname, fe in FSETS.items():
        pr = pd.Series(np.nan, index=X.index)
        for yr in range(2013, 2027):
            s0 = pd.Timestamp(f"{yr}-01-01", tz="UTC")
            trn = X[X.time < s0 - pd.Timedelta(days=6)]
            te = X[X.yr == yr]
            if not len(te):
                continue
            pr.loc[te.index] = make().fit(trn[fe].fillna(0.0), trn.y).predict_proba(te[fe].fillna(0.0))[:, 1]
        PRED[(mname, fname)] = pr
        log(f"  predictions done: {mname} {fname}")

# ---------------- trading
orig_rs = tech.run_strategy
FILTERS = {"none": None, "F24 strength": "s24", "FDRV app 4h drivers": "app_drv", "FN4 app next-4h": "app_n4"}


def trades(pr, filt, rr):
    def spec(name, b):
        n = len(b.h4)
        g = X[X.pair == b.pair]
        pv, fv = np.full(n, np.nan), np.full(n, np.nan)
        pv[g.t.to_numpy()] = pr[g.index].to_numpy()
        if filt:
            fv[g.t.to_numpy()] = g[filt].to_numpy()
        with np.errstate(invalid="ignore"):
            el, es = pv >= 0.55, pv <= 0.45
            if filt:
                el, es = el & (fv > 0), es & (fv < 0)
        F0 = np.zeros(n, bool)
        return tech.Spec(el, es, np.full(n, np.inf), np.full(n, -np.inf), 1.5, F0, F0, 0, 0.0, float(rr))
    tech.make_spec = spec
    TR = pd.concat([t_run.trades_for(p, bars[p], arr[p], "ml14") for p in tech.PAIRS], ignore_index=True)
    TR["t_entry"] = pd.to_datetime(TR.t_entry, utc=True)
    TR["t_exit"] = pd.to_datetime(TR.t_exit, utc=True)
    TR = TR[TR.t_entry >= "2013-01-01"].reset_index(drop=True)
    ap, sr = np.full(len(TR), np.nan), np.full(len(TR), np.nan)
    for p in tech.PAIRS:
        b = bars[p]
        mm = (TR.pair == p).to_numpy()
        ap[mm] = feats[p]["atr_pct"].to_numpy()[TR.t.to_numpy()[mm]]
        hs = (b.h1["a_open"] - b.h1["b_open"]) / 2
        ratio = (hs / hs.rolling(720, min_periods=100).median().shift(1)).to_numpy()
        sr[mm] = ratio[b.h4_h1_start[TR.t.to_numpy()[mm] + 1]]
    TR = TR[~((ap > 0.80) | (sr > 1.2))].reset_index(drop=True)
    TR["stop_frac"] = TR.R / TR.entry
    TR["net_cc"] = TR.R_gross - TR.cost_spread_R - 2 * 0.3 * np.where(TR.pair.str.endswith("JPY"), 0.01, 0.0001) / TR.R \
        - TR.cost_fin_R
    return TR


def sim(df, col):
    df = df.reset_index(drop=True)
    ev = pd.concat([pd.DataFrame({"t": df.t_entry, "k": 1, "i": df.index}),
                    pd.DataFrame({"t": df.t_exit, "k": np.where(df.t_exit <= df.t_entry, 2, 0), "i": df.index})])
    ev = ev.sort_values(["t", "k"])
    eq, peak, dd, open_r = START_EQ, START_EQ, 0.0, {}
    for t, k, i in ev.itertuples(index=False):
        if k == 1:
            if len(open_r) < MAXO:
                open_r[i] = RISK * eq
        elif i in open_r:
            eq += open_r.pop(i) * df.at[i, col]
            if eq <= 0:
                return 0.0, -1.0
            peak = max(peak, eq)
            dd = min(dd, eq / peak - 1)
    return eq, dd


rows = []
for (mname, fname), pr in PRED.items():
    for flt, fcol in FILTERS.items():
        for rr in (2, 3):
            TR = trades(pr, fcol, rr)
            r = {"model": mname, "features": fname, "filter": flt, "rr": f"1:{rr}"}
            for per, (a, b) in PERIODS.items():
                g = TR[(TR.t_entry >= a) & (TR.t_entry < b)]
                yrs = (pd.Timestamp(b) - pd.Timestamp(a)).days / 365.25
                e_g, _ = sim(g, "R_gross")
                e_n, dd_n = sim(g, "net_cc")
                tag = per.split()[0]
                r.update({f"{tag}_trades_yr": len(g) / yrs, f"{tag}_win": (g.R_gross > 0).mean(),
                          f"{tag}_gross_R": g.R_gross.mean(), f"{tag}_net_R": g.net_cc.mean(),
                          f"{tag}_eq_gross": e_g, f"{tag}_eq_net": e_n, f"{tag}_dd_net": dd_n,
                          f"{tag}_yrs_net_pos": int((g.net_cc.groupby(g.t_entry.dt.year).mean() > 0).sum())})
            rows.append(r)
R = pd.DataFrame(rows)
R.to_csv(OUT / "ml14_all_variants.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)


def fmt(df):
    return df.assign(**{c: df[c].map(lambda v: f"{v:+.3f}") for c in df.columns if c.endswith("_R")},
                     **{c: df[c].map(lambda v: f"{v:.0%}") for c in df.columns if c.endswith("_win") or c.endswith("dd_net")},
                     **{c: df[c].map(lambda v: f"{v:,.0f}") for c in df.columns if "_eq_" in c or c.endswith("trades_yr")})


cols = ["model", "features", "filter", "rr", "DEV_trades_yr", "DEV_win", "DEV_gross_R", "DEV_net_R", "DEV_eq_net",
        "DEV_yrs_net_pos", "TEST_trades_yr", "TEST_win", "TEST_gross_R", "TEST_net_R", "TEST_eq_net", "TEST_dd_net"]
log("\nAll 48 variants, sorted by DEV Capital.com net R/trade (EUR 10k start in each period, 3% risk):")
log(fmt(R.sort_values("DEV_net_R", ascending=False)[cols]).to_string(index=False))
ok = R[R.DEV_trades_yr >= 30].sort_values("DEV_net_R", ascending=False)
best = ok.iloc[0]
log(f"\nSelected on DEV (rule fixed before running): {best["model"]} | {best["features"]} | {best["filter"]} | {best["rr"]}")
log(f"  DEV : net {best.DEV_net_R:+.3f} R/trade, EUR 10k -> {best.DEV_eq_net:,.0f}, net>0 in {best.DEV_yrs_net_pos}/8 years")
log(f"  TEST: net {best.TEST_net_R:+.3f} R/trade, EUR 10k -> {best.TEST_eq_net:,.0f}, max DD {best.TEST_dd_net:.0%}, "
    f"net>0 in {best.TEST_yrs_net_pos}/3 years")
for k in ("features", "filter", "rr", "model"):
    g = R.groupby(k)[["DEV_gross_R", "DEV_net_R", "TEST_gross_R", "TEST_net_R"]].mean()
    log(f"\nAverage effect of {k}:\n" + g.round(3).to_string())
(OUT / "ml14_result.txt").write_text("\n".join(lines))

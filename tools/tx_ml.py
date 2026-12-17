"""Exploratory (rulebook parked): both ML strategies in the EUR 10k account simulation.
Common: skip entries in high volatility (top 20% of trailing distribution) and when spreads are wide (> 1.2x recent
median); risk 1.5% or 2% of equity per trade; max 10 open; compounding; broker cost models as tools/tx_brokers.py.

ML-A  Technical ML trade selector on T1 + T3 (original exits). Features are technical only (no v10): strategy, oriented
      RSI(14), ADX, ATR percentile, oriented distance to EMA200 in ATR, Bollinger-width percentile, hour, weekday,
      spread ratio, rolling mean gross R of that strategy's last 20 closed trades. Label R_gross > 0. Walk-forward:
      retrain each January on trades closed before it (first test year 2013); take a trade if p >= that strategy's
      training win rate. Models: logistic and LightGBM. Baseline = same filtered trades without ML, same years.
ML-B  ML02 currency-strength direction model (walk-forward probabilities 2016-2023), p >= 0.55 long / <= 0.45 short,
      entry 07:00 UTC, exit 07:00 five trading days later, one position per pair. No stop: 1R = trailing 5-day
      volatility (20-day std of daily returns x sqrt 5), so risk % = loss on a 1-sigma adverse move.
usage: python tools/tx_ml.py <h1_dir> reports/TX/trades.csv.gz reports/ml02/ml02_predictions.csv.gz OUT_TXT
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fxsignal import tech  # noqa: E402

H1, TRF, PRF, OUT = sys.argv[1:5]
START, MAXO = 10000.0, 10
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


# ------------------------------------------------------------------ account simulation (generic)
def sim(df, risk, fixed, bp, mn):
    ev = pd.concat([pd.DataFrame({"t": df.t_entry, "k": 1, "i": df.index}),
                    pd.DataFrame({"t": df.t_exit, "k": np.where(df.t_exit <= df.t_entry, 2, 0), "i": df.index})])
    ev = ev.sort_values(["t", "k"])
    eq, open_r, pts, n = START, {}, [], 0
    for t, k, i in ev.itertuples(index=False):
        if k == 1:
            if len(open_r) < MAXO:
                open_r[i] = risk * eq
                n += 1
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
    yrs = (df.t_exit.max() - df.t_entry.min()).days / 365.25
    return eq, (max(eq, 1) / START) ** (1 / yrs) - 1, dd, n


def brokers(df):
    sp, fin, mk = df.spread_R.to_numpy(), df.fin_R.to_numpy(), df.markup_R.to_numpy()
    return {"No costs": (np.zeros(len(df)), 0.0, 0.0),
            "Capital.com": (sp + mk + fin, 0.0, 0.0),
            "IC Markets / Pepperstone": (sp + fin, 0.35e-4, 0.0),
            "IBKR spot": (sp + fin, 0.2e-4, 1.85),
            "Raw ECN best case": (0.5 * sp + fin / 3, 0.35e-4, 0.0)}


def report(title, variants):
    for risk in (0.015, 0.02):
        log(f"\n{title} | risk {risk:.1%} | max {MAXO} open | EUR 10,000 start")
        hdr = f"{'':26}" + "".join(f"{v:>30}" for v in variants)
        log(hdr)
        bro = None
        for vname, df in variants.items():
            df = df.reset_index(drop=True)
            variants[vname] = df
        names = list(brokers(next(iter(variants.values()))).keys())
        for bn in names:
            row = f"{bn:26}"
            for vname, df in variants.items():
                fixed, bp, mn = brokers(df)[bn]
                eq, cg, dd, n = sim(df, risk, fixed, bp, mn)
                cell = "wiped out" if eq == 0 else f"EUR {eq:,.0f} ({cg:+.1%}/yr, DD {dd:.0%})"
                row += f"{cell:>30}"
            log(row)
    for vname, df in variants.items():
        log(f"  {vname}: {len(df)} trades ({len(df) / ((df.t_exit.max() - df.t_entry.min()).days / 365.25):.0f}/yr), "
            f"win {(df.R_gross > 0).mean():.0%}, gross R/trade {df.R_gross.mean():+.4f}")


# ================================================================== ML-A technical selector on T1 + T3
tr = pd.read_csv(TRF)
tr = tr[tr.strategy.isin(["T1", "T3"])].reset_index(drop=True)
tr["t_entry"] = pd.to_datetime(tr.t_entry, utc=True)
tr["t_exit"] = pd.to_datetime(tr.t_exit, utc=True)
feat = []
for pair in tr.pair.unique():
    b = tech.build_bars(tech.load_h1(H1, pair), pair)
    h4, h1 = b.h4, b.h1
    c, h, l = h4["close"], h4["high"], h4["low"]
    A = tech.atr(h, l, c, 14)
    m_, up, lo = tech.bollinger(c)
    f = pd.DataFrame({"rsi14": tech.rsi(c, 14), "adx": tech.adx(h, l, c, 14),
                      "atr_pct": (A / c).rolling(500, min_periods=100).rank(pct=True),
                      "dist200": (c - tech.ema(c, 200)) / A,
                      "bbw_pct": ((up - lo) / m_).rolling(500, min_periods=100).rank(pct=True),
                      "hour": pd.DatetimeIndex(h4.index).hour, "wday": pd.DatetimeIndex(h4.index).dayofweek})
    hs = (h1["a_open"] - h1["b_open"]) / 2
    ratio = (hs / hs.rolling(720, min_periods=100).median().shift(1)).to_numpy()
    g = tr[tr.pair == pair]
    x = f.iloc[g.t.to_numpy()].copy()
    x.index = g.index
    x["spr_ratio"] = ratio[b.h4_h1_start[g.t.to_numpy() + 1]]
    feat.append(x)
tr = tr.join(pd.concat(feat))
tr["o_rsi"] = (tr.rsi14 - 50) * tr.d
tr["o_dist200"] = tr.dist200 * tr.d
tr["is_T1"] = (tr.strategy == "T1").astype(float)
tr = tr.sort_values("t_entry").reset_index(drop=True)
# rolling mean gross R of the strategy's last 20 trades closed before this entry (causal)
recent = np.full(len(tr), np.nan)
for s in ("T1", "T3"):
    g = tr[tr.strategy == s]
    ex = g.sort_values("t_exit")
    ex_t, ex_r = ex.t_exit.to_numpy(), ex.R_gross.to_numpy()
    cs = np.r_[0, np.cumsum(ex_r)]
    for i, te in zip(g.index, g.t_entry.to_numpy()):
        k = np.searchsorted(ex_t, te, side="left")
        if k >= 20:
            recent[i] = (cs[k] - cs[k - 20]) / 20
tr["recent20"] = recent
FE = ["is_T1", "o_rsi", "adx", "atr_pct", "o_dist200", "bbw_pct", "hour", "wday", "spr_ratio", "recent20"]
tr["y"] = (tr.R_gross > 0).astype(int)
tr["filt_ok"] = ~((tr.atr_pct > 0.80) | (tr.spr_ratio > 1.2))
tr["spread_R"] = tr.cost_spread_R
tr["fin_R"] = tr.cost_fin_R
tr["markup_R"] = 2 * 0.3 * np.where(tr.pair.str.endswith("JPY"), 0.01, 0.0001) / tr.R
tr["stop_frac"] = tr.R / tr.entry
F = tr[tr.filt_ok].copy()
MODELS = {"logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)),
          "LightGBM": lambda: LGBMClassifier(n_estimators=200, learning_rate=0.05, max_depth=3, num_leaves=7,
                                             min_child_samples=50, subsample=0.8, subsample_freq=1,
                                             colsample_bytree=0.8, random_state=42, verbose=-1, n_jobs=2)}
for name, make in MODELS.items():
    keep = pd.Series(np.nan, index=F.index)
    for yr in range(2013, 2024):
        s0 = pd.Timestamp(f"{yr}-01-01", tz="UTC")
        trn = F[F.t_exit < s0].dropna(subset=FE)
        te = F[(F.t_entry >= s0) & (F.t_entry < pd.Timestamp(f"{yr + 1}-01-01", tz="UTC"))]
        ok = te[FE].notna().all(axis=1)
        m = make().fit(trn[FE], trn.y)
        thr = trn.groupby("strategy").y.mean()
        p = pd.Series(np.nan, index=te.index)
        p[ok] = m.predict_proba(te.loc[ok, FE])[:, 1]
        keep.loc[te.index] = (p >= te.strategy.map(thr)).astype(float).where(p.notna())
    F[f"keep_{name}"] = keep
W = F[F.t_entry >= "2013-01-01"]
log("=" * 100)
log("ML-A  Technical ML trade selector on T1 + T3 (filters on), 2013-2023")
variantsA = {"Filters only (no ML)": W.copy(), "Filters + ML logistic": W[W.keep_logistic == 1].copy(),
             "Filters + ML LightGBM": W[W.keep_LightGBM == 1].copy()}
for k, v in [("logistic", W.keep_logistic), ("LightGBM", W.keep_LightGBM)]:
    log(f"  {k}: kept {int((v == 1).sum())} of {len(W)}; skipped trades gross R/trade {W[v != 1].R_gross.mean():+.4f}")
report("ML-A", variantsA)

# ================================================================== ML-B ML02 direction model
CCY = ["USD", "EUR", "GBP", "JPY", "CHF", "AUD"]
PAIRS = list(itertools.combinations(CCY, 2))
raw = {p: tech.load_h1(H1, p) for p in ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "EURCHF", "EURAUD"]}
idx = raw["EURUSD"].index
for hh in raw.values():
    idx = idx.union(hh.index)
cl = {p: hh["m_open"].reindex(idx).ffill() for p, hh in raw.items()}
hsp = {p: ((hh["a_open"] - hh["b_open"]) / 2 / hh["m_open"]).reindex(idx).ffill() for p, hh in raw.items()}
LC = pd.DataFrame({"USD": 0.0, "EUR": np.log(cl["EURUSD"]), "GBP": np.log(cl["GBPUSD"]), "JPY": -np.log(cl["USDJPY"]),
                   "CHF": -np.log(cl["USDCHF"]), "AUD": np.log(cl["EURUSD"]) - np.log(cl["EURAUD"])}, index=idx)
LEG = {"USD": 0 * hsp["EURUSD"], "EUR": hsp["EURUSD"], "GBP": hsp["GBPUSD"], "JPY": hsp["USDJPY"],
       "CHF": hsp["USDCHF"], "AUD": hsp["EURUSD"] + hsp["EURAUD"]}
DIRECT = {("EUR", "CHF"): hsp["EURCHF"], ("EUR", "AUD"): hsp["EURAUD"]}
pr = pd.read_csv(PRF, parse_dates=["date"])
days = pd.DatetimeIndex(sorted(pr.date.unique()))
t07 = pd.DatetimeIndex([pd.Timestamp(f"{d.date()} 07:00", tz="UTC") for d in days])
pos07 = np.minimum(np.searchsorted(idx, t07), len(idx) - 1)
for model in ("p_logit", "p_lgbm"):
    rows = []
    for b_, q_ in PAIRS:
        name = f"{b_}{q_}"
        lv = (LC[b_] - LC[q_]).to_numpy()[pos07]
        hs = (DIRECT.get((b_, q_), LEG[b_] + LEG[q_])).to_numpy()[pos07]
        hs_med = pd.Series(hs).rolling(30, min_periods=10).median().shift(1).to_numpy()
        dl = pd.Series(lv).diff()
        sig1 = dl.rolling(20, min_periods=15).std().shift(1)
        vol_pct = sig1.rolling(500, min_periods=100).rank(pct=True).to_numpy()
        s5 = (sig1 * np.sqrt(5)).to_numpy()
        p = pr[pr.pair == name].set_index("date").reindex(days)[model].to_numpy()
        busy = -1
        for i in range(len(days) - 5):
            if i <= busy or not np.isfinite(p[i]) or not np.isfinite(s5[i]):
                continue
            d = 1 if p[i] >= 0.55 else (-1 if p[i] <= 0.45 else 0)
            if d == 0:
                continue
            if (vol_pct[i] > 0.80) or (np.isfinite(hs_med[i]) and hs[i] > 1.2 * hs_med[i]):
                continue
            j = i + 5
            nights = (days[j] - days[i]).days
            rows.append({"t_entry": t07[i], "t_exit": t07[j], "pair": name, "d": d,
                         "R_gross": (lv[j] - lv[i]) * d / s5[i],
                         "spread_R": (hs[i] + hs[j] + 2 * 0.2e-4) / s5[i],
                         "fin_R": 0.015 / 365 * nights / s5[i],
                         "markup_R": 2 * 0.25e-4 / s5[i], "stop_frac": s5[i]})
            busy = j
    df = pd.DataFrame(rows).sort_values("t_entry").reset_index(drop=True)
    if model == "p_logit":
        dB = {"ML02 logistic": df}
    else:
        dB["ML02 LightGBM"] = df
log("\n" + "=" * 100)
log("ML-B  ML02 currency-strength direction model (filters on), 2016-2023, 5-day hold, 1R = 5-day volatility")
report("ML-B", dB)
Path(OUT).write_text("\n".join(lines))

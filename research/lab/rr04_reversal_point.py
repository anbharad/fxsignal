"""RR04 — trades (RR01 variant D) that went >= 30 pips against: compare model + indicators at ENTRY vs at the REVERSAL point
(the worst adverse price). Did the model 'see' the reversal? Model = hourly BASE predictions (td01_pred_BASE, yearly walk-forward)."""
import glob, os
import numpy as np, pandas as pd
E = "/home/claude/eda/"; M15 = E + "data-m15/out/m15"
T = pd.read_parquet(E + "rr01_D_with_mae.parquet"); S = T[T.mae_pips >= 30].copy()
S["came_back"] = (S.R > 0).astype(int)


def load(p):
    s = {}
    for side in ("bid", "ask"):
        fs = sorted(f for f in glob.glob(f"{M15}/{p}-m15-{side}-20*.csv*") if os.path.getsize(f) > 60)
        df = pd.concat([pd.read_csv(f) for f in fs]); df.index = pd.to_datetime(df.timestamp, unit="ms", utc=True)
        s[side] = df[~df.index.duplicated()].sort_index()
    b, a = s["bid"], s["ask"].reindex(s["bid"].index)
    m = pd.DataFrame({c: (b[c] + a[c]) / 2 for c in ["open", "high", "low"]}); m["vol"] = b.volume
    return m[m.vol > 0].dropna()


tx = {}
for p, g in S.groupby("pair"):
    m = load(p); TT = m.index; o, h, l = m.open.to_numpy(), m.high.to_numpy(), m.low.to_numpy()
    for i, r in g.iterrows():
        a = TT.searchsorted(r.t); b = TT.searchsorted(r.t_exit - pd.Timedelta(minutes=15), side="right")
        adv = (o[a] - l[a:b]) if r.side > 0 else (h[a:b] - o[a])
        tx[i] = TT[a + int(np.argmax(adv))] + pd.Timedelta(minutes=15)
S["t_rev"] = pd.Series(tx)
S["h_entry_to_rev"] = (S.t_rev - S.t).dt.total_seconds() / 3600

P = pd.read_parquet(E + "td01_pred_BASE.parquet", columns=["p"])
F = pd.read_parquet(E + "pairs_full.parquet", columns=["rsi14", "bb_pct", "stoch_k", "cci20", "adx", "atr_bp", "ret4_bp", "ret24_bp", "vol_z100",
                                                     "smc_premdisc", "h4_smc_trend", "d1_ema50_atr", "ema20_atr"])
N = pd.read_parquet(E + "feat8.parquet", columns=["h4_fib_retr", "h4_fib_dist_near_fib_atr", "sr_nearest_atr", "round00_dist_atr", "h1cdl_hammer", "h1cdl_engulf", "h4_cdl_hammer"])
FE = P.join(F).join(N)


def at(col, shift_h=0):
    key = pd.MultiIndex.from_arrays([(S[col] + pd.Timedelta(hours=shift_h)).dt.ceil("h"), S.pair], names=["time", "pair"])
    X = FE.reindex(key); X.index = S.index; return X


XE = at("t", -1)      # last completed H1 bar before entry  (entry happens right after an H1 close)
XR = at("t_rev")      # H1 bar closing just after the reversal low/high (≤ 1h of hindsight)
sd = S.side.to_numpy()
al = lambda X: pd.DataFrame({  # direction-aligned: + = supports our trade direction
    "model P(our direction)": np.where(sd > 0, X.p, 1 - X.p),
    "RSI14 (aligned: 50 - RSI for long)": np.where(sd > 0, 50 - X.rsi14, X.rsi14 - 50),
    "Bollinger %B (aligned, + = stretched against us)": np.where(sd > 0, 0.5 - X.bb_pct, X.bb_pct - 0.5),
    "Stochastic (aligned)": np.where(sd > 0, 50 - X.stoch_k, X.stoch_k - 50),
    "last 4h move against us (pips-free, ATR units)": -sd * X.ret4_bp / X.atr_bp,
    "last 24h move against us (ATR units)": -sd * X.ret24_bp / X.atr_bp,
    "SMC premium/discount (aligned, + = discount for long)": np.where(sd > 0, 0.5 - X.smc_premdisc, X.smc_premdisc - 0.5),
    "4h SMC trend with us": sd * X.h4_smc_trend,
    "distance to nearest Fibonacci level (ATR)": X.h4_fib_dist_near_fib_atr,
    "distance to nearest S/R level (ATR)": X.sr_nearest_atr,
    "1h hammer in our direction": sd * X.h1cdl_hammer,
    "1h engulfing in our direction": sd * X.h1cdl_engulf,
    "ADX": X.adx, "volume z": X.vol_z100}, index=X.index)
AE, AR = al(XE), al(XR)
pd.set_option("display.width", 200)
print(f"trades that went >=30 pips against: {len(S)} | came back to profit: {S.came_back.sum()} | median hours entry->reversal: {S.h_entry_to_rev.median():.1f}")
out = []
for c in AE.columns:
    for grp, m in [("came back", S.came_back == 1), ("kept going", S.came_back == 0)]:
        out.append({"parameter": c, "group": grp, "at ENTRY": AE.loc[m, c].mean(), "at REVERSAL": AR.loc[m, c].mean()})
O = pd.DataFrame(out).pivot(index="parameter", columns="group", values=["at ENTRY", "at REVERSAL"]).round(3)
print(O.to_string())
# Did the model rank the reversal hour as a better entry than other hours of the same trade?
pr = []
for i, r in S.iterrows():
    win = FE.xs(r.pair, level="pair").p.loc[r.t.ceil("h") - pd.Timedelta(hours=1): r.t_exit.ceil("h")]
    if len(win) < 3: continue
    a = win if r.side > 0 else 1 - win
    v = a.get(r.t_rev.ceil("h"), np.nan)
    if np.isfinite(v): pr.append((a < v).mean())
print(f"\nmodel's confidence at the reversal hour, ranked among all hours of the same trade: median percentile {np.median(pr)*100:.0f}% (50% = no special signal)")
print(f"model would have fired (same top-10% threshold ~|p-0.5|>=0.05) at the reversal hour: {(np.abs(XR.p - 0.5) >= 0.05).mean()*100:.0f}% of trades; "
      f"with the SAME direction: {((np.where(sd > 0, XR.p, 1 - XR.p)) >= 0.55).mean()*100:.0f}%")
S.to_parquet(E + "rr04_rev.parquet")

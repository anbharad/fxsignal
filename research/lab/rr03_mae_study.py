"""RR03 part 1 — trades that went >= 50 pips against (RR01 variant D): winners that came back vs losers that kept going.
Features at the moment the trade first reached -50 pips (last completed H1 bar), and where the winners turned."""
import glob, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
E = "/home/claude/eda/"; M15 = E + "data-m15/out/m15"
T = pd.read_parquet(E + "rr01_D_with_mae.parquet")
S = T[T.mae_pips >= 50].copy(); S["came_back"] = (S.R > 0).astype(int)
print("trades that reached -50 pips:", len(S), "| came back to profit:", S.came_back.sum(), "| kept going (loss):", (1 - S.came_back).sum())


def load(p):
    s = {}
    for side in ("bid", "ask"):
        fs = sorted(f for f in glob.glob(f"{M15}/{p}-m15-{side}-20*.csv*") if os.path.getsize(f) > 60)
        df = pd.concat([pd.read_csv(f) for f in fs]); df.index = pd.to_datetime(df.timestamp, unit="ms", utc=True)
        s[side] = df[~df.index.duplicated()].sort_index()
    b, a = s["bid"], s["ask"].reindex(s["bid"].index)
    m = pd.DataFrame({c: (b[c] + a[c]) / 2 for c in ["open", "high", "low", "close"]}); m["vol"] = b.volume
    return m[m.vol > 0].dropna()


t50, text, pext = {}, {}, {}
for p, g in S.groupby("pair"):
    m = load(p); TT = m.index; o, h, l = m.open.to_numpy(), m.high.to_numpy(), m.low.to_numpy(); pip = 0.01 if "jpy" in p else 0.0001
    for i, r in g.iterrows():
        a = TT.searchsorted(r.t); b = TT.searchsorted(r.t_exit - pd.Timedelta(minutes=15), side="right"); e = o[a]
        adv = (e - l[a:b]) / pip if r.side > 0 else (h[a:b] - e) / pip
        k50 = int(np.argmax(adv >= 50)); kx = int(np.argmax(adv))
        t50[i] = TT[a + k50] + pd.Timedelta(minutes=15); text[i] = TT[a + kx] + pd.Timedelta(minutes=15)
        pext[i] = (l[a + kx] if r.side > 0 else h[a + kx])
S["t50"] = pd.Series(t50); S["t_ext"] = pd.Series(text)
S["hours_to_50"] = (S.t50 - S.t).dt.total_seconds() / 3600

# features at the last completed H1 bar before t50 (and before the extreme for the winners)
F = pd.read_parquet(E + "pairs_full.parquet", columns=["rsi14", "adx", "atr_bp", "vol_z100", "smc_trend", "h4_smc_trend", "d1_ema50_atr", "bb_pct", "ret24_bp"])
N = pd.read_parquet(E + "feat8.parquet")
PR = pd.read_parquet(E + "feat_prof03.parquet")
keepN = [c for c in N.columns if c.startswith(("h4_fib_", "d1_fib_", "sr_", "round", "h1cdl_", "h4_cdl_", "h2_cdl_"))]
FE = F.join(N[keepN]).join(PR[["h_to_next_event", "h_since_event", "today_cb", "z_last_pair", "range_used_pct", "session", "hour_berlin"]])


def feats_at(col):
    key = pd.MultiIndex.from_arrays([S[col].dt.floor("h"), S.pair], names=["time", "pair"])
    X = FE.reindex(key); X.index = S.index; return X


X50 = feats_at("t50"); XE = feats_at("t_ext")
side = S.side.to_numpy()
DIRF = [c for c in X50.columns if c.startswith(("h1cdl_", "h4_cdl_", "h2_cdl_", "h4_fib_legdir", "h4_fib_golden", "d1_fib_legdir", "d1_fib_golden",
                                                 "smc_trend", "h4_smc_trend", "d1_ema50", "z_last", "ret24"))] + ["rsi14", "bb_pct"]
rows = []
for c in X50.columns:
    x = X50[c].astype(float) * (side if c in DIRF else 1); ok = x.notna()
    if ok.sum() < 100 or x[ok].nunique() < 2: continue
    rows.append({"feature": c, "AUC came_back": roc_auc_score(S.came_back[ok], x[ok]), "n": int(ok.sum()),
                 "mean came back": x[ok & (S.came_back == 1)].mean(), "mean kept going": x[ok & (S.came_back == 0)].mean()})
R = pd.DataFrame(rows); R["dist"] = (R["AUC came_back"] - 0.5).abs(); R = R.sort_values("dist", ascending=False)
pd.set_option("display.width", 200)
print("\nA) At the -50 pip moment: features that best separate 'came back' from 'kept going' (AUC 0.5 = no difference; ±0.06 is noise at this n)")
print(R.head(15).drop(columns="dist").round(3).to_string(index=False))
print("\nB) Timing: hours from entry to -50 pips  came back:", round(S.hours_to_50[S.came_back == 1].median(), 1), " kept going:", round(S.hours_to_50[S.came_back == 0].median(), 1))
print("   session at -50 (1 Asia, 2 London, 3 NY, 0 late):")
print(pd.crosstab(X50.session, S.came_back, normalize="columns").round(2).rename(columns={0: "kept going", 1: "came back"}).to_string())
# C) where the winners turned vs where losers were at -50
W = S.came_back == 1
def share(X, m, cond): return round(cond(X[m]).mean() * 100)
print("\nC) Location of the WINNERS' turning point vs the losers' -50 point (% of trades):")
for lab, cond in [("within 0.25 ATR of a Fibonacci level (4h swing)", lambda X: X.h4_fib_dist_near_fib_atr < 0.25),
                  ("in the 50-61.8% 'golden zone' (4h swing)", lambda X: X.h4_fib_golden != 0),
                  ("within 0.5 ATR of a pivot / prior day-week high-low", lambda X: X.sr_nearest_atr < 0.5),
                  ("within 0.3 ATR of a 00 round number", lambda X: X.round00_dist_atr < 0.3),
                  ("1h bar is a hammer/shooting star in trade direction", lambda X: (X.h1cdl_hammer * side[X.index.map(S.index.get_loc)]) > 0),
                  ("1h bar is an engulfing in trade direction", lambda X: (X.h1cdl_engulf * side[X.index.map(S.index.get_loc)]) > 0),
                  ("RSI14 oversold/overbought against the trade (<30 long / >70 short)", lambda X: np.where(side[X.index.map(S.index.get_loc)] > 0, X.rsi14 < 30, X.rsi14 > 70)),
                  ("high-impact event within 2h before", lambda X: X.h_since_event <= 2)]:
    print(f"   {lab:70s} winners at turn {share(XE, W, cond):3d}% | winners at -50 {share(X50, W, cond):3d}% | losers at -50 {share(X50, ~W, cond):3d}%")
S.to_parquet(E + "rr03_mae50.parquet")

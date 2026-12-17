"""Exploratory: does the currency that is strongest RIGHT NOW stay strongest over the NEXT HOUR?
Strength now (price-based, cross-sectional vs the 6-currency average): last 1h, last 4h, since day start (22:00 UTC
NY close), last 24h. Target: next 1h and next 4h relative move. H1 Dukascopy mid closes 2010-01 .. 2026-12.
Reports IC, #1-up / #6-down hit rates, top-minus-bottom move in bp vs a typical round-trip spread, by Berlin hour."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fxsignal import tech
H1 = sys.argv[1]
CCY = ["USD", "EUR", "GBP", "JPY", "CHF", "AUD"]
raw = {p: tech.load_h1(H1, p) for p in ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "EURAUD"]}
idx = raw["EURUSD"].index
for h in raw.values():
    idx = idx.union(h.index)
cl = {p: h["m_close"].reindex(idx).ffill() for p, h in raw.items()}
sp = {p: ((h["a_close"] - h["b_close"]) / h["m_close"]).reindex(idx).ffill() for p, h in raw.items()}
L = pd.DataFrame({"USD": 0.0, "EUR": np.log(cl["EURUSD"]), "GBP": np.log(cl["GBPUSD"]), "JPY": -np.log(cl["USDJPY"]),
                  "CHF": -np.log(cl["USDCHF"]), "AUD": np.log(cl["EURUSD"]) - np.log(cl["EURAUD"])}, index=idx)
L = L[L.index.dayofweek < 5].dropna()
loc = L.index.tz_convert("Europe/Berlin")
rel = lambda df: df.sub(df.mean(axis=1), axis=0)
day_start = pd.Series(L.index.floor("D") - pd.Timedelta(hours=2), index=L.index)   # 22:00 UTC previous day
# strength measures known at the close of hour t
S = {"last 1h": rel(L - L.shift(1)), "last 4h": rel(L - L.shift(4)), "last 24h": rel(L - L.shift(24))}
first = L.groupby(L.index.floor("D")).transform("first")
S["since day start"] = rel(L - first)
T1, T4 = rel(L.shift(-1) - L), rel(L.shift(-4) - L)
# typical cost of trading strongest vs weakest for 1 hour: round-trip spread on a cross (~sum of 2 USD legs)
leg = {"EUR": sp["EURUSD"], "GBP": sp["GBPUSD"], "JPY": sp["USDJPY"], "CHF": sp["USDCHF"], "AUD": sp["EURUSD"] + sp["EURAUD"]}
cost_bp = float(np.nanmedian(pd.concat([leg[c] for c in leg], axis=1).reindex(L.index).median(axis=1))) * 2 * 1e4  # 2 legs, round trip ~= full spread each
def evaluate(Sm, T, mask=None):
    s, r = Sm.to_numpy(), T.to_numpy()
    ok = ~np.isnan(s).any(1) & ~np.isnan(r).any(1) & (np.nanstd(s, 1) > 0)
    if mask is not None:
        ok &= mask
    s, r = s[ok], r[ok]
    rs = s.argsort(1).argsort(1); rr = r.argsort(1).argsort(1)
    rs = rs - rs.mean(1, keepdims=True); rr = rr - rr.mean(1, keepdims=True)
    ic = (rs * rr).sum(1) / np.sqrt((rs ** 2).sum(1) * (rr ** 2).sum(1))
    top, bot = s.argmax(1), s.argmin(1)
    rt, rb = r[np.arange(len(r)), top], r[np.arange(len(r)), bot]
    return ic.mean(), ic.mean() / ic.std() * np.sqrt(len(ic)), (rt > 0).mean(), (rb < 0).mean(), (rt - rb).mean() * 1e4, len(ic)
print(f"H1 data {L.index[0].date()} .. {L.index[-1].date()}, {len(L):,} hours | typical cost to trade strongest vs weakest "
      f"(round trip, ~2 legs): {cost_bp:.1f} bp")
for name, Sm in S.items():
    for hlab, T in (("next 1h", T1), ("next 4h", T4)):
        ic, t, up, dn, tmb, n = evaluate(Sm, T)
        print(f"  strength = {name:16} -> {hlab}: IC {ic:+.4f} (t {t:+.1f}) | #1 up {up:.1%} | #6 down {dn:.1%} | "
              f"strongest-minus-weakest {tmb:+.2f} bp")
print("\nBy Berlin hour (strength = since day start -> next 1h):")
hrs = np.asarray(loc.hour)
rows = []
for hh in range(24):
    ic, t, up, dn, tmb, n = evaluate(S["since day start"], T1, hrs == hh)
    rows.append((hh, ic, t, up, tmb, n))
for hh, ic, t, up, tmb, n in rows:
    print(f"  {hh:02d}:00  IC {ic:+.3f} (t {t:+.1f}) | #1 up {up:.0%} | spread {tmb:+.2f} bp | n {n}")
print("\nBy year (since day start -> next 1h, IC):",
      {y: round(evaluate(S['since day start'], T1, np.asarray(L.index.year) == y)[0], 3) for y in range(2010, 2027)})

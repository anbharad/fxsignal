"""COT01 — CFTC leveraged-funds positioning vs FX direction. Rules: research/COT01_positioning_preregistration.md.
usage: python research/lab/cot01_run.py <cot_zip_dir> <h1_dir> <out_dir>
Reports DEV 2013-20 and TEST 2021-23 only; HOLDOUT 2024-26 is not computed.
"""
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

COT, H1, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
CODES = {"099741": "EUR", "096742": "GBP", "097741": "JPY", "092741": "CHF", "232741": "AUD"}
# price series quoted as CCY per USD-sign: +1 means pair rises when the currency strengthens vs USD
PAIR = {"EUR": ("eurusd", 1), "GBP": ("gbpusd", 1), "JPY": ("usdjpy", -1), "CHF": ("usdchf", -1), "AUD": ("audusd", 1)}
PIP = {"usdjpy": 0.01}
MARKUP_SLIP_PIPS = 2 * (0.3 + 0.1)
FIN = 0.015 / 365
PERIODS = {"DEV 2013-20": ("2013-01-01", "2021-01-01"), "TEST 2021-23": ("2021-01-01", "2024-01-01")}
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(str(s))


# ---------------- COT ----------------
fr = []
for z in sorted(COT.glob("*.zip")):
    with zipfile.ZipFile(z) as zf:
        for n in zf.namelist():
            if n.lower().endswith((".txt", ".csv")):
                fr.append(pd.read_csv(io.BytesIO(zf.read(n)), low_memory=False, dtype={"CFTC_Contract_Market_Code": str}))
            elif n.lower().endswith((".xls", ".xlsx")):
                fr.append(pd.read_excel(io.BytesIO(zf.read(n)), dtype={"CFTC_Contract_Market_Code": str}))
cot = pd.concat(fr, ignore_index=True)
cot.columns = [c.strip() for c in cot.columns]
cot["code"] = cot.CFTC_Contract_Market_Code.astype(str).str.strip().str.zfill(6)
cot = cot[cot.code.isin(CODES)].copy()
cot["ccy"] = cot.code.map(CODES)
cot["date"] = pd.to_datetime(cot.As_of_Date_In_Form_YYMMDD.astype(int).astype(str).str.zfill(6), format="%y%m%d")
oi = cot.Open_Interest_All.astype(float)
cot["lev"] = (cot.Lev_Money_Positions_Long_All.astype(float) - cot.Lev_Money_Positions_Short_All.astype(float)) / oi
cot["am"] = (cot.Asset_Mgr_Positions_Long_All.astype(float) - cot.Asset_Mgr_Positions_Short_All.astype(float)) / oi
cot = cot.drop_duplicates(["ccy", "date"]).sort_values(["ccy", "date"])
log(f"COT rows: {len(cot)}; per currency: {cot.groupby('ccy').date.agg(['min','max','count']).to_dict('index')}")


# ---------------- prices ----------------
def load(p, side):
    fs = sorted(H1.glob(f"{p}-h1-{side}-*.csv.gz"))
    d = pd.concat(pd.read_csv(f) for f in fs)
    d.index = pd.to_datetime(d.timestamp, unit="ms", utc=True)
    return d[~d.index.duplicated()]


px = {}
for p in ["eurusd", "gbpusd", "usdjpy", "usdchf", "euraud"]:
    a, b = load(p, "ask"), load(p, "bid")
    b = b[b.volume > 0]
    j = pd.DataFrame({"bid": b.close, "ask": a.close.reindex(b.index)}).dropna()
    px[p] = j
e, ea = px["eurusd"], px["euraud"].reindex(px["eurusd"].index).dropna()
idx = ea.index
px["audusd"] = pd.DataFrame({"bid": e.bid.reindex(idx) / ea.ask, "ask": e.ask.reindex(idx) / ea.bid})  # synthetic, conservative spread


def at_or_after(df, t):
    i = df.index.searchsorted(t)
    return (df.index[i], df.iloc[i]) if i < len(df) else (None, None)


# ---------------- signals ----------------
def signals(g):
    g = g.set_index("date").sort_index()
    m, s = g.lev.rolling(156, min_periods=104).mean().shift(1), g.lev.rolling(156, min_periods=104).std().shift(1)
    z = (g.lev - m) / s
    d1 = g.lev.diff()
    thr = d1.abs().rolling(156, min_periods=104).quantile(0.70).shift(1)
    s1 = pd.Series(np.where(z > 1.5, -1, np.where(z < -1.5, 1, 0)), index=g.index)
    s2 = pd.Series(np.where(d1.abs() > thr, np.sign(d1), 0), index=g.index).where(thr.notna(), 0)
    return pd.DataFrame({"S1": s1, "S2": s2, "z": z})


trades = []
for ccy, g in cot.groupby("ccy"):
    pair, sign = PAIR[ccy]
    d = px[pair]
    pip = PIP.get(pair, 0.0001)
    sig = signals(g)
    for var in ["S1", "S2"]:
        for weeks in (1, 4):
            busy_until = pd.Timestamp("1900-01-01", tz="UTC")
            for rdate, dirn in sig[var].items():
                if dirn == 0:
                    continue
                monday = (rdate + pd.Timedelta(days=6)).tz_localize("UTC") + pd.Timedelta(hours=7)  # Tue report -> next Mon 07:00 UTC
                if monday < busy_until or monday.year < 2013 or monday >= pd.Timestamp("2024-01-01", tz="UTC"):
                    continue
                t0, r0 = at_or_after(d, monday)
                t1, r1 = at_or_after(d, monday + pd.Timedelta(weeks=weeks))
                if t0 is None or t1 is None:
                    continue
                busy_until = t1
                pos = dirn * sign                      # +1 long the pair, -1 short the pair
                mid0, mid1 = (r0.bid + r0.ask) / 2, (r1.bid + r1.ask) / 2
                gross = pos * np.log(mid1 / mid0) * 1e4
                spr = ((r0.ask - r0.bid) / 2 + (r1.ask - r1.bid) / 2) / mid0 * 1e4
                cost = spr + MARKUP_SLIP_PIPS * pip / mid0 * 1e4 + FIN * (t1 - t0).days * 1e4
                trades.append(dict(var=var, weeks=weeks, ccy=ccy, entry=t0, dir=dirn, gross=gross, net=gross - cost))
T = pd.DataFrame(trades)
T.to_csv(OUT / "cot01_trades.csv", index=False)

rng = np.random.default_rng(7)


def stats(x):
    g, n = x.gross.to_numpy(), x.net.to_numpy()
    t = g.mean() / g.std(ddof=1) * np.sqrt(len(g)) if len(g) > 2 else np.nan
    sgn = np.sign(g)
    absg = g * sgn                            # direction-free move; random direction flips the sign
    rnd = np.array([(absg * rng.choice([-1, 1], len(g))).mean() for _ in range(1000)])
    yrs = x.groupby(x.entry.dt.year).net.mean()
    return dict(trades=len(x), per_year=round(len(x) / max(1, x.entry.dt.year.nunique()), 1), gross_bp=g.mean(), t=t,
                net_bp=n.mean(), rand_p95=np.percentile(rnd, 95), years_pos=f"{(yrs > 0).sum()}/{len(yrs)}")


rows = []
for (var, w), g in T.groupby(["var", "weeks"]):
    for name, (a, b) in PERIODS.items():
        x = g[(g.entry >= a) & (g.entry < b)]
        if len(x):
            rows.append(dict(variant=f"{var} {w}w", period=name, **stats(x)))
R = pd.DataFrame(rows)
log("\nAll variants (bp per trade, Capital.com costs incl. financing):")
log(R.round(2).to_string(index=False))

dev = R[(R.period == "DEV 2013-20") & (R.per_year >= 20)]
ok = dev[(dev.t >= 2.0) & (dev.gross_bp > dev.rand_p95)]
log("")
if ok.empty:
    log("SELECTION: no variant meets gross t >= 2 and > random p95 on DEV -> FAIL at DEV.")
    pick = dev.sort_values("net_bp", ascending=False).iloc[0].variant if len(dev) else None
    log(f"(best DEV net for reference: {pick})")
else:
    pick = ok.sort_values("net_bp", ascending=False).iloc[0].variant
    te = R[(R.variant == pick) & (R.period == "TEST 2021-23")].iloc[0]
    yp = int(te.years_pos.split("/")[0])
    passed = te.net_bp > 0 and yp >= 2 and te.gross_bp > te.rand_p95
    log(f"SELECTED on DEV: {pick}. TEST: net {te.net_bp:+.2f} bp, years {te.years_pos}, gross {te.gross_bp:+.2f} vs rand p95 "
        f"{te.rand_p95:+.2f} -> {'PASS' if passed else 'FAIL'}")

log("\nPer currency (DEV / TEST net bp, all variants):")
T["period"] = np.where(T.entry < pd.Timestamp("2021-01-01", tz="UTC"), "DEV", "TEST")
log(T.pivot_table(index=["var", "weeks", "ccy"], columns="period", values="net", aggfunc="mean").round(1).to_string())

# descriptive: asset managers
am = []
for ccy, g in cot.groupby("ccy"):
    pair, sign = PAIR[ccy]
    d = px[pair]
    for rdate, v in g.set_index("date").am.diff().dropna().items():
        mon = (rdate + pd.Timedelta(days=6)).tz_localize("UTC") + pd.Timedelta(hours=7)
        if not (pd.Timestamp("2013-01-01", tz="UTC") <= mon < pd.Timestamp("2021-01-01", tz="UTC")):
            continue
        t0, r0 = at_or_after(d, mon)
        t1, r1 = at_or_after(d, mon + pd.Timedelta(weeks=1))
        if t0 is not None and t1 is not None:
            am.append((v, sign * np.log(((r1.bid + r1.ask) / 2) / ((r0.bid + r0.ask) / 2))))
am = np.array(am)
log(f"\nDescriptive (DEV): corr(asset-manager weekly change, next-week currency return) = {np.corrcoef(am.T)[0,1]:+.3f} (n={len(am)})")
(OUT / "cot01_result.txt").write_text("\n".join(lines))

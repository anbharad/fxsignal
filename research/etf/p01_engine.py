"""P01 engine — monthly multi-asset simulation for a German EUR investor (research/P01_multiasset_preregistration.md).

Sleeves (EUR): EQ (one global-equity fund = 60/30/10 SPY/EFA/EEM, rebalanced internally at no cost, like one ACWI ETF),
SPY, EFA (separate funds, used by rotation rules), BOND (IEF, EUR-hedged), GLD, DBC, VNQ, CASH (EUR money market).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TAX = 0.26375
ALLOWANCE = 1000.0
TFS = {"EQ": 0.3, "SPY": 0.3, "EFA": 0.3, "EEM": 0.3, "VNQ": 0.3, "BOND": 0.0, "GLD": 0.0, "DBC": 0.0, "CASH": 0.0}
SPREAD = 0.001
ORDER_FEE = 1.0
SLEEVES = ["EQ", "SPY", "EFA", "BOND", "GLD", "DBC", "VNQ", "CASH"]
EQ_MIX = {"SPY": 0.6, "EFA": 0.3, "EEM": 0.1}


# ------------------------------------------------------------------ data → monthly EUR sleeve returns
def month_end(s: pd.Series) -> pd.Series:
    m = s.groupby(s.index.to_period("M")).last()
    m.index = m.index.to_timestamp("M")
    return m


def build_returns(px_usd: dict[str, pd.Series], eurusd_d: pd.Series, i_us: pd.Series, i_ea: pd.Series):
    """Returns (monthly EUR sleeve returns realised at t, monthly USD prices, monthly US/EA rates %, daily EUR returns)."""
    P = pd.DataFrame({k: month_end(v) for k, v in px_usd.items()})
    fx = month_end(eurusd_d).reindex(P.index)            # USD per EUR
    rus, rea = i_us.reindex(P.index).ffill(), i_ea.reindex(P.index).ffill()
    r_usd = P.pct_change()
    fx_ratio = fx.shift(1) / fx                            # EUR value change of 1 USD
    R = pd.DataFrame(index=P.index)
    for k in ["SPY", "EFA", "EEM", "GLD", "DBC", "VNQ"]:
        R[k] = (1 + r_usd[k]) * fx_ratio - 1
    R["BOND"] = r_usd["IEF"] - (rus.shift(1) - rea.shift(1)) / 1200
    R["CASH"] = rea.shift(1) / 1200
    R["EQ"] = sum(w * R[k] for k, w in EQ_MIX.items())
    # daily EUR returns for volatility (S3)
    D = pd.DataFrame(px_usd).sort_index()
    fxd = eurusd_d.reindex(D.index).ffill()
    Rd = pd.DataFrame(index=D.index)
    for k in ["SPY", "EFA", "EEM", "GLD"]:
        Rd[k] = (D[k] / fxd).pct_change()
    Rd["BOND"] = D["IEF"].pct_change()                    # hedged ≈ local return day to day
    Rd["EQ"] = sum(w * Rd[k] for k, w in EQ_MIX.items())
    return R, P, rus, rea, Rd


# ------------------------------------------------------------------ strategies: target weights at month-end t
def w_B1(t, ctx):
    return {"EQ": 1.0}


def w_B2(t, ctx):
    return {"EQ": 0.6, "BOND": 0.4}


def w_S1(t, ctx):
    """Faber GTAA-5: 20% each if USD TR price > 10-month SMA, else that slice to EUR cash."""
    P = ctx["P"].loc[:t]
    w = {}
    for sleeve, tick in (("SPY", "SPY"), ("EFA", "EFA"), ("BOND", "IEF"), ("VNQ", "VNQ"), ("DBC", "DBC")):
        s = P[tick].dropna()
        if len(s) < 10:
            return None
        on = s.iloc[-1] > s.iloc[-10:].mean()
        w[sleeve if on else "CASH"] = w.get(sleeve if on else "CASH", 0) + 0.2
    return w


def w_S2(t, ctx):
    """Antonacci GEM: absolute momentum SPY vs US cash (12m), relative SPY vs EFA, else bonds."""
    P, rus = ctx["P"].loc[:t], ctx["rus"].loc[:t]
    if len(P) < 13:
        return None
    r = P.iloc[-1] / P.iloc[-13] - 1
    cash12 = float(np.prod(1 + rus.iloc[-13:-1].to_numpy() / 1200) - 1)  # rate set at t-12..t-1, accrued next month
    if r["SPY"] > cash12:
        return {"SPY": 1.0} if r["SPY"] >= r["EFA"] else {"EFA": 1.0}
    return {"BOND": 1.0}


def w_S3(t, ctx):
    """Inverse 12-month daily vol (EUR) across equity fund, hedged bonds, gold."""
    Rd = ctx["Rd"].loc[:t].iloc[-252:]
    if len(Rd) < 200:
        return None
    vol = Rd[["EQ", "BOND", "GLD"]].std()
    inv = 1 / vol
    w = inv / inv.sum()
    return {k: float(v) for k, v in w.items()}


STRATS = {"B1_global_equity": w_B1, "B2_60_40": w_B2, "S1_GTAA5": w_S1, "S2_dual_momentum": w_S2, "S3_inverse_vol": w_S3}


# ------------------------------------------------------------------ simulation
def simulate(wfun, R: pd.DataFrame, ctx: dict, start: pd.Timestamp, end: pd.Timestamp, layer: str,
             initial: float = 10000.0, monthly: float = 0.0):
    """layer: 'gross' | 'costs' | 'tax'. Returns DataFrame per month: value, flow, cost, tax, turnover."""
    months = R.loc[start:end].index
    hold = {s: 0.0 for s in SLEEVES}
    basis = {s: 0.0 for s in SLEEVES}
    year_gain, carry = 0.0, 0.0
    rows = []
    first = True
    for i, t in enumerate(months):
        if not first:
            for s in SLEEVES:
                hold[s] *= 1 + (R.at[t, s] if s in R.columns and pd.notna(R.at[t, s]) else 0.0)
        flow = initial if first else monthly
        w = wfun(t, ctx)
        if w is None:
            raise ValueError(f"signal unavailable at {t}")
        total = sum(hold.values()) + flow
        target = {s: total * w.get(s, 0.0) for s in SLEEVES}
        cost = tax = traded = 0.0
        # contributions go to target weights (savings plan, spread only); remainder is rebalancing
        alloc = {s: flow * w.get(s, 0.0) for s in SLEEVES}
        for s in SLEEVES:
            pre = hold[s] + alloc[s]
            delta = target[s] - pre
            buy_contrib = alloc[s]
            if layer != "gross":
                cost += SPREAD * (abs(buy_contrib) + abs(delta)) * (s != "CASH")
                if abs(delta) > 1e-9 and s != "CASH":
                    cost += ORDER_FEE
            # tax on realised gains of sales
            if delta < -1e-9 and hold[s] > 0 and layer == "tax":
                frac = min(1.0, -delta / pre)
                gain = -delta - basis[s] * frac
                year_gain += gain * (1 - TFS[s])
                basis[s] -= basis[s] * frac
            elif delta < -1e-9 and hold[s] > 0:
                basis[s] -= basis[s] * min(1.0, -delta / pre)
            if delta > 0:
                basis[s] += delta
            basis[s] += buy_contrib
            hold[s] = target[s]
            traded += abs(delta)
        # pay costs pro-rata
        if cost:
            tot = sum(hold.values())
            for s in SLEEVES:
                hold[s] -= cost * hold[s] / tot
        # December: settle tax
        if layer == "tax" and t.month == 12:
            net = year_gain + carry
            if net > ALLOWANCE:
                tax = TAX * (net - ALLOWANCE)
                carry = 0.0
            elif net > 0:
                carry = 0.0
            else:
                carry = net
            year_gain = 0.0
            if tax:
                tot = sum(hold.values())
                for s in SLEEVES:
                    share = hold[s] / tot
                    hold[s] -= tax * share
                    basis[s] -= basis[s] * (tax * share / (hold[s] + tax * share)) if hold[s] + tax * share > 0 else 0
        rows.append({"date": t, "value": sum(hold.values()), "flow": flow, "cost": cost, "tax": tax,
                     "turnover": traded / max(total, 1e-9), "weights": {k: round(v, 4) for k, v in w.items()}})
        first = False
    df = pd.DataFrame(rows).set_index("date")
    # time-weighted monthly return (value after flows/costs/taxes vs previous value + this month's flow)
    prev = df["value"].shift(1)
    df["ret"] = (df["value"] - df["flow"]) / prev - 1
    return df


def stats(ret: pd.Series, cash: pd.Series) -> dict:
    r = ret.dropna()
    if len(r) < 12:
        return {"n": len(r)}
    c = cash.reindex(r.index).fillna(0)
    cagr = float((1 + r).prod() ** (12 / len(r)) - 1)
    vol = float(r.std() * np.sqrt(12))
    ex = r - c
    sharpe = float(ex.mean() / ex.std() * np.sqrt(12)) if ex.std() > 0 else np.nan
    eq = (1 + r).cumprod()
    dd = float((eq / eq.cummax() - 1).min())
    w12 = float(((1 + r).rolling(12).apply(np.prod, raw=True) - 1).min())
    return {"n": len(r), "cagr": cagr, "vol": vol, "sharpe": sharpe, "maxdd": dd, "worst12m": w12}


def boot_sharpe_diff_p(a: pd.Series, b: pd.Series, cash: pd.Series, block=12, n=5000, seed=11) -> float:
    """One-sided p for Sharpe(a) − Sharpe(b) > 0, paired circular block bootstrap, centred."""
    idx = a.dropna().index.intersection(b.dropna().index)
    ea = (a.loc[idx] - cash.reindex(idx).fillna(0)).to_numpy()
    eb = (b.loc[idx] - cash.reindex(idx).fillna(0)).to_numpy()
    sr = lambda x: x.mean() / x.std()
    d0 = sr(ea) - sr(eb)
    T = len(idx)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(T / block))
    cnt = 0
    for _ in range(n):
        st = rng.integers(0, T, nb)
        ii = ((st[:, None] + np.arange(block)) % T).ravel()[:T]
        if sr(ea[ii]) - sr(eb[ii]) - d0 >= d0:
            cnt += 1
    return (cnt + 1) / (n + 1)

"""v11.1 LS-FVG signal app — on-demand, paper signals only. Run: streamlit run app.py"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from fxsignal.inputs import load_account, load_events, load_holidays, load_macro
from fxsignal.macro import CurrencyInputs, Obs
from fxsignal.params import P
from fxsignal.risk import Account, OpenPosition
from fxsignal.signal import MacroInputs, evaluate, inspect
from fxsignal.timeutil import BERLIN, berlin_dt

st.set_page_config(page_title="v11.1 Signals", layout="wide")
DATA = Path(__file__).parent / "data"
def cap_secrets():
    """[capital] section; a [capital.com] header is TOML for capital -> com, so accept that too."""
    c = st.secrets["capital"]
    if "api_key" not in c and "com" in c:
        c = c["com"]
    return c


LIVE, LIVE_WHY = False, ""
try:
    if "capital" not in st.secrets:
        LIVE_WHY = "Secrets found, but no [capital] section."
    else:
        missing = [k for k in ("api_key", "identifier", "password") if not cap_secrets().get(k)]
        if missing:
            LIVE_WHY = "Missing in [capital]: " + ", ".join(missing)
        else:
            LIVE = True
except Exception as e:  # no secrets file, or invalid TOML
    LIVE_WHY = f"Secrets not readable: {type(e).__name__}. Check App settings → Secrets (TOML format)."

st.title("v11.1 LS-FVG — manual signals")
import fxsignal as _fx
st.caption(f"App {_fx.__version__} · P-set {P['parameter_set']} · hash {P['_hash']} · **PAPER MODE** · this app never places orders")

# ------------------------------------------------------------------ sidebar: account (Gate 0 inputs)
with st.sidebar:
    st.header("Account")
    acc0 = load_account(DATA / "account.json")
    bal = st.number_input("Balance (EUR)", value=float(acc0.balance), step=50.0)
    eq = st.number_input("Equity (EUR)", value=float(acc0.equity), step=50.0)
    eqh = st.number_input("Equity high (EUR)", value=float(acc0.equity_high), step=50.0)
    sde = st.number_input("Start-of-day equity", value=float(acc0.start_day_equity), step=50.0)
    swe = st.number_input("Start-of-week equity", value=float(acc0.start_week_equity), step=50.0)
    rtd = st.number_input("Realized P&L today (%)", value=float(acc0.realized_today_pct), step=0.05, format="%.2f")
    rwk = st.number_input("Realized P&L this week (%)", value=float(acc0.realized_week_pct), step=0.05, format="%.2f")
    lt = st.number_input("Losses today", value=int(acc0.losses_today), min_value=0, step=1)
    tt = st.number_input("Trades today", value=int(acc0.trades_today), min_value=0, step=1)
    red = st.checkbox("Drawdown-reduced regime active (from journal)", value=acc0.dd_reduced_active)
    pos_txt = st.text_area("Open positions (pair,dir,risk%) one per line", value="",
                           help="e.g. GBP/USD,1,0.5  (dir 1 = long, -1 = short)")
    positions = []
    for line in pos_txt.strip().splitlines():
        try:
            p, dr, r = [x.strip() for x in line.split(",")]
            positions.append(OpenPosition(p, int(dr), float(r)))
        except ValueError:
            st.warning(f"Ignored line: {line}")
    account = Account(balance=bal, equity=eq, equity_high=eqh, start_day_equity=sde, start_week_equity=swe,
                      realized_today_pct=rtd, realized_week_pct=rwk, losses_today=int(lt), trades_today=int(tt),
                      open_positions=positions, dd_reduced_active=red)
    st.divider()
    st.write("Mode:", "🟢 **LIVE data (Capital.com)**" if LIVE else "🧪 **DEMO data** (synthetic day)")
    if not LIVE:
        st.caption(f"Why demo: {LIVE_WHY}")


# ------------------------------------------------------------------ data
@st.cache_data(ttl=60, show_spinner="Fetching candles…")
def live_data(now_key: str):
    from fxsignal.connectors.capital import CapitalClient
    from fxsignal.live import load_live
    c = cap_secrets()
    client = CapitalClient(c["api_key"], c["identifier"], c["password"], demo=c.get("demo", True))
    client.login(encrypted=bool(c.get("encrypted", False)))
    return load_live(client, pd.Timestamp(now_key))


def price_probe():
    """Find Capital.com's undocumented history rules with a few small read-only requests on EURUSD."""
    import time
    from fxsignal.connectors.capital import CapitalClient
    c = cap_secrets()
    cl = CapitalClient(c["api_key"], c["identifier"], c["password"], demo=c.get("demo", True))
    cl.login(encrypted=bool(c.get("encrypted", False)))
    st.subheader("Price API probe (EURUSD)")
    fri = pd.Timestamp("2026-12-04 12:00", tz="UTC")       # a trading day, so windows contain candles
    fmt = "%Y-%m-%dT%H:%M:%S"
    tests = [
        ("MINUTE_5, max=10, no dates", {"resolution": "MINUTE_5", "max": 10}),
        ("MINUTE_5, max=1000, no dates", {"resolution": "MINUTE_5", "max": 1000}),
        ("MINUTE_5, 1 h window (Fri)", {"resolution": "MINUTE_5", "max": 1000, "from": (fri - pd.Timedelta(hours=1)).strftime(fmt), "to": fri.strftime(fmt)}),
        ("MINUTE_5, 1 day window (Fri)", {"resolution": "MINUTE_5", "max": 1000, "from": (fri - pd.Timedelta(days=1)).strftime(fmt), "to": fri.strftime(fmt)}),
        ("MINUTE_5, 3 day window", {"resolution": "MINUTE_5", "max": 1000, "from": (fri - pd.Timedelta(days=3)).strftime(fmt), "to": fri.strftime(fmt)}),
        ("MINUTE_5, 1 h window 30 days ago", {"resolution": "MINUTE_5", "max": 1000, "from": (fri - pd.Timedelta(days=30, hours=1)).strftime(fmt), "to": (fri - pd.Timedelta(days=30)).strftime(fmt)}),
        ("MINUTE_5, only 'to' (Fri) + max=1000", {"resolution": "MINUTE_5", "max": 1000, "to": fri.strftime(fmt)}),
        ("HOUR, 10 day window", {"resolution": "HOUR", "max": 1000, "from": (fri - pd.Timedelta(days=10)).strftime(fmt), "to": fri.strftime(fmt)}),
        ("HOUR, 40 day window", {"resolution": "HOUR", "max": 1000, "from": (fri - pd.Timedelta(days=40)).strftime(fmt), "to": fri.strftime(fmt)}),
        ("HOUR, 1 day window 130 days ago", {"resolution": "HOUR", "max": 1000, "from": (fri - pd.Timedelta(days=131)).strftime(fmt), "to": (fri - pd.Timedelta(days=130)).strftime(fmt)}),
    ]
    rows = []
    for label, params in tests:
        time.sleep(0.15)
        try:
            pr = cl._request("GET", "/api/v1/prices/EURUSD", params=params).json().get("prices", [])
            rows.append({"test": label, "result": f"OK, {len(pr)} candles",
                         "first": pr[0]["snapshotTimeUTC"] if pr else "", "last": pr[-1]["snapshotTimeUTC"] if pr else "",
                         "last (local field)": pr[-1].get("snapshotTime", "") if pr else ""})
        except Exception as ex:
            rows.append({"test": label, "result": str(ex)[-90:], "first": "", "last": "", "last (local field)": ""})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def connection_check():
    """Login-only diagnosis (no secrets shown): input sanity + which environment accepts the credentials."""
    import time
    from fxsignal.connectors.capital import CapitalClient
    c = cap_secrets()
    ident, pw, key = str(c["identifier"]), str(c["password"]), str(c["api_key"])
    st.subheader("Connection check")
    st.write({
        "identifier looks like an email": "@" in ident,
        "identifier has leading/trailing spaces": ident != ident.strip(),
        "password length": len(pw),
        "password has leading/trailing spaces": pw != pw.strip(),
        "api_key length": len(key),
        "api_key has leading/trailing spaces": key != key.strip(),
    })
    for label, demo in (("DEMO server", True), ("LIVE server", False)):
        cl = CapitalClient(key.strip(), ident.strip(), pw, demo=demo)
        time.sleep(1.2)
        try:
            cl.encryption_key()
            st.write(f"{label}: API key accepted ✅ (encryption key endpoint)")
        except Exception as e:
            st.error(f"{label}: API key rejected: {str(e)[:160]}")
            continue
        for enc in (False, True):
            time.sleep(1.2)  # POST /session allows 1 request per second per key
            kind = "encrypted password" if enc else "plain password"
            try:
                cl.login(encrypted=enc)
                st.success(f"{label} ({kind}): login OK" + ("" if demo == c.get("demo", True) else f" → set demo = {str(demo).lower()}")
                           + (" → set encrypted = true" if enc else ""))
                break
            except Exception as e:
                st.error(f"{label} ({kind}): {str(e)[:160]}")


@st.cache_data(ttl=3 * 3600, show_spinner="Fetching macro data from official sources…")
def live_macro(hour_key: str):
    from fxsignal.macrodata import build
    set_optional_keys()
    return build(pd.Timestamp.now(tz="UTC"), DATA)


def set_optional_keys():
    """Optional free keys from Secrets, e.g. [bls] key = "..." (BLS v2: 500 requests/day instead of ~25 per IP)."""
    from fxsignal import macrodata
    try:
        macrodata.BLS_KEY = (st.secrets.get("bls") or {}).get("key") or None
    except Exception:
        macrodata.BLS_KEY = None


def demo_macro() -> MacroInputs:
    def mk(**kw):
        base = dict(cb_decision="hold", y2_change_20d_bp=Obs(0.0), cpi_latest=Obs(2.0), cpi_prior=Obs(2.0),
                    pmi=Obs(50.0), cot_pct=Obs(50.0))
        base.update(kw)
        return CurrencyInputs(**base)
    cur = {c: mk() for c in ["USD", "EUR", "GBP", "JPY", "CHF", "AUD"]}
    cur["EUR"] = mk(cb_decision="hike", y2_change_20d_bp=Obs(20), pmi=Obs(54), cpi_latest=Obs(2.6), cpi_prior=Obs(2.4))
    cur["USD"] = mk(cb_decision="cut", y2_change_20d_bp=Obs(-20), pmi=Obs(46), cpi_latest=Obs(1.2), cpi_prior=Obs(1.5))
    return MacroInputs(cur, {c: 0.0 for c in cur}, vix_close=18.0, vix_5d_change=0.0)


if LIVE:
    now = pd.Timestamp.now(tz="UTC").floor("min")
    try:
        data = live_data(now.isoformat())
    except Exception as e:
        st.error(f"Capital.com connection failed: {type(e).__name__}: {str(e)[:300]}")
        st.info("Common causes: wrong API key/password, key created on the live account while demo = true "
                "(or the reverse), 2FA not enabled, or the key has expired.")
        if "/prices/" in str(e):
            price_probe()
        else:
            connection_check()
        st.stop()
    mb = live_macro(now.strftime("%Y-%m-%d %H"))
    macro = MacroInputs(mb.currencies, mb.y2_change_5d_bp, mb.vix_close, mb.vix_5d_change)
    events, holidays = load_events(DATA / "events.csv"), load_holidays(DATA / "holidays.csv")
else:
    from fxsignal.synth import demo_data
    data = st.cache_resource(demo_data)()
    macro, events, holidays = demo_macro(), [], set()
    hhmm = st.select_slider("Demo clock (Berlin, Tue 10 Feb 2026)",
                            options=[f"{h:02d}:{m:02d}" for h in range(7, 18) for m in range(0, 60, 5)], value="15:00")
    now = berlin_dt(pd.Timestamp("2026-02-10").date(), hhmm) + pd.Timedelta(seconds=30)

st.write(f"Evaluation time: **{now.tz_convert(BERLIN):%a %d %b %Y %H:%M:%S} Berlin**")
if now.tz_convert("America/New_York").dayofweek == 5 or (now.tz_convert("America/New_York").dayofweek == 4 and now.tz_convert("America/New_York").hour >= 17) \
        or (now.tz_convert("America/New_York").dayofweek == 6 and now.tz_convert("America/New_York").hour < 17):
    st.info("FX market is closed (Fri 17:00 – Sun 17:00 New York). Signals resume Monday; data below is from Friday.")

if LIVE:
    blocked = sorted({r["ccy"] for r in mb.audit if not r["use"] and r["ccy"] != "ALL"})
    vix_bad = any(r["ccy"] == "ALL" and not r["use"] for r in mb.audit)
    with st.expander(f"Data quality — blocked: {', '.join(blocked) or 'none'}{' · VIX unusable (all blocked)' if vix_bad else ''}",
                     expanded=bool(blocked) or vix_bad):
        st.caption("Data quality only — not a score, not a signal. Scored: FRESH · DELAYED (within normal publication "
                   "lag) · KNOWN_GAP (official gap, latest valid value used, nothing imputed). Blocked → currency DATA "
                   "BLOCKED: STALE · MISSING · SOURCE_ERROR (site/HTTP) · SCHEMA_CHANGED (source format changed) · "
                   "INVALID (failed unit/range/date checks). obs = period the value describes, released = when published.")
        aud = pd.DataFrame(mb.audit)
        aud = aud.sort_values(["use", "ccy"], kind="stable")   # problems first
        cols = ["ccy", "factor", "status", "value", "obs", "released", "source", "note"]
        if st.toggle("Show provenance (URL, fetch time, response hash)", value=False):
            cols += ["fetched", "url", "sha256"]
        st.dataframe(aud[cols], hide_index=True, width="stretch",
                     column_config={"note": st.column_config.TextColumn(width="large")})
        st.caption("Source diagnostics: re-fetches every source live and packs the raw responses + a report "
                   "(HTTP status, content type, size, hash) into a zip. Public data only, no keys. Upload it to Claude "
                   "to turn the real files into parser test fixtures.")
        if st.button("Capture raw source responses"):
            from fxsignal import __version__ as _v
            from fxsignal.macrodata import capture_sources
            set_optional_keys()
            with st.spinner("Fetching every source (~30–60 s)…"):
                st.session_state["diag_zip"] = capture_sources(pd.Timestamp.now(tz="UTC"), DATA, _v)
        if st.session_state.get("diag_zip"):
            st.download_button("Download source_diagnostics.zip", st.session_state["diag_zip"],
                               file_name=f"source_diagnostics_{pd.Timestamp.now(tz='UTC'):%Y%m%d_%H%M}.zip",
                               mime="application/zip")

with st.expander("Data check (candles received per pair)"):
    rows = []
    for pr, pdx in data.items():
        r = {"pair": pr}
        for tf in ("m5", "m15", "h1"):
            df = getattr(pdx, tf)
            r[f"{tf} candles"] = len(df)
            r[f"{tf} last open (Berlin)"] = df.index[-1].tz_convert(BERLIN).strftime("%a %d %b %H:%M") if len(df) else "—"
        step = {"m5": 5, "m15": 15}
        r["grid aligned"] = all((getattr(pdx, tf).index.minute % m == 0).all() for tf, m in step.items())
        r["bid/ask"] = "bid_open" in pdx.m5 and pdx.m5["bid_open"].notna().all()
        r["first M5 (Berlin)"] = pdx.m5.index[0].tz_convert(BERLIN).strftime("%d %b") if len(pdx.m5) else "—"
        rows.append(r)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

# ------------------------------------------------------------------ evaluate
out = evaluate(now, data, macro, events, holidays, account)
plan = out["plan"]
g0 = plan["gate0"]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Gate 0", "PASS" if g0.passed else "BLOCKED", g0.regime)
c2.metric("Drawdown", f"{g0.drawdown_pct:.2f}%")
c3.metric("B_day / B_week", f"{g0.b_day:.2f}% / {g0.b_week:.2f}%")
c4.metric("VIX regime", plan["vix_regime"] or "MISSING")

COLORS = {"EXECUTABLE": "🟢", "WAIT": "🟡", "EXPIRED": "⚪", "INVALIDATED": "⚪", "REJECTED": "🔴", "MISSED": "🟠"}


def fmt(x, nd=5):
    return "—" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def chart(pair: str, rep: dict):
    m5 = data[pair].m5
    day = now.tz_convert(BERLIN).normalize().tz_convert("UTC")
    seg = m5[(m5.index >= day + pd.Timedelta(hours=6)) & (m5.index < now)]
    if seg.empty:
        return
    x = seg.index.tz_convert(BERLIN)
    fig = go.Figure(go.Candlestick(x=x, open=seg["open"], high=seg["high"], low=seg["low"], close=seg["close"], name=pair))
    for label, key, color in [("pool", "pool_level", "#888"), ("BOS", "bos_level", "#1f77b4"), ("SL", "sl", "#d62728"),
                              ("TP", "tp", "#2ca02c"), ("entry", "entry_ref", "#9467bd")]:
        if rep.get(key) is not None:
            fig.add_hline(y=rep[key], line_dash="dot", line_color=color, annotation_text=label)
    if rep.get("fvg"):
        fig.add_hrect(y0=rep["fvg"][0], y1=rep["fvg"][1], fillcolor="orange", opacity=0.2, line_width=0, annotation_text="FVG")
    fig.update_layout(height=380, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width='stretch', key=f"chart-{rep['role']}-{pair}")


def card(rep: dict):
    status = rep.get("status", "WAIT")
    st.subheader(f"{COLORS.get(status, '⚪')} {rep['role'].upper()}: {rep['pair']} {rep['direction']} — {status}")
    if rep.get("diagnostic"):
        st.info("Diagnostic run: the 06:45 daily gates were NOT applied. This is not a signal.")
    if status == "EXECUTABLE":
        st.success(f"Valid until {rep['valid_until'].tz_convert(BERLIN):%H:%M:%S} Berlin. "
                   "Before any manual order: fetch your live Capital.com bid/ask and recheck R:R, stop, size, events. "
                   "Any change → cancel.")
    cols = st.columns(4)
    cols[0].write(f"**Tier** {rep.get('tier')} · score {fmt(rep.get('pair_score'), 2)}")
    cols[1].write(f"**State** {rep.get('state', '—')} · code {rep.get('code') or '—'}")
    cols[2].write(f"**Entry** {fmt(rep.get('entry_ref'))} · grade {rep.get('entry_grade') or '—'}")
    cols[3].write(f"**SL / TP** {fmt(rep.get('sl'))} / {fmt(rep.get('tp'))} · R:R {fmt(rep.get('rr'), 2)}")
    st.write(f"Pool **{rep.get('pool') or '—'}** {fmt(rep.get('pool_level'))} · sweep extreme {fmt(rep.get('sweep_extreme'))} · "
             f"BOS {fmt(rep.get('bos_level'))} · FVG {rep.get('fvg') or '—'} · objective {rep.get('objective') or '—'}")
    if rep.get("units"):
        st.write(f"Size **{rep['units']:.0f} units** · risk {rep.get('risk_pct')}% · stop {rep.get('stop_pips')} pips")
    if rep.get("next_required"):
        st.write(f"Next required: _{rep['next_required']}_")
    chart(rep["pair"], rep)
    with st.expander("Gate checks and state log"):
        if rep.get("checks"):
            st.json(rep["checks"])
        for e in rep.get("state_log", []):
            st.write(f"{e['time'].tz_convert(BERLIN):%H:%M} · {e.get('from')} → **{e['to']}** {e.get('code') or ''} {e.get('reason') or ''}")


st.header("Signals")
if not out["signals"]:
    st.warning("No eligible primary/backup today — see the daily plan for reason codes.")
for rep in out["signals"]:
    card(rep)

st.header("Daily plan (06:45 snapshot)")
st.write(f"Primary: **{plan['primary'] or '—'}** · Backup: **{plan['backup'] or '—'}**")
rows = []
for p in plan["plans"].values():
    rows.append({"pair": p.pair, "universe": p.universe, "dir": {1: "LONG", -1: "SHORT", 0: "—"}[p.direction],
                 "score": p.score, "tier": p.tier, "HTF": p.htf, "fresh": p.fresh_count, "MKT": p.market,
                 "codes": ", ".join(p.codes), "eligible": p.eligible})
st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')

with st.expander("Currency scores and market strength"):
    cs = pd.DataFrame({c: {"score": v["score"], **(v["factors"] or {}), "missing": ", ".join(v["missing"])}
                       for c, v in plan["currency_scores"].items()}).T
    st.dataframe(cs, width='stretch')
    st.dataframe(plan["strength"], width='stretch')

# ------------------------------------------------------------------ v10-R currency intelligence (display only)
from fxsignal import intelligence as INTEL  # noqa: E402


def _heat(v):
    if not isinstance(v, (int, float)) or pd.isna(v):
        return "color: #888"
    a = min(abs(v) / 2.0, 1.0)
    rgb = "22,163,74" if v > 0 else "220,38,38"
    return f"background-color: rgba({rgb},{0.15 + 0.55 * a:.2f})"


st.header("Currency Intelligence (v10-R · research, display only)")
st.warning(INTEL.VALIDATION_NOTE)
mc1, mc2 = st.columns([2, 3])
model = mc1.radio("Scoring model", list(INTEL.MODELS) + ["Custom (sensitivity only)"], index=0)
if model.startswith("Custom"):
    base = INTEL.MODELS["M02 Hybrid 50/35/15 (proposed)"]
    with mc2:
        st.caption("Custom weights are for sensitivity viewing only — never historically validated.")
        raw = {k: st.slider(k, 0, 100, int(round(v * 100)), 5, key=f"w_{k}") for k, v in base.items()}
    tot = sum(raw.values()) or 1
    weights = {k: v / tot for k, v in raw.items()}
else:
    weights = INTEL.MODELS[model]
    mc2.dataframe(pd.DataFrame({"weight": {k: f"{v:.0%}" for k, v in weights.items()}}).T, hide_index=True)

price = INTEL.price_strength(data)
tbl = INTEL.score_table(plan["currency_scores"], price, weights)
tbl["Divergence"] = [INTEL.divergence(f, m) for f, m in zip(tbl["Fundamental"], tbl["Market"])]
if tbl.attrs.get("structural_gaps"):
    st.caption(f"Not available for any currency, weight removed and renormalised: {', '.join(tbl.attrs['structural_gaps'])}.")
ok = tbl[tbl["status"] == "ok"].dropna(subset=["Combined"])
k1, k2, k3, k4 = st.columns(4)
if len(ok) >= 2:
    top, bot = ok["Combined"].idxmax(), ok["Combined"].idxmin()
    k1.metric("Strongest", top, f"{ok.loc[top, 'Combined']:+.2f}")
    k2.metric("Weakest", bot, f"{ok.loc[bot, 'Combined']:+.2f}")
    k3.metric("Max differential", f"{ok.loc[top, 'Combined'] - ok.loc[bot, 'Combined']:.2f}")
    k4.metric("Research pair (not a signal)", f"{top}/{bot}")
blk = tbl.index[tbl["status"] == "BLOCKED"].tolist()
if blk:
    st.caption(f"Combined score BLOCKED (missing inputs, no neutral fill): {', '.join(blk)} — market strength still shown.")

show = tbl[["Fundamental", "Market", "Sentiment", "Combined", "status", "Divergence"]].sort_values("Combined", ascending=False, na_position="last")
st.dataframe(show.style.map(_heat, subset=["Fundamental", "Market", "Sentiment", "Combined"]).format(
    {c: "{:+.2f}" for c in ["Fundamental", "Market", "Sentiment", "Combined"]}, na_rep="—"), width="stretch")

pm = INTEL.pair_matrix(tbl["Combined"])
st.caption("Pair score matrix: row = base, column = quote, value = base − quote (positive = base stronger).")
st.dataframe(pm.style.map(lambda v: _heat(v / 2) if isinstance(v, float) else "").format("{:+.2f}", na_rep="—"), width="stretch")
prs = []
for p in list(P["universe_execute"]) + [x for x in P.get("universe_observe", []) if x not in P["universe_execute"]]:
    b, q = p.split("/")
    v = pm.loc[b, q] if b in pm.index and q in pm.columns else np.nan
    prs.append({"pair": p, "score": v, "class": INTEL.pair_class(v), "bias": "base stronger" if v > 0 else ("quote stronger" if v < 0 else "—")})
st.dataframe(pd.DataFrame(prs).sort_values("score", key=lambda s: s.abs(), ascending=False), hide_index=True, width="stretch",
             column_config={"score": st.column_config.NumberColumn(format="%+.2f")})

with st.expander("Factor detail (−2 … +2) and price-strength inputs"):
    det = tbl[list(INTEL.FUND) + list(INTEL.SENT) + ["PRICE", "missing"]].join(price.drop(columns=["PRICE"]), how="left")
    st.dataframe(det, width="stretch")
    st.caption("Price strength = 0.15·s1d + 0.35·s5d + 0.50·s20d; s = relative strength vs the six-currency mean ÷ "
               "2013–2023 typical dispersion, clipped to ±2. Fundamental = mean of CB, 2Y, INF, GRO; Sentiment = mean of "
               "RSK (VIX regime), POS (COT). The pillars are display aggregates; the combined score uses the model weights.")
cbc, tcc = st.columns(2)
with cbc:
    st.subheader("Central banks and 2Y yields")
    st.dataframe(INTEL.cb_table(macro.currencies), width="stretch")
with tcc:
    st.subheader("D1 / H4 technical context (observation only)")
    tc = INTEL.technical_context(data)
    st.dataframe(tc, hide_index=True, width="stretch",
                 column_config={"20d range position": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.0f%%")})
st.subheader("Economic event calendar (next 7 days)")
upcoming = [e for e in events if now <= e.time_utc <= now + pd.Timedelta(days=7)]
if not events:
    st.info("No events loaded — data/events.csv is empty. Add Tier-1 events (currency, kind, time_utc) to show them here.")
elif not upcoming:
    st.caption("No Tier-1 events in the next 7 days in data/events.csv.")
else:
    st.dataframe(pd.DataFrame([{"currency": e.currency, "kind": e.kind,
                                "time (Berlin)": e.time_utc.tz_convert(BERLIN).strftime("%a %d %b %H:%M")} for e in upcoming]),
                 hide_index=True, width="stretch")

st.subheader("Forward prediction journal (frozen M01 / M02 / M03)")
_jp = Path(__file__).parent / "data" / "journal" / "v10r_summary.json"
if not _jp.exists():
    st.info("Journal starts with the first scheduled weekday run (≈06:50 Berlin, GitHub Actions → data/journal). "
            "Frozen models are recorded daily; outcomes at 4h / 1d / 5d / 20d appear as they mature.")
else:
    js = json.loads(_jp.read_text())
    st.caption(f"Frozen id {js.get('frozen_id')} · records: {js.get('records')} since {str(js.get('first_record'))[:16]} UTC · "
               f"updated {str(js.get('updated_utc'))[:16]} UTC")
    jr = [{"model": m, "horizon": h, **v} for m, hs in js.get("models", {}).items() for h, v in hs.items()]
    if jr:
        jdf = pd.DataFrame(jr)
        jdf["rank_ic_ci95"] = jdf["rank_ic_ci95"].apply(lambda x: f"[{x[0]:+.2f}, {x[1]:+.2f}]" if isinstance(x, list) else "—")
        st.dataframe(jdf, hide_index=True, width="stretch",
                     column_config={"rank_ic_mean": st.column_config.NumberColumn(format="%+.3f"),
                                    "sw_hit_rate": st.column_config.NumberColumn(format="%.0f%%"),
                                    "sw_mean_return_bp": st.column_config.NumberColumn(format="%+.1f")})
    else:
        st.caption("No matured outcomes yet.")
st.caption(INTEL.power_note() + " Until then the journal is evidence-gathering, not a verdict.")

snap = INTEL.snapshot(tbl, model, now)
st.download_button("Download today's snapshot (for the forward prediction log)", snap.to_csv(index=False).encode(),
                   file_name=f"v10r_snapshot_{now.tz_convert('UTC'):%Y%m%d_%H%M}.csv", mime="text/csv")

st.header("Inspect any pair (diagnostic)")
ic1, ic2, ic3 = st.columns(3)
ipair = ic1.selectbox("Pair", list(P["universe_execute"]))
idir = ic2.radio("Direction", ["LONG", "SHORT"], horizontal=True)
if ic3.button("Run engine"):
    card(inspect(ipair, 1 if idir == "LONG" else -1, now, data, account, events))

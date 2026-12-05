# fxsignal: v11.1 LS-FVG manual-signal app

An on-demand signal app for the v11.1 Master Daily Trading Sheet (Manual Signals Merged).
**Paper signals only.** The app never places, changes or cancels orders. Live trading stays prohibited until the §24 promotion gates pass.

## Run the demo (no API key)

```bash
pip install -r requirements.txt
streamlit run app.py
```

Without secrets, the app runs on a synthetic EUR/USD day (Tue 10 Feb 2026) with a scripted LS-FVG setup. Move the demo clock to watch the states change: WAITING → ARMED (14:15) → TRIGGER CONFIRMED (14:45) → RETEST ACTIVE (14:50) → EXECUTABLE (15:00).

## Run on Capital.com demo data

1. Open a Capital.com **demo** account and turn on 2FA.
2. Go to Settings → API integrations and generate a key. Set a custom password and an expiry. The key is shown once.
   Capital.com keys always carry trading permission (there's no read-only key). This app blocks every non-market-data route itself (`connectors/capital.py`, allowlist plus a test).
3. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and fill it in.
4. Fill in `data/macro.json` (weekly baseline, daily 2Y/VIX). Missing values block the currency; they're never scored as 0.
5. Optional: add Tier-1 events to `data/events.csv` and holidays to `data/holidays.csv`.
6. Run `streamlit run app.py`, then press **R** or reload to re-evaluate. Nothing runs in the background.

### Check on the first live call

- `snapshotTimeUTC` in `/prices` is assumed to be the candle **open** time.
- The epic for each pair is assumed to be `EURUSD`, etc. Confirm with `CapitalClient.search_markets("EURUSD")`.

## Layout

| Path | Spec | What |
|---|---|---|
| `config/11.1-MANUAL.json` | §25 | Frozen P01–P33 (hash shown in the app) |
| `fxsignal/indicators.py` | P01–P03 | Wilder ATR, ADR, k=2 fractals with confirmation time |
| `fxsignal/daily.py` | §5, §5A, §7, §8A | HTF veto, 5 freshness flags, strength rank, JPY proxy |
| `fxsignal/macro.py` | §1–§4, §6 | Factor rubric, weighted score, tiers, EUR/AUD leg, data blocking |
| `fxsignal/levels.py` | §9A, §12A | Sell-side pools, H1+ objectives |
| `fxsignal/engine.py` | §8, §9 | LS-FVG state machine with clocks, invalidation, reset, MISSED |
| `fxsignal/risk.py` | §0, §8A, §10–§12 | Gate 0, skips, structural stop, target, R:R, no-chase, grade, sizing |
| `fxsignal/signal.py` | §13, §28 | 06:45 plan, primary/backup, signal report, inspect mode |
| `fxsignal/connectors/capital.py` | blueprint §2 | Read-only Capital.com client |
| `tests/test_spec.py` | blueprint Part 5 | Acceptance tests |

Shorts use an exact price mirror (p → −p, high↔low, bid↔ask), so the long rules apply unchanged. The tests verify this.

## Tests

```bash
python -m pytest -q
```

## Defaults chosen for the spec's open points (fail-closed, change only via a new version)

- Interval gaps (e.g. 14.9 vs 15 bp): thresholds are lower bounds on the unrounded value. Tiers compare the score rounded to 2 dp.
- BOS level: most recent M15 swing confirmed **strictly before** the breach candle opened.
- Several pools breached at once: the lowest reclaimed pool is the swept pool. All pools are logged.
- FVG c3 may close one M15 after the BOS candle. TRIGGER CONFIRMED time = c3 close.
- Objective: nearest unswept H1+ level above the **BOS close**, registered at the BOS close.
- Equal highs/lows: H1 swings from the last 5 trading days, within 0.10 × ATR(H1).
- MISSED: price reaches the objective level (stricter than TP) before 17:00.
- Signal validity: next M5 open + 60 s.
- Spread median: needs 20 full trading days of M5 bid/ask in the same window. Fails closed (SPREAD) until then.
- Opposite-side sweep: applied literally. If the BOS breaks a buy-side pool and price closes back below it within 2 M15 candles, the setup is INVALIDATED. **Review this in Phase 0**, it may cut many setups.

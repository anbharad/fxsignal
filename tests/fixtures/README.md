# Real source responses

Captured unmodified from the deployed app's "Capture raw source responses" button
(source_diagnostics_20261205_1424.zip, 5 Dec 2026 14:17 UTC). SHA-256 values are in that zip's report.json.
Synthetic test payloads elsewhere in tests/ are built from documented formats and are labelled as such.

| File | Source | Notes |
|---|---|---|
| rba/f2-data_20261205.csv | RBA F2 daily | IDs FCMYGBAG2D…; publication 04-Dec-2026, last obs 02-Dec-2026 |
| abs/cpi_3.10001.10.50.M_20261205.csv | ABS CPI 2.0.0 | REGION 50 label is "Australia"; MEASURE 3 "Percentage change from previous year" |
| snb/rendeiduebd_CHF_2J_20261205.csv | SNB new-methodology spot curve | PublishingDate 2026-12-01, last obs 2026-11-30 (published monthly) |
| bls/v1_threshold_reached_20261205.json | BLS API v1 | Daily request threshold reached (shared Streamlit Cloud IP) |

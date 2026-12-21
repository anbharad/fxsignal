# H03 result — bp rule on 2024-01-01..2026-12-16 (semi-clean, computed once on 2026-12-21 after PREREG commit 96418a7)

H02 monthly no-macro predictions, 4-bar grid. Capital.com-like cost from the bid price at each bar, financing included; c = 0.702.

| Variant | Trades | Hit | Avg bp | t | 2024 (n / bp) | 2025 | 2026 |
|---|---|---|---|---|---|---|---|
| PRIMARY cost+2 | 243 | 49% | −1.34 | −0.34 | 112 / −4.9 | 84 / +5.1 | 47 / −4.4 |
| S1 cost+1 | 605 | 51% | +1.66 | +0.85 | 271 / −0.5 | 223 / +5.8 | 111 / −1.4 |
| S2 ECN+2 | 264 | 49% | −1.07 | −0.29 | 115 / −4.4 | 98 / +5.0 | 51 / −5.2 |

Read: no edge visible out of sample (dev +2.6 bp → −1.3 bp), but also not significantly negative. The frozen F01
forward test continues unchanged; per PREREG this result changes nothing in the rule.

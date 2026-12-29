# Direct probability of scarce wind and price-spike risk — 29 December 2026

**Non-commercial research only; the stable dashboard and point-price forecast are unchanged.** Private notices/capacity inputs, intermediate features, individual private forecasts and trained private models remain local. Only aggregate private research metrics and public-input experimental forecasts may enter the public repo.

## Wind risk

A separate classifier estimates Finland's hourly wind production <=2,000 MW. Inputs are original regional weather forecasts and lagged observed-production scale, calendar/lead and forecast power-curve/shape features; no target-hour measurements. Quarterly model fits use only completed target dates strictly before the simulated block. No low-wind class reweighting for the probability fit. Logistic calibration on the logit and lead uses only earlier exact-vintage OOF forecasts and their settled observations (last 180 days; minimum 30 dates and 10 dates of each outcome); early warmup falls back to the raw score. Two reference probabilities use earlier exact-vintage OOF own point or own point and Q20 estimates, with logistic calibration.

Same 6,780 validation and 8,040 test forecast pairs (69 test target days; 1,818 low-production pairs). Exact original weather vintages only for evaluation; older reconstructed forecast data are training-only. Calibration is estimated, not guaranteed.

| Wind risk model | Test Brier (lower better) | Test average precision (higher better) |
|---|---:|---:|
| Own point reference | 0.123232 | 0.66209 |
| Own point + Q20 reference | 0.124654 | 0.67607 |
| Direct raw classifier | 0.127427 | 0.66530 |
| Direct calibrated classifier | 0.123659 | 0.66659 |

The direct calibration improves its raw Brier score about 3.0%, but does not clearly outperform both simple references. Use the predeclared calibrated feature for the downstream hypothesis, not a test-based choice.

## Matched historical price experiment

Freeze 2026-12-27 08:00 UTC, same 5,295 archived V2-matched hourly/lead predictions across 47 target days (730 price >=20 snt/kWh pairs, 146 unique hours on 14 days). Same 81,960/89,160 training row counts and targets. Previous regional control reproduced exactly (MAE 4.729921904). Existing inputs include forecast consumption/net demand and regional wind, as-of outage notices and import/export restrictions. Notice categories are source codes, not definitively verified planned/unplanned labels. The new probability and same-day forecast probability mean/maximum are added; the system variant additionally uses probability-weighted forecast net load, reported non-wind generator unavailable MW, reported import limitation MW and Q20 production/derived net-load scenarios. These interactions are statistical proxies, not a physical reserve-margin calculation.

| Candidate | Test price MAE | Spike MAE | Recall | Precision | AP | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Prior regional control | 4.730 | 16.621 | 43.42% | 57.12% | 0.56300 | 0.104229 |
| + direct wind scarcity probability | 4.739 | 16.592 | 45.89% | 58.06% | 0.58148 | 0.103115 |
| + probability, system interactions and Q20 | 4.771 | 16.738 | 44.25% | 61.17% | 0.59159 | 0.106160 |

All price errors VAT-inclusive snt/kWh. At threshold chosen on earlier validation to match the control's 376 alerts, the test control yields 317 true positives and 238 false positives; the probability model 330 and 235; the full-system model 311 and 186. These are forecast-pair counts, not counts of independent price hours. The full-system risk ranking AP improves, but Brier and point forecast error worsen; test alert rates differ. The risk gate requires >=2% validation AP improvement with no Brier deterioration, then the same later test gate; neither candidate qualifies on validation. The separate historical price gate also fails. This repeatedly inspected test period gives exploratory, not independent evidence. No promotion.

## Prospectively issued public-input test

`publish_scarcity_risk_shadow.py` adds actual first-issued 1–5 day wind risks and a separate public-input price alert comparison. Both price models have weather, own wind MW, an OOF model of measured public consumption (forecast temperature/calendar only), predicted net load and earlier settled price context. Candidate adds probability, Q20 and probability-weighted net demand. Same training rows, alerts selected from a previous 60-day exact-vintage validation period, final risk heads trained on completed dates only. Price scores are uncalibrated. No private outage or capacity data in this public archive. Evaluate only real creation times and complete measured wind/settled prices; price eligible only if made before the conservative preceding-day 11:45 Finnish cutoff. Review when >=30 successful origin and target days and >=10 event days. Retain immutable first snapshots.

Full dry-run using 2026-12-28 archived weather/source (120 hours, 97,685 price training rows, both validation-selected thresholds 0.1) succeeded and **did not archive a backdated prediction**. At the time of this change (2026-12-29 morning before 08:00 UTC forecast issue), no actual daily scarcity risk snapshot exists yet. The workflow at 08:18 UTC starts the daily pipeline after the initial issue; early pushes run tests only. No auto-promotion. Long-range 6–14 day risk remains separate.

## Real flow-based import-capacity information — next research source

Historical UMM import restrictions are not actual market transfer capacity. The Nordic RCC describes a **preliminary flow-based domain** published approximately 21:00 D-2, non-validated and subject to changes; the handbook says preliminary publications can be updated through 07:00 D-1. Thus a real forecast-time capture may improve capacity context, but archived original publication time/version and availability must be verified before historical use. Do not sum separate maximum bilateral flows: simultaneous attainability is not guaranteed. A query to the documented preliminaryDomain API for a small historical sample timed out in this session. No JAO data was added or used in the test. Next: verify reliable retrieval and publication timestamps, archive original snapshots privately, determine a meaningful jointly feasible net import bound/proxy, check rights, then test on matched leads (do not substitute later final capacity or realized flow).

Official source links:
- Nordic RCC, Preliminary Flow-based Domain: https://nordic-rcc.net/nordic-rcc-now-publishes-preliminary-flow-based-domain-on-jao-publication-tool/
- Nordic publication handbook v1.5: https://publicationtool.jao.eu/PublicationHandbook/Nordic_PublicationTool_Handbook_v1.5.pdf
- Fingrid ended old SE1-FI bilateral official dataset: https://data.fingrid.fi/en/datasets/24

Weather source Open-Meteo / NOAA GFS (CC BY 4.0, free noncommercial API), measured production/consumption Fingrid, existing price collection Sahkotin. Commercial rights review remains necessary.

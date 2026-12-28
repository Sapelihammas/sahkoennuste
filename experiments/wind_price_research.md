# Wind prediction and price spikes — December 28, 2026

**Non-commercial research only; neither production V2 nor the existing long-range price forecast was replaced.**

## Historical hypothesis

Frozen comparison at 2026-12-27 08:00 UTC, 5,295 archived V2-matched hourly/lead predictions across 47 target days (730 predictions of actual prices >=20 snt/kWh, representing 146 unique hours on 14 days). VAT included. The newer public-input spatial wind estimator was fitted out-of-fold, using only training target days earlier than each quarterly origin block; early approximated weather vintages supplement training only. The existing private classified-outage/net-load price experiment was repeated with the same matched training row counts (81,960 and 89,160), the same frozen underlying ensemble, validation-only correction selection and identical evaluation timestamps/leads. The prior matched original wind result reproduced exactly.

| Historical model | Price MAE | Spike MAE | Risk recall >=20 | Risk precision >=20 |
|---|---:|---:|---:|---:|
| Frozen ensemble | 4.918 | 17.951 | — | — |
| Original MW inputs | 4.792 | 16.959 | 43.15% | 63.77% |
| Previous private regional MW model | 4.730 | 16.621 | 43.42% | 57.12% |
| New own weather-only spatial MW input | 4.820 | 17.202 | 36.71% | 66.67% |

Point errors: snt/kWh. High-price MAE rose 3.50% against the previous regional model; overall MAE rose 1.91%. Fewer false alarms, but 49 additional missed spike forecast pairs relative to that model at each model's validation-selected threshold. The test period was previously inspected, historical wind/price observations may be revised, and independently selected correction thresholds differ. This is not a clean prospective hybrid test; no original Fingrid forecast is imputed to earlier periods. Only aggregate private research metrics are stored, not private notices/models/per-hour predictions.

## Prospective controlled comparison

`wind_price_shadow.py` fits an independent public-input price median and 20 snt/kWh risk head on time-blocked own wind predictions, forecast regional weather, calendar and previous completed-day price context. At actual issue time, the same fitted models are applied to the archived own and hybrid wind MW, changing only MW and derived day/hour wind shape. No outage or municipality-capacity data or restricted derived model is published; no calibrated risk claim. Each first daily pair is written immutably with both source and creation times. Score only if issued before the conservative previous-day Finnish 11:45 cutoff and the target has settled. Use matched operator-active days including unchanged hours of those days. Track price MAE/RMSE, normal/spike MAE, bias, risk precision/recall at an uncalibrated fixed 0.5, average precision and Brier score by lead. Require >=30 origin and target days and >=10 spike days per operator lead before review; this is a minimum sample, not a promotion rule. No automatic promotion.

The first actual paired snapshot was created 2026-12-28 at 13:46 UTC. It includes 120 hourly pairs and 96 pre-cutoff pairs; only lead 2 (24 hours) has both operator input and is price-eligible. Lead 1 was late; leads 3–5 have no operator input. Long-range GFS/ECMWF wind accuracy is monitored separately; this experiment does not yet test price effects for 6–14 days.

Weather forecast data: Open-Meteo / NOAA GFS (CC BY 4.0, attribution required, non-commercial API use). Fingrid wind production and forecast via existing open-data collection; price history through existing Sahkotin collection. Commercial usage rights to be resolved before commercial deployment.

## Matched wind-error follow-up

`wind_price_diagnostics.py` reproduces the previous regional MW candidate and the newer own MW model on all 5,295 matched price forecast pairs. All pairs have corresponding actual wind. Descriptive outcome-conditioned groups (not prediction-time features):

| Group | Prior regional wind MAE (MW) | New own wind MAE (MW) | Prior bias (MW) | New own bias (MW) |
|---|---:|---:|---:|---:|
| All 5,295 pairs | 1121 | 1017 | -624 | -242 |
| Price below 20 (4,565 pairs) | 1104 | 974 | -763 | -356 |
| Price at least 20 (730 pairs) | 1227 | 1285 | +245 | +470 |
| Actual wind at most 2,000 MW (803 pairs) | 1059 | 1232 | +942 | +1150 |

The new wind model is more accurate on average yet worse when wind production is scarce or prices are high. On the high-price group it overpredicts average wind by 470 MW instead of 245 MW; this is a plausible contributor to missed price spikes, not proof of causation. The next controlled hypothesis should specifically penalize wind overprediction in low-production regimes and validate low-wind lower-percentile estimates, then test price risk at comparable precision/recall. No outcome-dependent feature or automatic promotion.

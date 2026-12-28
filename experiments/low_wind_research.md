# Scarce wind / lower wind quantile — 28 December 2026

**Non-commercial research only.** No production price forecast, stable dashboard, hybrid wind predictor or 6–14 day forecast has been changed. Private classified outage data and regional-capacity artifacts remain local; only aggregated comparison metrics are published.

## Design

Original weather inputs and seasonal/hourly features are unchanged. Quarterly out-of-fold median wind forecasts use only measured training target dates strictly before each origin block. The two fixed candidates give observed production <=2,000 MW 1.5x and 3x training weights. No realized wind or electricity price is an inference feature. A separate 20th quantile regression head estimates a lower production scenario; order it at or below the selected median point, not a guaranteed physical lower bound.

Select weight on the earlier exact-vintage wind validation period: >=3% improvement in scarce-wind absolute error and lower mean positive error, with overall MAE/RMSE at most 5% worse. If no candidate qualifies, retain original median. The test period had previously been inspected; older reconstructed forecast vintages are training only, and actual measurements may be revised.

## Wind outcome (same 8,040 forecast pairs, 69 actual days)

| Model | All wind MAE (MW) | <=2,000 MW MAE | <=2,000 MW bias |
|---|---:|---:|---:|
| Original own median | 1104 | 1310 | +1230 |
| 1.5x weighting (validation-selected) | 1149 | 1108 | +988 |
| 3x weighting (specialist only) | 1285 | 831 | +695 |

The selected 1.5x version reduces low-wind error 15.5% and positive bias 19.7%, but all-hour MAE increases 4.0%. The 3x variant sacrifices too much all-hour accuracy. Positive bias means predicted wind > observed wind. On the exact 5,295 price-matched forecast pairs, 1.5x reduces wind MAE during high-price hours from 1,285 MW to 1,213 MW; the 3x head reduces it further to 1,024 MW at the expense of overall wind accuracy.

Estimated Q20 on 8,040 later test pairs: actual wind below estimated value 15.8%, actual at/above estimated value 84.2%; pinball loss 397.7 MW. Compare the earlier-validation-derived own residual Q20 baseline: actual below estimate 29.7%, pinball 417.6 MW. This is roughly 4.8% better pinball loss; coverage is conservative and not guaranteed. The original signed-error band has a different nominal level and is not a calibrated reference. No calibration claim.

## Frozen private historical price test

Same 5,295 V2-matched price forecast pairs across 47 days, including 730 >=20 snt/kWh pairs (146 unique hours on 14 days). Same 81,960/89,160 training row counts, base ensemble, outage and load features; correction rules selected earlier, not on this test. All errors are VAT-inclusive snt/kWh.

| Model | MAE | Spike MAE |
|---|---:|---:|
| Best previous regional model | 4.730 | 16.621 |
| Newer own median (previous experiment) | 4.820 | 17.202 |
| 1.5x scarce-wind point | 4.803 | 17.034 |
| 1.5x point + Q20 downstream features | 4.841 | 17.256 |
| Best previous regional point + Q20 features | 4.761 | 16.644 |

No candidate among these passes the existing promotion gate vs best prior research. The similarly matched price correction with the previous fixed rule is also recorded. Forecast-only conditional taper gates were evaluated using only predicted own or Q20 signal for inference; none of 12 predefined variants meets the tighter 2% overall MAE validation guard while achieving the desired low-wind improvements.

## Genuine prospective comparison

`publish_low_wind_shadow.py` archives the two weighted wind candidates, selected lower Q20 and three independently fitted **public-input** price models: own median; validation-selected scarce-wind point; and scarce-wind point + Q20 features. These are independent non-commercial research models, not the private historical price model or the operator blend. Only actual first-issued predictions are scored, no backdating. For the price comparison, all models share matched training rows and target times; forecast formation must precede the conservative local 11:45 publication cutoff on the prior day. Each forecast row includes the UTC timestamp and local target date. Wind scores need settled actual production; price scores use settled hourly price, VAT included, risk threshold 0.5 is an uncalibrated fixed diagnostic. Review only with >=30 origin and target days and >=10 pertinent low-wind/spike days. No automatic promotion.

First actual snapshot generated 2026-12-28 at 13:58:25 UTC: 120 hours, of which 96 qualify for future price evaluation. Lead 1 was late; leads 2–5 eligible. Existing Fingrid hybrid shadow continues separately. No long-range price claim. All raw weather/price input access reuses existing sources; attribution Open-Meteo / NOAA GFS (CC BY 4.0 and noncommercial API), Fingrid and Sahkotin. Commercial rights review remains needed before commercial deployment.

## Supplemental specialist follow-up

The strong 3x model had the lowest validation low-wind MAE, so it was tested as an additional input **without replacing** the best previous regional point. Its forecast MW, difference from the original point, scenario net load and forecast-day scenario peak were added to otherwise unchanged price features. Same 5,295 test pairs, same train counts and earlier correction-rule selection. Test MAE 4.7547 vs 4.7299, >=20 spike MAE 16.5994 vs 16.6205; change is too small to establish an improvement. Alert precision 62.61% vs 57.12%, recall 39.45% vs 43.42%; Brier 0.103217 vs 0.104229. No promotion gate passed. The follow-up hypothesis was inspired by an already inspected historical test, so this is exploratory, not independent evidence. The strong head is archived as a wind candidate but its private price-feature hypothesis is not published as prospective price predictions.

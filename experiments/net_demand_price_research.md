# Net-demand forecasts and price-tail correction (2026-12-27)

Private research, no production changes and no automatic promotion. The
previous weather-only prospective workflow completed successfully. Its first
snapshot was recorded; real forecast errors cannot be evaluated until eligible
target dates settle. This experiment evaluates only aggregate historical data.

## Design

Reproduce the exact previous 4.91774396 snt/kWh VAT-inclusive fixed ensemble
and its classified-outage correction (4.78732368). Refit the same models and
verify the original validation/test reference and evaluation pair alignment.
Earlier validation has 5,150 pairs; later test 5,295 pairs, 47 target days.
Several leads forecast the same hour. This is the previously inspected test,
not new independent evidence. V2 archive issue times are not identical.

Fit load and wind regressors from settled Fingrid MW history using only weather
and calendar features known at the issue. Quarterly rolling out-of-fold refits
can predict the next quarter only after prior target dates, with at least 180
training days. Earlier historical measurement revisions remain possible.
Wind p95 uses the previous 90 days before local origin-day midnight as a lagged
proxy for growing wind capacity. Net demand subtracts only wind from load; it
is NOT a measure of the full physical reserve or available import capacity.
Use same-origin forecast net demand daily mean, peak, range, hour deviation,
and one-hour ramp, no gaps filled or cross-origin ramps; validate 23/25-hour
DST days. Missing daily/ramp features stay missing rather than fabricated.

Use a shortened matched-training control (81,960 earlier and 89,160 later
training rows; old reference 109,195/116,395). All candidates are evaluated on
exactly the same original full validation/test pairs. Compare control,
weather + MW, outages + MW, and outages + MW + shape features. Select correction
using the existing frozen grid, first validation only. A new MW model must
meet the existing gate against both the old correction and matched control
(>=1% MAE reduction, >=5% spike MAE reduction, no RMSE increase, ordinary-hour
MAE <=105% of reference). No candidate qualifies on validation. Do not select
a variant on the test. Report paired calendar-day bootstrap sensitivity only;
nearby days may still be correlated and no independent significance is claimed.

## Results

| Research variant | MAE overall | MAE >=20 | MAE <20 | 20+ recall | 20+ precision |
|---|---:|---:|---:|---:|---:|
| Previous fixed ensemble | 4.91774 | 17.95062 | 2.83363 | n/a | n/a |
| Previous classified correction | 4.78732 | 16.89703 | 2.85083 | 33.01% | 64.61% |
| Matched shorter-training control | 4.75492 | 16.68308 | 2.84746 | 37.26% | 63.26% |
| Weather + net demand | 4.81364 | 17.09701 | 2.84938 | 23.56% | 69.64% |
| Classified + net demand | 4.79153 | 17.00695 | 2.83813 | 40.27% | 63.77% |
| Classified + net demand + shape | 4.79247 | 16.95867 | 2.84695 | 43.15% | 63.77% |

The shape variant caught 315/730 positive forecast pairs vs 241/730 for the
previous model (272/730 for the matched control); false positives were 179 vs
132 (158 control). All thresholds separately selected on earlier validation;
more alerts partly explain higher recall. Average precision improved modestly
vs matched control (.58894 vs .58259), Brier worsened (.107783 vs .103446).
No 50+ alerts, with only 2 actual 50+ hours on a single day. This is promising
for discrimination, not calibrated risk or alert suitability. Price MAE did
not improve relative to previous correction. Control's small gain from less
history does not reach gate; the day bootstrap interval includes zero.

Full test MW prediction MAE: load 740 MW (7,927 pairs), wind 1,281 MW (7,930),
net demand 914 MW (7,927). Current wind prediction distortion is a possible
bottleneck; next focus is regional wind generation forecasts (capacity and
power curve effects, preserving as-issued forecasts) and accurately available
cross-border capacity rather than more unconstrained price corrections.
These are engineering hypotheses, not a causal attribution. Better data and
independent prospective comparisons are required before promotion.

```sh
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 python net_demand_price_research.py --as-of '2026-12-27T08:00:00Z'
python -m unittest discover -s tests
```

51 tests passed locally. Only code, tests, and aggregate research metrics
are checked in; no restricted notices, per-hour features, or trained UMM
models/forecasts. No updates to production or alerts; outage source rights
and original historical measurement vintages remain unverified.

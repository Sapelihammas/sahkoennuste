# Hybrid wind research and prospective 1–14 day forecast (28 Dec 2026)

Research only, zero change to current electricity-price forecast/dashboard.
Three improvements: Fingrid + own wind forecast for days 1–2, own regional
model days 3–5, daily 6–14 day GFS/ECMWF trial, plus empirical error bands.
No municipal capacity artifacts, market notices or protected source records
are required by this separate model. Uses existing wind measured history,
forecast weather and operator snapshots already collected in this project.

## Short MW model, operator trial

Train a capacity-proxy-normalized weather-only model from the 11 regional GFS
sites. No private municipality weights: use equal region aggregate power
curves, dispersion, humid near-freezing exposure proxy, hour/season/lead,
and a learned spatial variant with individual regional winds. Scale by
historical 90-day wind generation p95 available before each origin local day
(72h maximum lag for statistic; not true installed capacity). Quarterly
historical refits train on only earlier target dates; exact validation/test
origins only. Choose spatial variant on earlier validation with low wind and
RMSE guard. Test: 8,040 forecast pairs over 69 target days, overall MAE
1104.34 MW; by lead 642, 836, 1101, 1306, 1675 MW. This sample differs from
previous 7,927 pairs, so do not claim a strictly matched comparison to that
model. Earlier short model aggregate MAE and both variants in JSON.

Use genuine latest whole Fingrid snapshot received by 08 UTC each UTC issue
day with all four quarter-hour values per hour. Days 1 and 2 only; fixed
engineering hypotheses 75% and 50% operator weights respectively. If an hour
is missing, fallback to own forecast; days 3–5 always own. Diagnostic on
312 matched pairs from seven settlement dates, reconstructed own forecast
and genuinely captured operator vintages (not a prospective own replay):

| Variant | MAE MW | MAE at <=2000 MW |
|---|---:|---:|
| Own | 837.15 | 1041.20 |
| Fingrid | 745.92 | 708.46 |
| Fixed blend | 751.04 | 858.33 |

Do not optimize weights on seven days, or claim blend beats Fingrid. Track
several frozen comparison weights 0/.25/.5/.75/1 prospectively, separately by
lead, and require 30 origin and target days and 10 low-wind target days for
review. No automatic selection/promotion.

## Daily 6–14 day weather trial

Collect 115 original 00 UTC ECMWF IFS runs from Open-Meteo (predeclared
Mon/Wed/Fri sampling, April 2026 through 28 Dec). Archive 114 original past
runs with checksums and today's exact input with the first real snapshot.
Weather data attribution: Open-Meteo / ECMWF IFS and Open-Meteo / NOAA GFS,
CC BY 4.0, modified to five common Finnish representative weather grid points;
noncommercial API research. No actual weather. Both sources evaluated on
same exact matched origins and complete DST-aware daily average MW targets,
185 validation forecast pairs (23 origins), 227 later test pairs (27 origins,
62 distinct target days). A daily value cannot be evaluated with a partial day.

Initial exact-only model suffers clear historical underprediction when spring
and summer train an autumn model. Compare a second training hypothesis using
older conservative fixed-offset GFS forecasts at leads 5–6, source tagged as
training only and not relabeled to longer leads. These older GFS daily features
are shared prior training for both GFS/ECMWF; not earlier true ECMWF vintages.
Select seasonal-prior training via earlier validation (MAE 1077 vs 1758 MW).
This additional experiment was motivated by the previously inspected results,
so treat the entire historical test as exploratory. Train only targets before
earlier validation/test starts, select ECMWF weights on validation by horizon
group from fixed grid (0,.25,.5,.75,1, RMSE safeguard). Independently retain a
fixed 50/50 challenger before prospective tracking, not chosen on test.

| Daily forecast | Validation MAE MW | Later test MAE MW |
|---|---:|---:|
| GFS | 1084 | 1785 |
| ECMWF | 1121 | 1684 |
| Validation-selected | 1077 | 1764 |
| Fixed 50/50 | 1079 | 1702 |

Validation selected 50% ECMWF on days 6–8, GFS on days 9–14. Fixed 50/50
looks better on the inspected test but ECMWF alone was slightly better still;
keep all three forecasts for new data, no retrospective model-switching.
Critically, low-wind daily MAE of the validation-selected model is 1937 MW
(test); not suitable for deterministic peak-price alerts. Earlier seasonal
bias improves but uncertainties remain very large.

## Empirical uncertainty and real prospective tracking

Calibrate signed residual 10th/90th percentile bands on earlier exact
validation per short lead / grouped daily lead. Later held-out coverage for
own hourly model ~66–74%, long selected daily 49–55%, below nominal 80%.
Widen the live display envelope to include model disagreement; actual
coverage of the widened band is not yet demonstrated. It is not a calibrated
probability or reliable threshold alert. Do not equate wind bands to price
ranges. Separate snapshot records source forecasts, operator weights,
selected and fixed daily blends, envelopes and real `generated_at`.

On 28 Dec first actual snapshot created at 13:34:38 UTC / 15:34 Helsinki,
operator snapshot retrieved at 02:00:40 UTC. 120 short target hours and 9
long target days, both weather sources available. First 24h are already past
conservative price-auction cutoff and explicitly ineligible for price model
training, 96 remaining hours and 9 daily targets eligible at generation.
A daily GitHub Actions workflow runs at/after 08 UTC, retrains from settled
history, preserves first actual snapshot per origin. Freshness cutoff 72h;
if ECMWF unavailable use labeled GFS fallback with no uncertainty band.
Track settled complete hourly/daily MW only, matched common source rows,
low-wind errors, intervals, candidate weights, and price-eligible counts;
separate from live electricity app and no automatic promotion. New daily
weather vintages archived in `history/wind_shadow_weather`; no private data.

```sh
python collect_ecmwf_wind.py --end 2026-12-28
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 python wind_hybrid_model.py --as-of '2026-12-27T08:00:00Z'
python -m unittest discover -s tests
# Only current real issue, no retroactive publish:
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 python publish_wind_hybrid_shadow.py
```

68 local tests passed. No new measured price accuracy claim: operator history
is too short and the price-model data must be aligned with genuinely issued
pre-auction predictions. Preserve the 4.73 snt/kWh historical price result as
separate research baseline, not a result of this blend.

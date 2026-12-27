# Outage-aware high-price risk research (2026-12-27)

Research only. The production V2 dashboard, its automatic updates, and the
weather-only ensemble shadow remain unchanged. No operational warning is sent.

## Why

A shortage depends on demand, wind, available dispatchable capacity and
imports, not temperature alone. Point-price MAE is not the same objective as
identifying expensive hours. The target is a **Finnish hourly average >=20
snt/kWh including VAT**, not an individual 15-minute price. Each forecast
origin/target combination counts once; a physical hour may repeat at different
lead times. All candidates use the same test pairs within each experiment.

## Outage experiment

Use the previously collected private Nord Pool UMM cache and Swedish nuclear
UMM cache. See [market_outages.md](market_outages.md) and
[nordic_market.md](nordic_market.md) for source terms, coverage and reproduction
of the input caches. The latest message revision available at 08 UTC on the
simulated issue day is used; later edits/cancellations do not change earlier
forecasts. MW restrictions are deduplicated and are NOT complete actual
availability or flow-based market capacity. This study includes domestic
nuclear, wind and other production, reported border import/export restrictions,
and Swedish nuclear restrictions. Missing notices are not proof of availability.

Same classifier architecture as the existing risk model, earlier validation
threshold chosen by F1. Candidate selection requires no Brier score increase,
>=3% improvement in average precision, no F1 decrease and no more than 3
percentage-point precision loss on validation. The same criteria are checked
on the historical test, without tuning on test. This is a conservative research
gate only, not prospective validation. Score is not a calibrated probability.

| Test model | TP | FP | Recall | Precision | AP | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Weather | 260 | 237 | 27.5% | 52.3% | .46149 | .095533 |
| Domestic generation | 162 | 75 | 17.1% | 68.4% | .50324 | .093196 |
| Domestic generation + border | 225 | 124 | 23.8% | 64.5% | .51633 | .093489 |
| + Swedish nuclear | 260 | 147 | 27.5% | 63.9% | .50673 | .091727 |

7,935 matched forecast-hour pairs, 945 high-price events, 69 target days.
Validation selected domestic generation + border; it narrowly fails the test
F1 gate (about .348 vs .361 weather). The regional variant reduced false
alarms by 38.0% at unchanged recall on this previously inspected test, but was
not selected on validation. **No promotion or public UMM-dependent forecasts.**

## Residual-demand experiment

Predict consumption and wind separately in MW and subtract wind from load.
Generate the extra predictors out of fold: fixed quarterly models trained
only on settled target dates before the quarter; at least 180 prior days.
Older original weather forecast approximations are training-only; risk model
validation/test use exact weather vintages. A lagged wind-production p95 over
90 days proxies fleet growth, not installed capacity. Only earlier local days
contribute. Partial, misaligned and overlapping MW measurement intervals are
excluded, not filled. Archived measurement revisions are not independently
verified. Residual demand here excludes wind only; it is not the complete
physical residual demand or market shortage. The warm-up reduces training
sample, so compare only matched models within this second experiment.

## Reproduction

Run locally with the existing historical and weather caches. Private message
files must not be committed, redistributed or uploaded as workflow artifacts.
The public repo contains source code and aggregate metrics only. Public or
commercial use of the UMM source requires separate rights review before
any live collection or predictions are published.

```sh
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 python spike_outage_research.py --as-of '2026-12-27T08:00:00Z'
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 python residual_demand_research.py --as-of '2026-12-27T08:00:00Z'
python -m unittest discover -s tests
```

## Next

Prospective validation of independent future dates, including different
seasons, price levels and outages. Investigate legally usable versioned
outage and forecasted flow-based capacity sources before public integration.
Useful risk alerts must measure missed spikes, false alarms, calibration and
lead-specific performance, not merely point-price accuracy. Unplanned failures
that are not announced by the forecast cutoff cannot be predicted using UMMs.

### Residual-demand test result

The second experiment used 81,960 earlier training forecast-hour pairs after
out-of-fold MW warm-up (not the same training sample as the first experiment).
Its matched test used the same 7,935 pairs and 945 events.

| Test model | TP | FP | Recall | Precision | AP | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Weather (matched baseline) | 214 | 139 | 22.6% | 60.6% | .49905 | .095915 |
| + Predicted load and wind | 186 | 88 | 19.7% | 67.9% | .49243 | .096268 |
| + Domestic outages and border only | 334 | 283 | 35.3% | 54.1% | .50922 | .094195 |
| + Both load/wind and domestic outages/border | 444 | 333 | 47.0% | 57.1% | .52514 | .092820 |

MW forecast MAE: load 740 MW, wind 1,281 MW, load-minus-wind 914 MW. The
combined variant captures substantially more spikes on the later test, but
also more false alerts. It performs worse than matched weather baseline on
earlier validation (AP .31656 vs .32560; Brier .04958 vs .04602). No new
candidate clears validation gate, so retain weather for now. This is a useful
research direction, not evidence for automatic adoption. All 32 local
software tests pass; no changes to scheduled production workflows.

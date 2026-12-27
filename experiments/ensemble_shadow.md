# Horizon ensemble and high-price risk — 2026-12-27

Research only, stable V2 is unchanged. The Nordic weather shadow is also
unchanged. No proprietary market records or future realized data are used.
Inputs: existing Finnish price history and Open-Meteo / NOAA GFS (CC BY 4.0)
derived Finnish and Nordic weather forecasts.

## Historical exploration

Use the original weather architecture with same training, validation and
test date split. Pair the archived out-of-sample V2 predictions by target
hour and lead; their weather vintage is not an identical operational
replay. Prior experiments already examined this test period. Results are
exploratory, not independent evidence for deployment. MAE and RMSE in
snt/kWh incl VAT, 5,295 paired forecast-hours / 47 distinct target days.

| Variant | MAE | RMSE | Absolute errors >=10 snt/kWh (%) |
|---|---:|---:|---:|
| V2 | 5.254 | 8.313 | 15.505 |
| Nordic weather | 4.966 | 8.637 | 16.752 |
| Prior fixed horizon rule | 4.918 | 8.167 | 15.411 |
| Validation-selected weights | 4.846 | 8.324 | 15.921 |

The fixed hypothesis (Nordic weights 0 / 0 / .5 / .5 / .75 for days 1–5)
improves MAE 6.4% and RMSE 1.8%, with only a tiny improvement in >=10-cent
errors. On actual high-price hours, its MAE is 17.951 vs V2 17.815,
so it does **not** solve high-price prediction. A grid-based rule
selected on the earlier validation window has lower test MAE but higher
RMSE. Freeze and prospectively track **both** variants. Fixed is the
primary shadow because the stated aim is not just MAE but avoiding large
errors; this is a diagnostic choice after inspecting the retrospective
test, never a production decision.

## Separate risk score

A histogram-gradient-boosted classifier using only predictors available at
the original forecast time targets an hourly average >=20 snt/kWh incl
VAT. Fixed threshold 0.15 chosen by F1 on the earlier validation period;
not optimized on the test. The output score is not calibrated to a
guaranteed probability. On the 5,295 V2-matched forecast-hour pairs:
730 high-price events, classifier 178 true / 117 false alerts, recall
24.4%, precision 60.3%; V2 point-price threshold 57 true / 3 false
alerts, recall 7.8%, precision 95%. The actual hour can occur at multiple
forecast leads; counts are forecast-hour pairs, not unique hours.
Classifier Brier score 0.109 (paired) vs V2 binary score 0.128;
on the entire 8,045-row test the classifier Brier 0.094 vs training
climatology 0.109. Majority of high-price events are missed, so no
user-facing warning or point-forecast adjustment is activated.

## Daily prospective workflow

The existing Nordic shadow job publishes its own results first, then
runs `publish_ensemble_shadow.py` with the same weather caches; package
versions pinned to the successful GitHub environment to reduce drift.
If V2 or Nordic predictions are stale, incomplete or from a different
Finnish origin, fail closed. Match UTC hourly intervals including DST.
Train the risk model on settled local dates only. Store both component
prices and both frozen blends, with actual generation timestamps.
Snapshot the first forecast per issue date without overwriting it.
Compare only completed local days, with **all** forecast outputs at
least 15 minutes before the conservative previous-day Finnish noon
market cutoff. Report MAE, RMSE, tail errors, per-lead metrics, risk
precision/recall and Brier. At least 28 paired issue dates, 30 target
dates, >=20 origins per lead, >=3% aggregate MAE gain, no RMSE or >=10
cent error-rate deterioration, and no lead >5% worse are required before
review. No automatic promotion. Neither UI nor production forecasts are
changed.

Forecast: `docs/forecast-ensemble-shadow.json`.
Prospective metrics: `docs/forecast-ensemble-shadow-evaluation.json`.
Frozen weights and risk threshold: `evaluation/ensemble_shadow_config.json`.
Historical metrics: `evaluation/ensemble_experiment.json`.

Reproduce historical experiment with populated GFS caches:
```sh
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 python ensemble_research.py --as-of 2026-12-27T08:00:00Z
python -m unittest discover -s tests -p test_ensemble_shadow.py
```

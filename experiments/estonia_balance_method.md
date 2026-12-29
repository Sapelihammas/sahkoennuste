# Estonia balance and Sweden prospective risk experiments

Research only. The existing operational electricity price forecast is unchanged.

## Estonia

- Source: Elering AS, public power-system measurement history (`https://dashboard.elering.ee/api/system/with-plan`). Keep only measured production, consumption and renewable production. The historical dispatch plans may include intraday revisions and are **not** original day-ahead forecast vintages. Do not use them as predictors.
- The collection code handles hourly records, empty quarter-hour placeholders and the transition to genuine 15-minute observations in November 2025. Require all four quarter-hours for a complete post-transition hourly record; reject conflicts rather than interpolate. Time keys are UTC.
- Use four representative Estonia locations and approximate geographic weights, with archived Open-Meteo GFS 00 UTC Single Runs from April 2026. Preserve each forecast's issuance time. Earlier fixed-offset Previous Runs provide conservative training-only inputs, not exact day-ahead vintages. The documented archive gap is excluded rather than filled with observed weather.
- Train separate production, consumption and direct net-surplus models using weather, calendar and lagged measurements. At each quarterly refit, use labels at least 21 days older than the refit and lagged features available before origin. Archived measurements may still have later corrections. Select direct versus component net surplus on earlier validation only. The result is a statistical power-balance proxy, not a physical interconnector limit or guaranteed export capacity.
- Compare against the identical Sweden-enhanced model and frozen price-correction rule on the same origin/target pairs. Select the risk threshold from the earlier validation alert budget. Compare MAE, high-price MAE, average precision, Brier score and alert recall/precision on unchanged test pairs; resample delivery days for uncertainty. The same test was examined in previous experiments and is exploratory, not a fresh independent holdout. Do not promote solely on these results.

## Prospective Sweden validation

- `swedish_surplus_prospective.py` creates a separate, local research shadow with a public-weather/price context control and the same control plus Sweden production/consumption forecasts. The private outage context is not yet available as an automatically refreshed original-vintage feed, so this is not identical to the earlier private control.
- Record the actual creation time, forecast origin, original GFS run, each eligible delivery hour and both predictions. Require full data coverage. If a current run lacks a required field, explicitly supply an earlier available archived run for **both** variants. Reject forecasts generated after the conservative day-ahead cutoff and refuse to overwrite a daily snapshot. Score after target prices become available, not at generation time.
- `--historical-check` separately examines the prospective model design on the previous frozen historical matched sample. No result from that sample counts as genuine live evidence.
- No scheduled runner is installed: the research requires an authorized private storage and execution environment before daily automated snapshot publication or storage can be configured. Public GitHub Actions must not expose the private datasets, predictions, serialized models or results.

## Data handling

Keep Elering measurements and related results under `experiments/elering_private/`, and forecast caches under `estonia_weather_cache/`. Sweden snapshots and evaluation remain under `experiments/esett_private/`. Do not commit raw or derived records, private models or results to the public repository. Weather source: Open-Meteo GFS archived forecasts; free API use is limited to noncommercial research under its terms. Confirm original data-provider licensing and any commercial use/redistribution rights independently before deployment.

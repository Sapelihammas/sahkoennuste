# Weather price challenger (shadow model)

The production V2 and the existing daily outlook remain in service. The new
candidate is retrained daily by `.github/workflows/weather-challenger.yml`.
The repository contains a compressed initial GFS archive (April–December 2026)
and earlier conservative day-6/7 training inputs, so cache eviction does not
require downloading all historical runs again. Future runs fetch incremental data.
The dashboard's 14-day view shows the weather candidate as a separate
experimental curve for days 6–14, never as published market prices.

## Data and availability

- Finnish spot price history, excluding VAT for modelling, VAT included in reports.
- Open-Meteo GFS global, 00 UTC individual runs from April 2026 onward, at
  five Finnish locations. Forecast origins use an 08 UTC availability buffer.
- Conservative fixed-lead forecasts from January 2024 supplement training
  only. For a simulated lead N we use previous_day(N+1), leaving extra
  availability time; the exact-run validation/test is kept separate.
- Inputs are trained only from completed Finnish local days before each
  simulated origin. Temperature/heating, wind speed and a simple nonlinear
  wind power proxy, radiation and calendar/price history are features. The
  proxy is not a forecast of measured nationwide installed capacity.
- Long forecast horizon is 6–14 future Finnish calendar days; model predicts
  daily averages. Five-day shadow forecasts are hourly. The six-month
  outlook is unchanged.
- The API is used for the user's non-commercial research. Attribution:
  [Open-Meteo](https://open-meteo.com/en/docs/single-runs-api), GFS data
  served under CC BY 4.0. Review API terms before commercial deployment.

## Tests and promotion

Models use a time-separated validation set, later held-out evaluation
period, no training target on or after the first following test origin, and
an 18-month training weight half-life. The production V2 historical
comparison is paired by date, hour and lead against its earlier out-of-sample
archive (input issue times differ). It is not a perfect same-run replay.

Initial held-out results, 27 December 2026, VAT included:

- Hourly weather challenger 5.410 MAE vs V2 5.254 on 47 common target days.
- Validation-selected exploratory blend: 5.144 MAE vs 5.254, but RMSE
  8.788 vs 8.313. Rejected for production.
- Daily weather challenger 6.130 MAE vs price-history blend 6.449 on
  64 target days. Both MAE and RMSE improved on the initial historical test.
- Additional experiments test adaptive bias calibration and recent
  measured consumption and wind generation; neither passes the gate
  against V2 on the original common test period.

Each new issue date is archived immutably, matched to the current
production forecasts when available, and evaluated only after targets
settle, excluding predictions issued after previous local day noon.
Same-day issue times are recorded, not claimed identical. The system
reports eligibility for model review after sufficient paired dates and
improved MAE/RMSE, not an automatic production change. Uncertainty bands
are historical residual quantiles, not guaranteed ranges.

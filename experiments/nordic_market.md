# Nordic market challenger — 2026-12-27

Private research experiment; the stable V2 dashboard and existing weather
challenger are not changed. The intent is to test, not assume, that regional
market context improves Finnish spot-price forecasts.

## Sources and availability

- [Open-Meteo Single Runs](https://open-meteo.com/en/docs/single-runs-api):
  NOAA GFS 00 UTC runs as known at 08 UTC, eight representative Swedish,
  Norwegian and Danish sites. 14 Finnish target calendar days including DST.
  Historical previous-run offsets 2–7 (at least one extra day of lead)
  supplement training only. GFS run 2026-06-11 is missing in both the
  Finnish and Nordic archives. Sites are coarse wind/demand proxies, not
  observed future generation or load, and not calibrated MW forecasts.
  Open-Meteo data CC BY 4.0, free hosted API non-commercial only with limits.
- [NVE reservoir statistics](https://api.nve.no/doc/magasinstatistikk/):
  Norway total and NO3+NO4 reservoir-fill anomalies relative to the fixed
  pre-2021 weekly climatology. Data: NVE under Norwegian Licence for Open
  Government Data (NLOD); link to service when publishing derivative work.
- [Energiföretagen Sverige weekly statistics](https://www.energiforetagen.se/statistik/elstatistik/arkiv-aldre-statistik/)
  and [Kraftläget weekly reports](https://www.energiforetagen.se/statistik/kraftlaget/kraftlagets-arkiv/):
  Swedish national weekly reservoir filling. 2023–25 annual archived weekly
  spreadsheets, 2026 report PDFs. Use only reported weeks dated at least
  seven days before forecast issue, with past-only fallback up to 28 days.
  Published values can contain retrospective corrections; full original
  vintages were not independently verified. Do not redistribute raw files;
  commercial/public application rights need confirmation.
- [Nord Pool UMM](https://www.nordpoolgroup.com/49aff4/globalassets/download-center/remit/remit-umm-services-general-terms-19.11.2024.pdf):
  privately collect nuclear notices for Sweden, all publication revisions.
  Use only the latest version published by simulated origin 08 UTC;
  preserve cancellations and deduplicate parent/child announcements.
  Reported MW are not full physical availability. No source raw data,
  per-target features, or trained UMM model/forecasts are published.
- **Not tested:** actual forecasted cross-zonal capacity. [Nordic RCC](https://nordic-rcc.net/nordic-rcc-and-tsos-publish-first-forecasted-flow-based-domains-through-nucs-27-november-2026/)
  first published indicative M-1/W-1 flow-based domains on Nov 26/27, 2026.
  These are not final market capacity; one month is insufficient for the
  current historical evaluation. [Preliminary D-2 domain](https://nordic-rcc.net/nordic-rcc-now-publishes-preliminary-flow-based-domain-on-jao-publication-tool/)
  is available the evening two days before delivery, so could be useful
  specifically for next-day forecasts at our 08 UTC issue but not a
  6–14 day predictor. Future data collection should preserve true
  publication timestamps and revisions. No future realized capacities
  are introduced into the test.

## Reproduce

Requirements: existing project Python environment plus openpyxl and
pdftotext (Poppler). Research only. Respect the source terms, rate limits
and private storage.

```sh
python collect_nordic_market.py --end '2026-12-27T08:00:00Z'
python collect_nordic_weather.py --end '2026-12-27'
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 python train_nordic_challenger.py --as-of '2026-12-27T08:00:00Z'
python -m unittest discover -s tests
```

Caches go to ignored `experiments/nordic_private/` and
`nordic_weather_cache/`. Only aggregate test scores are saved in
`evaluation/nordic_market_experiment.json`.

## Model comparison

Same existing absolute-loss hist-gradient-boosting architecture, exact
weather vintages for validation/test, matched origin/target rows across
all variants. Compare Finnish weather baseline, Nordic weather only,
Norway + Sweden hydro, Sweden nuclear notices, and all together.
Predeclared validation gate: >=3% reduction in MAE, no increase in RMSE.
The same criterion is required on the test period; archival tests already
used in previous experiments are exploratory, not untouched
prospective validation. No automatic promotion.

## Results (27 December 2026)

MAE in snt/kWh including VAT, same matched timestamps:

| Added input | 1–5 days hourly | 6–14 days daily |
|---|---:|---:|
| Finnish-weather reference | 5.380 | 6.130 |
| Nordic weather | 4.912 | 6.125 |
| Hydro | 5.423 | 6.128 |
| Swedish nuclear | 5.234 | 6.295 |
| All | 4.928 | 6.106 |

The combined market variant passes the historical gate against the Finnish
weather reference on the short horizon, but rights and vintage limitations
preclude public UMM/hydro outputs. The **weather-only** variant also passes
the validation and test gates against the identical Finnish-weather
architecture. On the 47 comparable archived V2 target days, its MAE is
4.966 vs V2 5.254 (5.48% lower), but RMSE is 8.637 vs 8.313 (higher).
Consequently there is no production promotion. The 6–14 day variants fail
the validation gate and are not deployed.

## Prospective shadow (weather only)

`train_nordic_weather_shadow.py` reproduces the weather-only architecture,
retrains daily using settled prices, and writes a separate experimental
forecast for days 1–5. It requires no UMM or hydrology data. The historical
weather comparison is not prospective evidence; the independent daily
snapshot evaluator compares equal issue date, target and lead, rejecting
predictions after the conservative prepublication cutoff. At least 28
paired issue dates, 30 distinct target dates, 20 origins per lead, >=3%
aggregate MAE gain, no RMSE deterioration and no lead >5% worse are
required before a review. The workflow never promotes a model.

The derived GFS weather bootstrap under `history/nordic_weather_bootstrap/`
is CC BY 4.0 with attribution. Private market data remain ignored.
The original production V2, extended and Finnish-only weather forecasts
and the dashboard are unchanged. The experimental forecast is available at
`docs/forecast-nordic-weather-shadow.json`, with prospective metrics in
`docs/forecast-nordic-weather-shadow-evaluation.json`.

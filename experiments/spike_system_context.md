# System context and classified restrictions (2026-12-27)

Private research, no change to production V2, dashboard, ensemble shadow, or
scheduled collection. See `spike_research.md`, `market_outages.md`, and
`nordic_market.md` for prior work and source restrictions.

## Experiment

- Preserve the latest UMM revision as of 08:00 UTC issue day. Compute reported
  unavailable MW separately for notice type codes 1, 2, unknown and reports
  first observed in the preceding 24 hours. Internal aggregate reason-code
  checks suggest 1 = unplanned, 2 = planned, but the official API enum could
  not be independently accessed; retain the neutral numeric labels pending
  confirmation. A late report is distinct from an unplanned event. Each
  subgroup is deduplicated separately; groups can overlap and are **not
  additive**. Cancellation or category change replaces the former revision.
  A missing initial version can make first observation later than first real
  publication. Never use any post-cutoff revision.
- Norway and northern Norwegian reservoir anomalies plus Swedish national
  reservoir level using the prior conservative weekly publication lag. Full
  original revision archives not established; research only.
- Archived Fingrid [dataset 268](https://data.fingrid.fi/en/datasets/268) wind
  forecast capacity: 30-day observation lag, no forward interpolation or
  future values, 21-day maximum additional fallback. Multiply the lagged
  capacity by GFS wind proxy; it is not an operational MW forecast. Fingrid
  explicitly notes that capacity may be retroactively revised, so the lag
  cannot prove an original issue-time vintage. Source Fingrid, CC BY 4.0.
- Same exact GFS forecast pairs, classifier, date splits and earlier-validation
  threshold/gate as prior spike study. 7,935 test forecast-hour pairs, 945
  high-price events, 69 actual target days, threshold >=20 snt/kWh incl VAT.
  Different leads may predict the same physical time. The test dates have
  already been inspected for prior variants, so not an independent holdout.

| Model | True positives | False positives | Recall | Precision | AP | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Weather | 260 | 237 | 27.5% | 52.3% | .46149 | .095533 |
| Total regional outage MW | 260 | 147 | 27.5% | 63.9% | .50673 | .091727 |
| Classified + recent notices | 291 | 234 | 30.8% | 55.4% | .47632 | .093557 |
| Hydro + lagged capacity | 210 | 114 | 22.2% | 64.8% | .45615 | .101249 |
| All context | 277 | 146 | 29.3% | 65.5% | .49228 | .101399 |

Earlier validation selects classified outages; the historical gate also passes
(3.21% AP improvement, better Brier, F1 and precision vs weather). It still
misses 654 out of 945 high-price forecasts, so operational alerts are premature.
The all-context candidate cuts false positives but Brier worsens and earlier
validation gate fails. No promotion; prospective validation and data rights
needed. Model scores are not calibrated probabilities.

## Real forecasted flow-based bounds — next prospective input

Nordic RCC [announced the first M-1/W-1 publications on 26/27 Nov 2026](https://nordic-rcc.net/nordic-rcc-and-tsos-publish-first-forecasted-flow-based-domains-through-nucs-27-november-2026/).
The new series is too short for the historic backtest. The [NUCS handbook v0.4](https://nordic-rcc.net/wp-content/uploads/2026/11/Publication-Handbook-NUCSv04.pdf)
sections 4.5.1.1 and 5.3 describe IG-184 `A78`, W-1 `A31`, M-1 `A32`,
available import/export net-position bounds (signed MW), and variable block
curves. These are indicative scenario bounds, not actual market capacity or a
bilateral interconnector limit. No actual historical market result is used as
an input.

`collect_nucs_forecast.py` is a private collector/importer and as-of selection
helper. It records actual local receipt timestamp, hash, horizon and raw file
in ignored `experiments/market_private/nucs_forecast/`. It validates process,
status, both FI directions, units, interval grid, overlaps, and future-created
files. W-1 takes precedence for covered target hours, otherwise M-1; no
invention of missing values or backdating of late downloads. It has only been
run on synthetic data; real response format and authorization must still be
verified. Do not collect automatically in the public CI until data rights and
private retention are resolved. Neither token nor raw documents may be stored
in the public repo.

[NUCS API documentation](https://www.nucs.net/nucs/web-api-docs/) requires an
eligible account and API security token. No token was available during this
experiment. Obtain a token via My Profile if account permissions allow and
set it in a private environment variable `NUCS_API_TOKEN` (never paste in chat
or repository), or download the official W-1/M-1 export from the official NUCS
forecast tabs and import locally. CLI examples:

```sh
python collect_nucs_forecast.py --horizon week --import-file /path/to/official-week-forecast.zip
# With authorized token in private environment only:
python collect_nucs_forecast.py --horizon week --start 2026-12-28T00:00Z --end 2027-01-04T00:00Z
```

Import only the official forecasted-domain export, not individual outage XMLs
sharing the same document type. Use actual receipt time for all prospective
forecasts even when historical XML creation date is earlier. Gather sufficient
consecutive weekly/monthly publications before estimating any performance gain.

## Reproduction

Use existing private weather, UMM, hydro and capacity caches (the existing
Fingrid capacity artifact contains archived forecast capacity values).

```sh
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 python spike_system_context.py --as-of '2026-12-27T08:00:00Z'
python -m unittest discover -s tests
```

37 local software tests pass, including synthetic revision/cancellation,
capacity lag, receipt cutoff, horizon priority and missing data cases. Publish
only code and aggregate experiment metrics; no raw messages, net-position
bounds, private trained binaries or forecasts.

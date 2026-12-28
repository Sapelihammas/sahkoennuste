# Regional wind forecast and price-tail experiment (28 December 2026)

Research only. No dashboard production switch, no restricted outage data or
trained UMM-dependent model published. Freeze the same December 27 08 UTC
historical evaluation as the prior price corrections.

## Data and method

Collect 267 original 00 UTC GFS runs (April 4–December 27, omit unavailable
June 11) for 11 representative wind-generation regions. Use past fixed-offset
GFS predictions of 2024–2026 as train-only data, with an extra day conservative
availability buffer. All 124,690 historical price model rows matched weather
(including 265 settled exact forecast origins). Bundle 281 weather cache files
into 23 checked archives under `history/regional_wind_bootstrap` to avoid
recollecting. Weather forecast data: Open-Meteo / NOAA GFS CC BY 4.0; see archive
README. Only weather-source archives are publicly included, not private
municipal proxy data, measurements or restricted market records. Regional
weights are previous-year shares from the existing project capacity artifact;
capacity is lagged 30 days, and both are retrospective proxies with unverified
original vintages. Representative grid points are not individual turbines.

Test installed-capacity-normalized wind MW predictions, approximate nonlinear
power curves with 10/12/14 m/s rated assumptions and smooth storm taper,
capacity-weighted region aggregates, spatial wind speed inputs, and a
cold/humid exposure proxy. The last feature is NOT measured turbine icing.
Train models with quarterly earlier-only refits; normalize output to lagged
capacity with 10% allowance for fleet growth, which is not a physical limit.
Low-wind variant emphasizes earlier outcomes at <=20% lagged capacity by 1.75x.
The blend combines the matched old forecast and spatial variant equally. All
engineering choices are hypotheses, selected only using earlier validation.
Test model criteria: overall MW MAE reduction >=3%, no RMSE increase, low-wind
and each lead MAE not >5% worse than both original and matched control. Compare
full exact rows with both observed wind and load; 6,780 validation and 7,927 test
forecast pairs (multiple leads may predict same hour).

## MW prediction results (test)

| Model | Overall MAE MW | Low-wind MAE MW | Net-demand MAE MW |
|---|---:|---:|---:|
| Original | 1280.22 | 1291.72 | 913.73 |
| Capacity normalization | 1205.29 | 1311.59 | 987.93 |
| Regional aggregate power curve | 1204.52 | 1285.99 | 994.58 |
| Aggregate + regional wind speeds | 1285.14 | 1228.97 | 962.01 |
| Low-wind weighted spatial model | 1324.71 | 1150.97 | 1042.41 |
| 50/50 blend | 1267.26 | 1252.88 | 911.05 |

Earlier validation selected regional aggregate; overall validation 887.98
versus 995.79. It passes both MW historical gates. Test overall wind MAE falls
5.91%, 1-day MAE 913 -> 751 MW, 2-day 1049 -> 926, 3-day 1297 -> 1202,
4-day 1474 -> 1424, 5-day 1698 -> 1756. Low-wind error nearly unchanged;
net-demand error actually rises, so use price-tail validation too. Weighted
low-wind model reduces low-wind MAE 10.9% but worsens total MAE; rejected.
No claim of causal effect or prospective superiority from repeatedly inspected
historical test.

## Price forecast impact

Same 5,295 matched forecast pairs, 47 target days, 730 actual >=20 snt/kWh
pairs (146 unique hours). Reproduce previous shape-price model exactly and
freeze previous ensemble. Apply same existing correction grid chosen from
5,150 earlier validation pairs. Feed only validation-selected regional MW
forecast into same price model; no test-based configuration selection.

| Model | All MAE snt/kWh | >=20 MAE | <20 MAE |
|---|---:|---:|---:|
| Frozen ensemble | 4.91774 | 17.95062 | 2.83363 |
| Previous classified outage correction | 4.78732 | 16.89703 | 2.85083 |
| Prior net-demand shape correction | 4.79247 | 16.95867 | 2.84695 |
| Regional aggregate net-demand correction | 4.72992 | 16.62054 | 2.82846 |

New model improves historical price MAE by 1.2% vs previous classified
correction and 1.3% vs matched shape control; spike MAE improves only 1.6%
and 2.0% respectively. Earlier validation MAE 3.20407 vs 3.22486 and 3.22887;
existing promotion gate (>=1% overall and >=5% spike MAE, no RMSE worsening,
ordinary MAE <=105%) fails. Thus no automatic switching. Risk recall 43.42%
vs matched 43.15%, precision 57.12% vs 63.77%; more false alerts, no alerts
for 50+ events (two physical 50+ hours). Research only.

## Genuine operator forecasts: ongoing comparison

Use existing recorded 72h Fingrid snapshots (not backfilled). Same 08 UTC
issue cutoff, complete quarters; only 7 settled dates/294 matched pairs in
this short test. Fingrid MAE 682 MW vs prior 965 and regional aggregate 1106;
operator forecast promising in the short term, too few independent days to
conclude generally. Separate daily aggregate evaluation added with true
receipt-time checks and 120-day rolling window. First GitHub Actions run
52299831311 succeeded; 407 settled pairs, 9 origins, still collecting. Track
by lead and low-wind bias; never extrapolate missing day-3 hours or promote
without adequate new data. No changes to the price forecast dashboard.

Next research: compare operator forecast to own MW forecast prospectively
for leads 1–2 and evaluate a lead-dependent blend only using prior vintages;
compare other weather model forecasts for longer horizon. Improve uncertainty
in low production conditions rather than treating point estimates as exact.

```sh
python collect_regional_wind_weather.py --end 2026-12-27
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 python regional_wind_research.py --as-of '2026-12-27T08:00:00Z' --prepare-base
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 python regional_wind_research.py --as-of '2026-12-27T08:00:00Z'
python -m unittest discover -s tests
```

60 local tests passed; the new raw-weather bootstrap was independently restored
and all 281 cached files matched byte-for-byte. Restricted source rights and
historical measurement vintages remain unverified. Only weather archives,
code, tests and aggregate metrics are committed; no production impact.

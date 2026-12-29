# Swedish electricity surplus research — methodology only (not deployed)

Source: eSett Open Data https://opendata.esett.com/ (public API:
https://api.opendata.esett.com/openapi?format=json, terms:
https://opendata.esett.com/terms). This project derives estimates from the
settlement aggregates; neither eSett nor Svenska kraftnät endorses them.
Our private research does not establish a right to redistribute eSett
historical or derived data commercially. Do not copy the private cache,
individual predictions, fitted models, or research metrics to GitHub,
GitHub Pages, or a public CI artifact. Check applicable source rights
before production use.

## Source and model pipeline

- Hourly production volumes per type (EXP16/Aggregate) and consumption
  (EXP15/Aggregate). Group SE1+SE2 and SE3+SE4 separately, request
  resolution=hour and validate UTC intervals, group identity, uniqueness,
  and sums. A one-hour MWh aggregate is numerically the mean MW.
- Set consumption = negative reported settlement total, wind = onshore +
  offshore, nonwind = total production less wind. Surplus = production
  minus consumption; **not** export availability or physical spare
  capacity. Actual trade, network constraints and the price-dependent
  response of dispatchable generators are not included.
- Use only existing historical Nordic GFS weather forecasts and calendar
  data plus delayed load/nonwind means and wind p95 capacity proxy. Original
  Finnish model has the same weather features already; added value must
  come from learning the Swedish MW relationships. GFS via Open-Meteo,
  CC BY 4.0, free hosted API non-commercial only.
- Fit six regional point heads quarterly on target dates ending strictly
  before the first day of the quarter minus 21 calendar days. Lagged
  measurements end before the origin minus 21 days. eSett final settlement
  occurs 13 days after delivery, but archived values may contain later
  corrections (no historical vintage archive).
  https://www.esett.com/handbook/
- Independent actual-hour data is for training/diagnostic labels only.
  Compare Finnish historical forecasts on **identical** frozen earlier
  validation/test pairs, price correction rule fixed as previously selected,
  spike-risk alert budget matched on the earlier validation only. A
  next-day-only classifier is a separate secondary diagnostic, not chosen
  after the test. Previously inspected test period, no automatic promotion.
- Secondary direct surplus model forecasts combined production-minus-load
  directly and compares it with the sum of component estimates and a
  delayed 28-day mean. This was an exploratory diagnostic, not an
  independently pre-registered production candidate.

## Local reproducibility

Install the same Python environment as previous forecast research. The
private Finnish market-input archives, base cache and regional OOF/control
must be present, as must the previously collected weather forecasts.
The cached control was originally prepared by jao_capacity_research.py
without any JAO data. It contains no JAO capacity values. Use the existing
regional control or regenerate with its --prepare-only mode.

    python collect_esett_sweden.py --start 2024-01-01T00:00:00Z --stop 2026-12-27T00:00:00Z
    OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 python swedish_surplus_research.py
    OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 python swedish_surplus_direct.py
    python -m unittest discover -s tests

No automatic API calls are scheduled. Private eSett artifacts are stored
under experiments/esett_private/ (ignored by Git). Swedish data are only
1–5 day model inputs here. Estonia needs a dedicated local weather archive
and verified publication timing; do not treat schedule revisions as
historical forecast inputs. The W-1/M-1 NUCS scenario archive is too new
for a substantial out-of-sample historical test; store original prospective
vintages only if access and usage terms are resolved.

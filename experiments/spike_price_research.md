# Price-tail correction and 20/50 snt risk heads (2026-12-27)

Research only. The V2 dashboard and production forecasts are unchanged. The
private outage model cannot be used for publicly distributed forecasts until
source rights are confirmed. A separate weather-only prospective research
shadow is provided; it does not send alerts or modify the ensemble baseline.

## Method

Reproduce the 4.918 snt/kWh VAT-inclusive fixed horizon ensemble on matched
archived V2 and exact GFS predictions (5,295 pairs, 47 target days, 730 >=20
pairs; several leads predict the same hour). V2 archive is not an identical
issue-time replay. Same chronological split as earlier experiments; test
already inspected. Fit two separate hist-gradient-boosting risk scores for
actual hourly prices >=20 and >=50; clip the 50 score to the 20 score so the
nested thresholds cannot cross. Scores are not calibrated probabilities. Fit
an absolute-loss conditional median regressor to historical >=20 prices and
an additional regressor weighting those prices 3x. Use only inputs available
at the issue; outage class/recent event features are generated as-of 08 UTC.

Test fixed grid of 18 upward-only correction rules (tail-risk-scaled or
weighted regressor; cutoff .10/.20/.30; gain .25/.50/1), with a maximum
increment of 25 snt/kWh. These are engineering hypotheses, not user-specified
thresholds. Select using earlier validation only. The gate requires >=1%
overall MAE reduction, >=5% spike MAE reduction, no RMSE increase, and at most
5% normal-hour MAE increase on validation and historical test. If none pass,
record best validation MAE hypothesis for research only, not promotion.

## Results

Matched test MAE (snt/kWh VAT incl):

| Model | Overall | >=20 | <20 | RMSE |
|---|---:|---:|---:|---:|
| Fixed ensemble | 4.91774 | 17.95062 | 2.83363 | 8.1674 |
| Weather-only correction | 4.81761 | 17.11119 | 2.85172 | 7.9457 |
| Classified-outage correction | 4.78732 | 16.89703 | 2.85083 | 7.8762 |

Earlier validation selected classified-outage conditional tail correction
at score cutoff .10 and strength 1.0; earlier validation MAE 3.22486 vs
3.27966 baseline and test passes the gate. Price-error gains are modest, not
near the hypothetical halving of spike error. Normal-hour MAE increases
~0.61%. Weather-only rule cutoff .20 and strength 1.0 missed the historical
gate (validation MAE gain just under 1%, slightly worse validation RMSE; test
spike MAE improvement <5%) but is retained as a distinct prospective research
hypothesis. Neither is promoted.

The 50+ head produced zero alerts at the validation-selected operating point
on the later matched test (only 10 positive pairs, 2 unique hours, 1 day).
Full exact GFS test has the same two positive physical hours. No conclusion
about real-world 50+ alert performance; insufficient event days and low
observed recall. Earlier fixed-offset data have few additional episodes and
are not identical forecast vintages. Need more independent winters/events
before use. Keep 50+ scores only for research, not a notification.

## Prospective shadow

The existing Nordic weather shadow workflow publishes a separate weather-only
spike price shadow after its ensemble step succeeds. Only GFS/price input;
no private outage arguments, source data, derived outage prices or trained
restricted models in public output. First output regenerated against the
latest exact committed same-day ensemble on 27 Dec, 120 hours, 96 which
meet pre-publication cutoff, no corrections activated that day. Store first
immutable issue snapshot and score only completed actual dates before whose
conservative auction cutoff **all** components and the correction were
available. Retain up to 120 days in evaluation; require >=28 issues, >=30
settled target days, >=10 distinct spike days, each lead >=20 origins,
previous gates and per-lead MAE within 5% of baseline. Review only, not
automatic switching. A 50+ risk score is not a calibrated probability or
alert. Separate file `docs/forecast-spike-price-shadow.json` is not wired into
existing dashboard; `docs/forecast-spike-price-shadow-evaluation.json` is
aggregate status.

```sh
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 python spike_price_research.py --as-of '2026-12-27T08:00:00Z'
python -m unittest discover -s tests
# Current origin and ensemble shadow must match; weather-only:
python publish_spike_price_shadow.py
```

46 local tests pass, including correction bounds, validation gate, DST,
receipt timing, risk ordering, incomplete grid and insufficient sample.
All UMM-dependent outputs are aggregate metrics only. See earlier research
notes for data-rights and provisional UMM classification limitations.

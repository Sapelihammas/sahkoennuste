# Market interruption research (2026-12-27)

Private historical experiment, not a production dependency. Existing V2,
the weather challenger, Pages and scheduled workflows are unchanged.

## Reproduce locally

1. Read the [Nord Pool UMM terms](https://www.nordpoolgroup.com/49aff4/globalassets/download-center/remit/remit-umm-services-general-terms-19.11.2024.pdf).
   Research/analysis use is allowed subject to the terms; redistribution
   is restricted. Do not commit raw messages, message IDs, intermediate
   features, model binaries trained on this source, or future price forecasts
   based on it. Do not run scheduled collection in public CI. Commercial
   and public application use require separate rights review.
2. With the existing price and GFS weather history locally available:
   ```sh
   python collect_umm_research.py --end '2026-12-27T08:00:00Z'
   OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 python train_market_challenger.py --as-of '2026-12-27T08:00:00Z'
   python -m unittest discover -s tests -p test_market_outage_features.py
   ```
   The collector caches bounded quarterly publication windows under the
   ignored directory `experiments/market_private/`. Only aggregate test
   scores go to `evaluation/umm_market_experiment.json`.

## Method and limitations

- Finland-filtered Nord Pool UMM series, published Jan 2021–Dec 2026.
  Latest revision **as known at 08:00 UTC on the simulated issue date**;
  later revisions and cancellations do not retroactively alter data.
  Some message threads have missing versions; a Finland filter may miss a
  change of region. Unreported or omitted outages are not observable.
- Average unavailable nuclear, wind and other domestic production MW,
  and announced direct cross-border import/export restrictions. Overlapping
  notices use conservative max-per-asset/direction deduplication (quarter
  hour bins, then hourly/daily averages). Generation children are summed
  within a parent and compared with parent-level reports to avoid duplication.
  Missing notices are zero reported MW, not guaranteed unrestricted assets.
- Cross-border UMM restrictions are not actual forecasted flow-based
  market capacity. Do not use finalized future day-ahead capacity or realized
  generation as if known before price publication. ENTSO-E and JAO are
  potential sources for follow-up research with recorded publish times.
- Compare identical weather-model architecture, loss and chronological
  splits with generation features, border features and both. Exact 00 UTC
  weather runs only for validation/test; conservative prior forecasts in
  training. Validation gate: minimum 3% MAE reduction and no RMSE increase.
  Test is exploratory: this period has already been inspected for other
  model designs. Prospective data is needed before promotion.
- V2 archival comparison is on matched target/lead only, not a perfectly
  identical issue-time replay. A regularized direct residual correction is
  also explored if enough archived independent dates exist.

## Result

MAE in snt/kWh, including VAT, on the same October–December test samples:

| Input | Hourly 1–5 days | Daily 6–14 days |
|---|---:|---:|
| Weather baseline | 5.380 | 6.130 |
| + generation outages | 5.208 | 6.184 |
| + border restrictions | 5.250 | 6.235 |
| + both | 5.208 | 6.104 |

No new variant met the earlier validation gate. On 47 overlapping archived
V2 target days, V2 MAE/RMSE 5.254/8.313 vs generation challenger
5.258/9.080. Direct correction also failed the gate. Retain V2 and the
existing shadow weather model; do not activate any UMM-dependent model.
The short horizon test suggests further researching availability in the
regional market, but not choosing a model after seeing test scores.

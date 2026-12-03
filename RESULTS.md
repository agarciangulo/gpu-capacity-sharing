# Results update: full Alibaba run

This note covers what changed since the repo was published (commit `420607c`): the Alibaba weekly trace was downloaded, a data bug was fixed, and every modelling step in `CURSOR_PLAN.md` was run. `artifacts/` and `data/alibaba/` are gitignored, so the numbers below are the only copy of the results in the repo. The raw rows behind the forecast are committed, so the results can be regenerated without the 4.8 GB download; see [Reproduce](#reproduce).

**Status against the plan**

| Plan step | Status |
| --- | --- |
| 1. Download `instance_week_5min`, run `proposal --input` | Done |
| 2. Record forecast and policy metrics | Done (below) |
| 3. Rerun at the 30 ms primary target and a second buffer | Done (20-point buffer) |
| 4. Write the report | **Not started**, see [Next steps](#next-steps) |

## 1. Data

- Source: `instance_week_5min` from [cluster-trace-v2026-maas](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2026-maas). 4.8 GB zip, 21 Parquet files, **140,906,827 rows**, one week (168 h) of 5-minute readings.
- The forecast uses 20 one-GPU instances, picked by the number of usable rows in the training period. Together they come from 12 clusters, and 18 of them still run in the test period.
- Their raw rows (39,772) are committed as `data/alibaba_selected20/instance_week_5min_selected20.parquet`, with provenance and checksums in the same folder. The full trace is not kept in the repo.
- Forecast audit for the selected series:
  - 747 invalid rows removed
  - 0 duplicates and 0 gaps
  - 280 rows without a full look-back or label removed
  - 114 labels purged because they crossed a split boundary
- Chronological split, 60/20/20 by time: train 23,920 rows, validation 7,511, test 7,200.

## 2. Bug fixed: placeholder rows excluded almost every long-running instance

The first `proposal --input` run failed with `Counts: {'train': 7451, 'validation': 660, 'test': 0}`. No instance reached the test period.

**Cause.** About 5.3M rows (3.8% of the trace) are empty placeholders. They repeat a real row's timestamp, every metric is null, and `samples = 1`. `_select_training_series` counted the null `gpu_count` in those rows as an allocation change. Almost every instance that runs all week has at least one placeholder, so all of them were dropped. Only short-lived instances were left, and they all end before the test period.

**Fix** (`src/gpu_capacity_sharing/forecasts.py`, `_select_training_series`). Only a *reported* `gpu_count` other than 1 now counts as an allocation change. The placeholder rows are still removed as invalid observations, as before.

```python
frame["invalid_allocation"] = (
    frame["gpu_count"].notna()
    & ~frame["gpu_count"].between(1 - GPU_TOLERANCE, 1 + GPU_TOLERANCE)
).astype(int)
```

**Tests** (`tests/test_forecasts.py`), two new:

- A null placeholder row does not exclude a series. It is removed as one invalid row and leaves no gap or duplicate.
- A real allocation change (`gpu_count = 2`) still excludes the series.

All 38 tests pass.

After the fix, 14,744 instances span the whole week with at most one GPU, and 10,920 of them have no real allocation change.

## 3. Forecast model

**Model.** Quantile gradient boosting: scikit-learn `HistGradientBoostingRegressor`, `loss="quantile"`, `quantile=0.95`.

- Settings are fixed, with no tuning: learning rate 0.08, 150 iterations, 15 leaves, at least 20 samples per leaf.
- **Target:** the highest of the next three 5-minute SM-utilization readings, i.e. the 15-minute peak.
- **13 features:**
  - the latest reading and 3 lags
  - the 3- and 12-step means, the 12-step standard deviation, and the trailing max
  - the latest GPU memory and its 3-step mean
  - the sample count
  - time of day, as sine and cosine
- **Baselines:** the latest reading, and the trailing maximum.

**How to judge it.** The model aims for an upper estimate: the real peak should come in under it 95% of the time. So the main measures are:

- **Calibration:** how often the real peak goes above the forecast. The target is 5%.
- **Pinball loss:** the standard error measure for this kind of forecast. A miss on the low side costs 19 times more than one on the high side. Lower is better.
- **Headroom:** how much of the GPU the forecast says is free.

Ordinary R² and AUC don't fit a model built this way (see the notes under the table).

**Test results** (7,200 forecasts in the last 20% of the week):

| Method | Pinball loss | Real peak above forecast | Mean miss (pts) | Max miss (pts) | Mean headroom |
| --- | --- | --- | --- | --- | --- |
| **Quantile model** | **0.301** | **3.1%** | **0.10** | **47.5** | 73.5% |
| Trailing max | 0.517 | 23.5% | 0.43 | 72.7 | 75.7% |
| Latest reading | 1.093 | 52.3% | 1.14 | 72.7 | 78.3% |

On validation the model's exceedance rate is 5.1%, and its pinball loss is 0.335.

Extra measures. These were computed once from `forecast_predictions.csv`; the pipeline does not write them yet.

| | Validation | Test |
| --- | --- | --- |
| Quantile pseudo-R², 1 − pinball / pinball of a constant | 0.87 | 0.88 |
| Pinball loss reduction vs latest reading | 74% | 72% |
| Pinball loss reduction vs trailing max | 48% | 42% |
| Ordinary R², model / latest reading | 0.86 / 0.94 | 0.84 / 0.95 |
| AUC for "peak > 30%" (share of intervals where it happens) | 0.982 (36%) | 0.972 (38%) |
| AUC for "peak > 50%" (share of intervals where it happens) | 0.990 (15%) | 0.985 (16%) |

Notes on these measures:

- **Pseudo-R².** This is the R²-style score for a quantile model. The constant it compares against is the split's own 95th percentile, which flatters the constant, so 0.88 is a conservative figure.
- **Ordinary R².** It ranks the latest reading above the model. That is because it rewards being right on average. The latest reading is right on average, but it falls below the real peak 52% of the time. Report ordinary R² only to explain why it isn't used.
- **AUC.** These AUCs score the forecast as a warning for a yes/no event. That's a derived check; the model was not trained for it.
- **Per instance.** On the test split, coverage per instance runs from 90.7% to 100% (median 97.3%). No single GPU is badly underestimated.

## 4. Latency screen (iGniter, VGG-19 + SSD, batch 3)

| VGG-19 (primary) share | VGG-19 latency | SSD (secondary) share | SSD latency | Primary ≤ 20 ms | Secondary ≤ 25 ms |
| --- | --- | --- | --- | --- | --- |
| 20% | 28.0 ms | 80% | 13.2 ms | No | Yes |
| 40% | 14.6 ms | 60% | 15.6 ms | Yes | Yes |
| 60% | 10.2 ms | 40% | 22.9 ms | Yes | Yes |
| 80% | 7.9 ms | 20% | 40.6 ms | Yes | **No** |

At the 20 ms target, the provider can give the secondary workload up to 60% of the GPU. Giving it only 20% protects VGG-19, but then SSD misses its own 25 ms target.

## 5. Policy comparison

**Setup.**

- 2,412 non-overlapping 15-minute decisions on the test split, across 18 instances.
- Bridge rule: a share is allowed when forecast peak + buffer ≤ the share kept by the primary. Comparing utilization percent with an MPS share percent is a scenario assumption, not a measured fact.
- Dollar amounts are scenario assumptions: $1 per delivered GPU-hour, and $0.05 per allocated GPU-hour.

**Main run: 20 ms primary target, 10-point buffer.**

| Policy | Offered GPU-hours | Secondary requests served | Secondary target missed | Throttling events | Planned reductions | Scenario contribution |
| --- | --- | --- | --- | --- | --- | --- |
| Exclusive | 0 | 0 | 0 | 0 | 0 | $0 |
| Fixed 20% share | 113.1 | 150.4M | 2,261 (every shared interval) | 0 | 6 | $107 |
| **Forecast share** | **276.2** | **323.3M** | **339** | **4** | 47 | **$262** |

How often the forecast policy chose each secondary share:

| Secondary share | Decisions |
| --- | --- |
| 0% | 142 |
| 20% | 339 |
| 40% | 609 |
| 60% | 1,322 |

Every secondary miss comes from the 20% share, where SSD runs at 40.6 ms.

**Sensitivity runs.** Both reuse the same forecasts; nothing was tuned on the test split.

| Forecast-share run | Offered GPU-hours | Secondary misses | Throttling events | Contribution |
| --- | --- | --- | --- | --- |
| Main (20 ms, 10-pt buffer) | 276.2 | 339 | 4 | $262 |
| 30 ms primary target | 323.3 | 339 | 4 | $307 |
| 20-point buffer | 247.7 | 612 | 2 | $235 |

- **30 ms target.** At 30 ms the 20% VGG-19 share passes, so an 80% secondary share becomes available (chosen 942 times). Offered capacity rises 17% and nothing else changes. Fixed sharing doesn't change in either sensitivity run.
- **20-point buffer.** Throttling halves, but secondary misses nearly double. A bigger buffer pushes more decisions down to the 20% share, and that share misses the SSD target.

**Idle vs active instances.** This was a one-off analysis. "Idle" means a median 15-minute peak below 5%; 7 of the 18 instances are idle.

| Instances | Policy | Offered GPU-hours | Secondary misses | Throttling events |
| --- | --- | --- | --- | --- |
| Active (11) | Forecast share | 142.8 | 296 | 2 |
| Active (11) | Fixed 20% share | 66.2 | 1,323 | 0 |
| Idle (7) | Forecast share | 133.4 | 43 | 2 |

About half of the forecast policy's capacity comes from idle instances, which any sensible rule could share. On the active instances alone, the forecast policy still offers 2.2× the capacity of the fixed rule, with 78% fewer secondary misses.

## 6. Findings

1. **The forecast is well calibrated.** The real peak went above it 3.1% of the time against a 5% goal (5.1% on validation), and every instance stayed at or above 90.7% coverage. It cuts pinball loss by 42% against the best simple rule, and its quantile pseudo-R² is 0.88.
2. **The share size matters as much as the decision to share.** The fixed 20% share never hurts the primary, but it misses the secondary's latency target every time it is used. Under the 20 ms target, the useful secondary shares are 40% and 60%.
3. **The forecast policy offers more capacity at a small throttling cost.** It offers 2.4× the GPU-hours of the fixed rule, with 85% fewer secondary misses. In exchange it throttles 4 times in 2,412 decisions.
4. **Zero primary latency violations is true by design, not a finding.** Both sharing policies only use shares that pass the iGniter latency screen.
5. **A bigger buffer trades throttling for secondary misses.** It doesn't simply make things safer.

**Limits to state in the report:**

- 5-minute averages hide shorter spikes.
- The Alibaba instances are not VGG-19 or SSD, and the iGniter GPUs are not the Alibaba fleet.
- Utilization percent and an MPS share percent come from different systems. The bridge rule between them is an assumption.
- The dollar amounts are scenario assumptions, not revenue.
- The forecast uses 20 instances out of the ~11k eligible ones.

## Next steps

1. **Write the report** (plan step 4), following the report map in `CURSOR_PLAN.md`: Problem, Data, Quality, Model, Decision, Conclusion.
   - Keep the forecast (section 3), the latency table (section 4) and the policy scenario (section 5) in separate sections.
   - State the bridge rule in the Decision section.
   - Quality section: the placeholder-row issue (section 2), the iGniter workbook header named `SLO`, and the fact that no latencies were imputed.
   - Conclusion: a latency measurement on the same hardware is the next experiment.
2. *(Optional)* Have the pipeline write the pseudo-R², the loss reductions and per-instance coverage to `forecast_metrics.csv`, so the report doesn't rely on one-off numbers.
3. *(Optional)* Add the idle/active split to the policy outputs.
4. *(Optional)* Train on more than 20 instances to check that the results hold across the ~11k eligible series.

## Reproduce

No download is needed. `data/alibaba_selected20/instance_week_5min_selected20.parquet` (1 MB, committed) holds every raw row for the 20 selected series, placeholder rows included. Running the commands below on it reproduces `forecast_predictions.csv`, `forecast_metrics.csv`, and the `policy_metrics.csv` and `policy_decisions.csv` of all three runs byte for byte. The time bounds match the full trace, so the split boundaries are unchanged. Only two audit fields differ: the input path, and `input_rows_scanned_for_bounds` (39,772 instead of 140,906,827).

```bash
# from the repo root, after pip install -e .
python -m gpu_capacity_sharing proposal --input data/alibaba_selected20/instance_week_5min_selected20.parquet
P=artifacts/proposal/forecast/forecast_predictions.csv
python -m gpu_capacity_sharing simulate --predictions $P --primary-slo-ms 30 --output-dir artifacts/proposal_slo_30
python -m gpu_capacity_sharing simulate --predictions $P --buffer 20 --output-dir artifacts/proposal_buffer_20
python -m unittest discover -s tests -v
```

**When the full trace is needed.** You need the full trace to select different or more instances (next step 4) or to recount full-trace figures like the placeholder-row share. The download link, zip size, and SHA-256 are in `data/alibaba_selected20/provenance.json`. Unzip it to `data/alibaba/instance_week_5min` (gitignored) and pass that directory to `--input`. The bug fix in `forecasts.py` is required. Without it, `proposal --input` fails on the real trace. The scan covers all 141M rows and takes several minutes. If the 4.8 GB download drops, `curl -C -` resumes it.

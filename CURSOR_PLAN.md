# Project plan

## Objective

Decide when a provider can sell a concurrent GPU share, and which tested share keeps the primary workload inside a latency target. Use the Alibaba weekly trace for the headroom forecast and the iGniter VGG-19/SSD measurements for the latency screen. Compare exclusive allocation, a fixed utilization threshold, and a forecast-based share.

The KACE throughput model is a separate starter. Do not feed it into this decision.

## What is already built

- `forecast` reads the Alibaba `instance_week_5min` schema, holds out later time, and compares a quantile model with the latest observation and the trailing maximum.
- `igniter` checks the four published allocations. At the 20 ms VGG-19 target, the 20 percent primary share is rejected and 40, 60, and 80 percent remain.
- `simulate` scores the three policies on non-overlapping 15-minute horizons. Latency misses come from iGniter. Throttling comes from the later Alibaba peak under an explicit utilization-to-share rule.
- `proposal` runs the latency audit and, with `--input` or `--predictions`, the forecast and the policy comparison.

## Remaining work

1. Download `instance_week_5min` into `data\alibaba\instance_week_5min` and run `proposal --input`.
2. Read `forecast_metrics.csv` and `policy_metrics.csv`. Record exceedance, headroom, offered capacity, served requests, secondary-target misses, and throttling.
3. Rerun the simulation at the 30 ms primary target and at a second buffer, in separate output directories.
4. Write the report from those two results. Keep the forecast, the latency table, and the scenario policy in separate sections, and state the bridge rule in the decision section.

## Report map

- Problem: sell concurrent capacity on a GPU that is already serving a primary client, while that client keeps a latency target.
- Data: Alibaba weekly schema and row counts from the forecast audit; iGniter's four allocations, features, and why a measured pair fits the share decision.
- Quality: missing windows and allocation changes in the forecast audit; the VGG workbook header named `SLO`; no imputed latencies.
- Model: quantile regression versus the two baselines, with chronological test results.
- Decision: the three policies, the latency screen, and whether the offered shares make sense given throttling and the secondary-target misses.
- Conclusion: what a provider can take from the scenario, and that a same-hardware latency measurement is the next experiment.

## Guardrails

- Do not describe unused SM utilization as an MPS share except inside the named scenario rule.
- Do not describe a throughput floor as a latency target.
- Do not tune the buffer or the threshold on the test split.
- Keep scenario dollars labeled as assumptions.

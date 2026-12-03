# Forecasting spare GPU capacity

A compute provider already has a client workload running on a GPU. This project asks when that provider can sell a concurrent share to a second workload, and which tested share keeps the primary workload inside a latency target.

The study has two public sources, and they stay separate until a stated scenario rule joins them.

1. The Alibaba Model-as-a-Service weekly trace supplies the demand forecast. For selected one-GPU-equivalent instances, a quantile model predicts the highest of the next three five-minute SM-utilization readings. That is a 15-minute peak of five-minute averages. It is compared with the latest reading and the trailing maximum. Training uses earlier time and testing uses later time.
2. The iGniter Figure 11 workbook supplies the sharing evidence. VGG-19 and SSD run together at batch size 3, with VGG-19 given 20, 40, 60, or 80 percent of the GPU and SSD given the remainder. The decision uses the observed latency at those four allocations. The default primary target is 20 ms, and the reported secondary target is 25 ms, from Table III App1 of the iGniter paper.

The provider then compares three policies on the held-out forecast intervals:

- **Exclusive.** The primary keeps the GPU.
- **Fixed sharing.** Offer a predetermined 20 percent secondary share when the latest SM utilization is below 60 percent, and only if that allocation meets the VGG-19 latency target.
- **Forecast sharing.** Offer the largest tested secondary share whose observed VGG-19 latency meets the target and whose complementary primary share is at least the forecast peak plus a 10-point buffer.

Utilization percent and an MPS percent come from different systems. Comparing them is a scenario rule, not a measured identity. Primary latency violations are counted from the iGniter table. Throttling is counted when the later Alibaba peak exceeds the primary share the rule reserved. Scenario contribution prices delivered secondary GPU-time at $1 per GPU-equivalent hour and charges $0.05 per allocated GPU-equivalent hour. A reduction, or a throttling event, removes 60 seconds of secondary work.

At the 20 ms target, the 20 percent VGG-19 allocation is too slow (about 28 ms). The 40, 60, and 80 percent allocations meet the target. SSD latency at a 20 percent share is about 41 ms, above the 25 ms secondary target, so the fixed 20 percent share can protect VGG-19 and still miss the secondary target.

## Latest results

The full run on the Alibaba weekly trace is written up in [RESULTS.md](RESULTS.md). It covers the forecast evaluation, the policy comparison, both sensitivity runs, and a data fix the trace needed. `artifacts/` is not tracked in git, so that file is where the numbers live. The commands below regenerate them from the committed data.

## Quick start

Python 3.11 or newer:

```powershell
py -3 -m venv .venv
.venv\Scripts\python.exe -m pip install -e .
.venv\Scripts\python.exe -m gpu_capacity_sharing igniter
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

`igniter` needs no download. It writes `artifacts\proposal\sharing_measurements.csv` and `sharing_audit.json`.

The forecast data is in the repo. `data\alibaba_selected20\instance_week_5min_selected20.parquet` (1 MB) holds every raw row for the 20 series the forecast uses. They come from the weekly Alibaba file `instance_week_5min` in the [cluster-trace-v2026-maas](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2026-maas) release. Run:

```powershell
.venv\Scripts\python.exe -m gpu_capacity_sharing proposal --input data\alibaba_selected20\instance_week_5min_selected20.parquet
```

That command audits the latency table, fits the forecast, and scores the three policies on the test split. On this file it reproduces the results in [RESULTS.md](RESULTS.md) exactly.

To pick different or more instances, you need the full trace (about 4.8 GB compressed). Its download link and checksum are in `data\alibaba_selected20\provenance.json`. Put the unzipped directory at `data\alibaba\instance_week_5min` (gitignored) and pass it to `--input`. The six-month daily archive is not required. The scan reads the whole week and can take a while.

A completed forecast file can be reused:

```powershell
.venv\Scripts\python.exe -m gpu_capacity_sharing simulate --predictions artifacts\proposal\forecast\forecast_predictions.csv
```

`python run_demo.py` runs the latency audit. Pass `--input` to include the trace.

## Policy outputs

| File under `artifacts\proposal` | Contents |
| --- | --- |
| `sharing_measurements.csv` | Four published VGG-19/SSD allocations and the implied secondary request rate |
| `sharing_audit.json` | Provenance, column interpretation, and which shares meet the Table III targets |
| `forecast\` | Quantile forecast, the two baselines, and the forecast audit |
| `policy_metrics.csv` | Contribution, offered capacity, served requests, latency misses, and throttling by policy |
| `policy_decisions.csv` | One non-overlapping 15-minute decision per series, with the reason for the share |
| `policy_summary.json` | Scenario settings and the utilization-to-share rule |
| `policy_comparison.png` | Scenario contribution and throttling counts |

Useful sensitivities, each written to its own directory:

```powershell
.venv\Scripts\python.exe -m gpu_capacity_sharing simulate --predictions artifacts\proposal\forecast\forecast_predictions.csv --primary-slo-ms 30 --output-dir artifacts\proposal_slo_30
.venv\Scripts\python.exe -m gpu_capacity_sharing simulate --predictions artifacts\proposal\forecast\forecast_predictions.csv --buffer 20 --output-dir artifacts\proposal_buffer_20
```

## What the results can support

The forecast result says how often held-out 15-minute peaks exceed the upper estimate, and how much headroom that estimate leaves. The latency result says which of the four tested shares keep VGG-19 within the chosen target. The policy result says how much secondary GPU-time each rule offers on the trace, how often the secondary latency target is missed, and how often the later peak would force the secondary share down under the scenario rule.

The Alibaba instances are not VGG-19 or SSD, and the iGniter GPUs are not the Alibaba fleet. The simulation does not establish the latency of those production instances. It also does not establish revenue. Five-minute averages hide shorter spikes, and one GPU-equivalent allocation is not proof that the instance owned a physical GPU by itself.

## Separate KACE throughput starter

The repository also contains an earlier starter that predicts KACE throughput retention and solves a multi-GPU assignment. It is not an input to these three policies. Its commands remain `audit`, `train`, `benchmark`, and `demo`.

"""Command-line entry points for the Alibaba forecast and iGniter sharing study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .data import load_measurements, screen_measurements, write_audit

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROPOSAL_OUTPUT = PROJECT_ROOT / "artifacts" / "proposal"


def _add_policy_arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument("--primary-slo-ms", type=float, default=20.0, help="VGG-19 latency target. Paper Table III App1 is 20 ms.")
    command.add_argument("--secondary-slo-ms", type=float, default=25.0, help="SSD latency reported against this target. Paper Table III App1 is 25 ms.")
    command.add_argument("--fixed-share", type=float, default=20.0, help="Predetermined secondary MPS share, one of 20, 40, 60, or 80.")
    command.add_argument("--utilization-threshold", type=float, default=60.0, help="Fixed policy offers its share when the latest SM utilization is below this percent.")
    command.add_argument("--buffer", type=float, default=10.0, help="Percentage points added to the forecast peak before comparing it with the primary MPS share.")
    command.add_argument("--reconfiguration-seconds", type=float, default=60.0)
    command.add_argument("--scenario-price", type=float, default=1.0, help="Assumed dollars per delivered secondary GPU-equivalent hour.")
    command.add_argument("--gpu-cost", type=float, default=0.05, help="Assumed dollars per allocated secondary GPU-equivalent hour.")
    command.add_argument("--split", default="test", choices=("train", "validation", "test"))


def _policy_settings(args: argparse.Namespace) -> dict:
    return {
        "primary_slo_ms": args.primary_slo_ms,
        "secondary_slo_ms": args.secondary_slo_ms,
        "fixed_secondary_share_pct": args.fixed_share,
        "utilization_threshold": args.utilization_threshold,
        "forecast_buffer": args.buffer,
        "reconfiguration_seconds": args.reconfiguration_seconds,
        "scenario_price_per_gpu_hour": args.scenario_price,
        "gpu_cost_per_hour": args.gpu_cost,
        "split": args.split,
    }


def _print_policy_metrics(summary: dict) -> None:
    print("Sharing policies (contribution uses stated scenario prices):")
    for metric in summary["metrics"]:
        print(
            f"  {metric['policy']}: contribution={metric['contribution']:.5f}; "
            f"offered GPU-hours={metric['offered_gpu_hours']:.4f}; "
            f"served requests={metric['served_requests']:.1f}; "
            f"primary latency violations={metric['primary_latency_violations']}; "
            f"secondary SLO misses={metric['secondary_slo_misses']}; "
            f"throttling={metric['throttling_events']}"
        )


def _run_simulation(predictions_path: Path, output_dir: Path, args: argparse.Namespace) -> dict:
    from .policies import run_sharing_policies
    predictions = pd.read_csv(predictions_path)
    summary = run_sharing_policies(predictions, output_dir, **_policy_settings(args))
    _print_policy_metrics(summary)
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Forecast GPU headroom and test concurrent shares against published latency.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, description in (
        ("audit", "Validate and normalize the bundled KACE tables."),
        ("train", "Train pair-held-out primary and secondary throughput models."),
        ("benchmark", "Compare finite-job sharing policies with measured outcomes."),
        ("demo", "Run the complete empirical audit, model, and optimizer experiment."),
    ):
        command = commands.add_parser(name, help=description)
        command.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "raw")
        command.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "artifacts")
        command.add_argument("--max-retention", type=float, default=1.25,
                             help="Quarantine shared/solo throughput ratios above this explicit review threshold. Raw measurements are preserved.")
        if name in {"demo", "benchmark"}:
            command.add_argument("--gamma", type=float, nargs="+", default=[.90, .95, .98])
            command.add_argument("--interval-seconds", type=float, default=300)
            command.add_argument("--scenario-price", type=float, default=1.0, help="Assumed value per solo-GPU-equivalent hour, before workload-specific multipliers.")
            command.add_argument("--gpu-cost", type=float, default=.05, help="Assumed incremental $ per GPU-equivalent hour allocated to a secondary.")
        if name == "benchmark":
            command.add_argument("--predictions", type=Path, help="Use sharing_predictions.csv held-out test groups for every policy.")
    forecast = commands.add_parser("forecast", help="Forecast a local Alibaba weekly Parquet trace.")
    forecast.add_argument("--input", type=Path, required=True)
    forecast.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "forecast")
    forecast.add_argument("--max-instances", type=int, default=20)
    forecast.add_argument("--quantile", type=float, default=.95)
    igniter = commands.add_parser("igniter", help="Audit the published VGG-19 and SSD latency table.")
    igniter.add_argument("--output-dir", type=Path, default=PROPOSAL_OUTPUT)
    _add_policy_arguments(igniter)
    simulate = commands.add_parser("simulate", help="Compare exclusive, fixed, and forecast-based sharing on a forecast file.")
    simulate.add_argument("--predictions", type=Path, required=True)
    simulate.add_argument("--output-dir", type=Path, default=PROPOSAL_OUTPUT)
    _add_policy_arguments(simulate)
    proposal = commands.add_parser("proposal", help="Audit iGniter latency and, when a trace or forecast file is supplied, run the three policies.")
    proposal.add_argument("--input", type=Path, help="Alibaba instance_week_5min directory or Parquet file.")
    proposal.add_argument("--predictions", type=Path, help="forecast_predictions.csv from an earlier forecast run.")
    proposal.add_argument("--output-dir", type=Path, default=PROPOSAL_OUTPUT)
    proposal.add_argument("--max-instances", type=int, default=20)
    proposal.add_argument("--quantile", type=float, default=.95)
    _add_policy_arguments(proposal)
    args = parser.parse_args(argv)
    if args.command == "proposal" and args.input is not None and args.predictions is not None:
        parser.error("Pass either --input or --predictions.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.command == "forecast":
        from .forecasts import run_forecast_experiment
        result = run_forecast_experiment(args.input, args.output_dir, args.max_instances, args.quantile)
        print(json.dumps({key: result[key] for key in ("status", "quantile", "split_counts")}, indent=2))
        print(f"Results saved to {args.output_dir.resolve()}")
        return
    if args.command in {"igniter", "proposal"}:
        from .igniter import write_sharing_audit
        audit = write_sharing_audit(args.output_dir, args.primary_slo_ms, args.secondary_slo_ms)
        meeting = audit["primary_shares_meeting_decision_target"]
        print(f"iGniter table: {audit['measurements']} VGG-19/SSD allocations. Primary shares meeting {args.primary_slo_ms:.0f} ms: {meeting}.")
        if args.command == "igniter":
            print(f"Results saved to {args.output_dir.resolve()}")
            return
    if args.command == "simulate":
        _run_simulation(args.predictions, args.output_dir, args)
        print(f"Results saved to {args.output_dir.resolve()}")
        return
    if args.command == "proposal":
        predictions_path = args.predictions
        if args.input is not None:
            from .forecasts import run_forecast_experiment
            forecast_dir = args.output_dir / "forecast"
            run_forecast_experiment(args.input, forecast_dir, args.max_instances, args.quantile)
            predictions_path = forecast_dir / "forecast_predictions.csv"
        if predictions_path is None:
            print("Latency audit written. Pass --input data\\alibaba_selected20\\instance_week_5min_selected20.parquet (or the full data\\alibaba\\instance_week_5min trace) to run the forecast and the three policies.")
            print(f"Results saved to {args.output_dir.resolve()}")
            return
        _run_simulation(predictions_path, args.output_dir, args)
        print(f"Results saved to {args.output_dir.resolve()}")
        return
    measurements, _ = load_measurements(args.data_dir)
    if args.command in {"audit", "demo"}:
        audit = write_audit(args.data_dir, args.output_dir, args.max_retention)
        print(f"Validated {audit['measured_complementary_conditions']} sharing conditions across {audit['unordered_pair_groups']} pair groups.")
    measurements, quarantine = screen_measurements(measurements, args.max_retention)
    if measurements.empty:
        raise ValueError("The selected review threshold leaves no analysis measurements.")
    print(f"Analysis screen: {len(measurements)} conditions retained, {len(quarantine)} quarantined at ratio threshold {args.max_retention}.")
    predictions_path = getattr(args, "predictions", None)
    if args.command in {"train", "demo"}:
        from .models import train_interference_model
        training_dir = args.output_dir / "training"
        model_summary = train_interference_model(measurements, training_dir)
        predictions_path = training_dir / "sharing_predictions.csv"
        print("Pair-held-out model metrics:")
        for metric in model_summary["metrics"]:
            print(f"  {metric['split']} {metric['model']}: primary MAE={metric['primary_retention_mae']:.4f}; secondary MAE={metric['secondary_retention_mae']:.4f}")
    if args.command in {"benchmark", "demo"}:
        from .experiments import run_benchmark
        summary = run_benchmark(measurements, args.output_dir / "benchmark", args.gamma,
                                predictions_path, args.interval_seconds, args.scenario_price, args.gpu_cost)
        print("Sharing policies (contribution uses stated scenario prices):")
        for metric in summary["metrics"]:
            print(f"  gamma={metric['gamma']:.2f} {metric['policy']}: contribution={metric['observed_contribution']:.5f}; jobs={metric['assigned_secondary_jobs']}; primary floor violations={metric['primary_floor_violations']}")
    print(f"Results saved to {args.output_dir.resolve()}")

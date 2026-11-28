"""Evaluate finite-job assignments using measured or held-out predicted rates."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .optimizer import greedy_allocation, solve_allocation


def build_scenario(measurements: pd.DataFrame, interval_seconds: float = 300,
                   scenario_price_per_solo_gpu_hour: float = 1.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One primary replica per type, and one finite secondary job per type.

    Each item price is normalized by that secondary workload's own solo rate.
    A workload-specific item is not assumed interchangeable with another type.
    """
    if interval_seconds <= 0 or scenario_price_per_solo_gpu_hour < 0:
        raise ValueError("Interval must be positive and scenario price nonnegative.")
    primary_ids = {name: f"gpu-{index:02d}" for index, name in enumerate(sorted(measurements["primary_workload"].unique()))}
    secondary_names = sorted(measurements["secondary_workload"].unique())
    jobs = []
    for index, name in enumerate(secondary_names):
        solo = float(measurements.loc[measurements["secondary_workload"].eq(name), "secondary_solo_throughput"].iloc[0])
        jobs.append({
            "job_id": f"job-{index:02d}", "secondary_workload": name,
            "demand_items": solo * interval_seconds * (.10 + .15 * (index % 4)),
            "value_per_item": scenario_price_per_solo_gpu_hour * (1 + .25 * (index % 3)) / (solo * 3600),
        })
    jobs = pd.DataFrame(jobs)
    candidates = measurements.merge(jobs[["job_id", "secondary_workload"]], on="secondary_workload", validate="many_to_one")
    candidates["gpu_id"] = candidates["primary_workload"].map(primary_ids)
    candidates["candidate_id"] = [f"option-{index:05d}" for index in range(len(candidates))]
    candidates["observed_primary_throughput"] = candidates["primary_throughput"]
    candidates["observed_secondary_throughput"] = candidates["secondary_throughput"]
    return candidates, jobs


def _score(result: dict, gamma: float, interval_seconds: float, total_gpus: int) -> dict:
    selected = result["selected"].copy()
    if selected.empty:
        return {"assigned_secondary_jobs": 0, "observed_contribution": 0.0,
                "predicted_objective": float(result["objective"]), "primary_floor_violations": 0,
                "violation_fraction_of_shared_gpus": 0.0, "violation_fraction_of_all_gpus": 0.0,
                "minimum_primary_retention": 1.0, "secondary_solo_equivalent_hours": 0.0,
                "solver_status": result["solver_status"], "mip_gap": result["mip_gap"]}
    # Score with held-out measured throughput, capping work at the actual order.
    selected["observed_delivered_items"] = np.minimum(
        selected["delivered_items"], selected["observed_secondary_throughput"] * interval_seconds)
    selected["observed_primary_retention"] = selected["observed_primary_throughput"] / selected["primary_solo_throughput"]
    selected["observed_contribution"] = selected["observed_delivered_items"] * selected["value_per_item"] - selected["operating_cost"]
    result["selected"] = selected
    violations = int((selected["observed_primary_retention"] + 1e-10 < gamma).sum())
    return {"assigned_secondary_jobs": len(selected), "observed_contribution": float(selected["observed_contribution"].sum()),
            "predicted_objective": float(result["objective"]), "primary_floor_violations": violations,
            "violation_fraction_of_shared_gpus": violations / len(selected),
            "violation_fraction_of_all_gpus": violations / total_gpus,
            "minimum_primary_retention": float(min(1.0, selected["observed_primary_retention"].min())
                                                if len(selected) < total_gpus else selected["observed_primary_retention"].min()),
            "secondary_solo_equivalent_hours": float((selected["observed_delivered_items"] / selected["secondary_solo_throughput"] / 3600).sum()),
            "solver_status": result["solver_status"], "mip_gap": result["mip_gap"]}


def run_benchmark(measurements: pd.DataFrame, output_dir: Path, gammas: list[float],
                  predictions_path: Path | None = None, interval_seconds: float = 300,
                  scenario_price_per_solo_gpu_hour: float = 1.0,
                  cost_per_gpu_hour: float = .05, admission_cost: float = 0) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary, selections = [], []
    # If predictions are supplied, every policy uses precisely the same test choices.
    universe = measurements.copy()
    if predictions_path is not None:
        predictions = pd.read_csv(predictions_path)
        universe = predictions.loc[predictions["split"].eq("test") &
                                   predictions["measurement_id"].isin(measurements["measurement_id"])].copy()
        if universe.empty:
            raise ValueError("The prediction table has no held-out test measurements.")
        reference = measurements.set_index("measurement_id")
        for column in ("primary_throughput", "secondary_throughput", "primary_solo_throughput", "secondary_solo_throughput"):
            if not np.allclose(universe[column], reference.loc[universe["measurement_id"], column]):
                raise ValueError("The prediction table does not match the selected source measurements.")
    candidates, jobs = build_scenario(universe, interval_seconds, scenario_price_per_solo_gpu_hour)
    jobs.to_csv(output_dir / "secondary_jobs.csv", index=False)
    candidates.to_csv(output_dir / "candidate_measurements.csv", index=False)
    modes = ["measured"] + (["learned"] if predictions_path is not None else [])
    total_gpus = candidates["gpu_id"].nunique()
    for gamma in gammas:
        empty = {"selected": candidates.head(0), "objective": 0.0, "solver_status": "exclusive", "mip_gap": None}
        summary.append({"gamma": gamma, "policy": "exclusive", **_score(empty, gamma, interval_seconds, total_gpus)})
        for mode in modes:
            options = candidates.copy()
            if mode == "learned":
                options["primary_throughput"] = options["decision_primary_throughput"]
                options["secondary_throughput"] = options["decision_secondary_throughput"]
            for name, solver in (("greedy", greedy_allocation), ("milp", solve_allocation)):
                result = solver(options, jobs, gamma, interval_seconds, cost_per_gpu_hour, admission_cost)
                policy = f"{mode}_{name}"
                summary.append({"gamma": gamma, "policy": policy, **_score(result, gamma, interval_seconds, total_gpus)})
                chosen = result["selected"].copy()
                chosen["gamma"], chosen["policy"] = gamma, policy
                selections.append(chosen)
    metrics = pd.DataFrame(summary)
    metrics.to_csv(output_dir / "policy_metrics.csv", index=False)
    pd.concat(selections, ignore_index=True).to_csv(output_dir / "selected_assignments.csv", index=False)
    metadata = {
        "experiment": "single-period concurrent sharing on a simulated fleet",
        "universe": "held-out pair groups" if predictions_path is not None else "all measured configurations",
        "primary_gpu_replicas": int(total_gpus), "secondary_jobs": len(jobs), "candidate_conditions": len(candidates),
        "interval_seconds": interval_seconds, "gammas": gammas,
        "scenario_price_per_solo_gpu_hour": scenario_price_per_solo_gpu_hour,
        "cost_per_gpu_hour": cost_per_gpu_hour, "admission_cost": admission_cost,
        "data_quality_screen": measurements.attrs.get("quality_screen", {}),
        "interpretation": "Scenario contribution, not observed revenue. Measured MILP is an oracle on the finite candidate universe. Primary throughput is evaluated after selection, including model mistakes. No Alibaba-utilization-to-share mapping is applied.",
        "metrics": metrics.to_dict("records"),
    }
    (output_dir / "benchmark_summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    _plot_results(metrics, output_dir)
    return metadata


def _plot_results(metrics: pd.DataFrame, output_dir: Path) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(output_dir / ".matplotlib-cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for policy, rows in metrics.groupby("policy", sort=False):
        axes[0].plot(rows["gamma"], rows["observed_contribution"], marker="o", label=policy)
        axes[1].plot(rows["gamma"], rows["violation_fraction_of_shared_gpus"], marker="o", label=policy)
    axes[0].set_ylabel("Contribution per scenario interval (assumed $)")
    axes[1].set_ylabel("Measured floor violations / shared GPUs")
    for axis in axes:
        axis.set_xlabel("Required primary throughput retention")
        axis.grid(alpha=.25)
    axes[0].legend(fontsize=8)
    figure.suptitle("Concurrent GPU sharing: measured test outcomes and scenario economics")
    figure.tight_layout()
    figure.savefig(output_dir / "policy_comparison.png", dpi=160)
    plt.close(figure)

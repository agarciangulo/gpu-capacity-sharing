"""Compare the three sharing policies from the project proposal.

The Alibaba forecast decides when headroom looks likely. The iGniter table
decides which tested shares keep VGG-19 inside its latency target. The gate
that compares a utilization percent with an MPS percent is a scenario rule.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .igniter import eligible_configurations, load_sharing_table

HORIZON_SECONDS = 900
WINDOW_SECONDS = 300
PREDICTION_COLUMNS = [
    "instance_id", "cluster_id", "time_s", "split",
    "latest_observation", "trailing_max", "quantile_model", "target_peak_15m",
]
BRIDGE_RULE = (
    "A tested secondary share is offered only when the forecast peak plus the "
    "buffer is less than or equal to the complementary primary MPS share, and "
    "that allocation's observed VGG-19 latency meets the latency target. "
    "Predicted SM utilization and an MPS percentage are different measurements; "
    "this comparison is a scenario rule."
)


def nonoverlapping_decisions(predictions: pd.DataFrame) -> pd.DataFrame:
    """Keep one row per 15-minute horizon so labels are not scored twice."""
    pieces = []
    for _, series in predictions.groupby(["instance_id", "cluster_id"], sort=False):
        series = series.sort_values("time_s")
        cursor = -np.inf
        keep = []
        for index, row in series.iterrows():
            if row["time_s"] + 1e-9 >= cursor:
                keep.append(index)
                cursor = float(row["time_s"]) + HORIZON_SECONDS
        pieces.append(series.loc[keep])
    if not pieces:
        return predictions.head(0)
    return pd.concat(pieces, ignore_index=True)


def choose_secondary_share(policy: str, latest: float, predicted: float, eligible: pd.DataFrame,
                           fixed_secondary_share_pct: float, utilization_threshold: float,
                           forecast_buffer: float) -> tuple[float, str]:
    """Return the offered secondary share and why another share was not used."""
    if policy == "exclusive":
        return 0.0, "primary_keeps_the_gpu"
    if not np.isfinite(latest) or not np.isfinite(predicted):
        return 0.0, "missing_forecast_inputs"
    if policy == "fixed_sharing":
        if latest >= utilization_threshold:
            return 0.0, "recent_utilization_above_threshold"
        matches = eligible.loc[np.isclose(eligible["secondary_share_pct"], fixed_secondary_share_pct)]
        if matches.empty:
            return 0.0, "predetermined_share_misses_latency_target"
        return float(matches.iloc[0]["secondary_share_pct"]), "predetermined_share"
    if policy == "forecast_sharing":
        room = eligible.loc[predicted + forecast_buffer <= eligible["primary_share_pct"] + 1e-9]
        if room.empty:
            return 0.0, "forecast_leaves_no_safe_share"
        chosen = room.sort_values("secondary_share_pct").iloc[-1]
        return float(chosen["secondary_share_pct"]), "largest_safe_share_under_forecast"
    raise ValueError(f"Unknown policy: {policy}")


def _prepare_predictions(predictions: pd.DataFrame, split: str) -> pd.DataFrame:
    missing = set(PREDICTION_COLUMNS) - set(predictions.columns)
    if missing:
        raise ValueError(f"Forecast file is missing columns: {sorted(missing)}")
    selected = predictions.loc[predictions["split"].eq(split)].copy()
    if selected.empty:
        raise ValueError(f"The forecast file has no rows in the {split} split.")
    numeric = ["time_s", "latest_observation", "trailing_max", "quantile_model", "target_peak_15m"]
    selected[numeric] = selected[numeric].apply(pd.to_numeric, errors="coerce")
    if selected[["instance_id", "cluster_id", "time_s"]].duplicated().any():
        raise ValueError("Each series can have only one forecast row at a timestamp.")
    return nonoverlapping_decisions(selected)


def _idle_score() -> dict:
    return {
        "secondary_share_pct": 0.0, "primary_share_pct": 100.0,
        "primary_observed_latency_ms": np.nan, "secondary_observed_latency_ms": np.nan,
        "offered_gpu_hours": 0.0, "delivered_gpu_hours": 0.0, "served_requests": 0.0,
        "primary_latency_violation": 0, "secondary_slo_miss": 0, "throttling_event": 0,
        "planned_reduction": 0, "contribution": 0.0,
    }


def _score_choice(choice: pd.Series | None, actual_peak: float, previous_share: float,
                  reconfiguration_seconds: float, scenario_price: float, gpu_cost: float,
                  primary_slo_ms: float, secondary_slo_ms: float) -> dict:
    if choice is None:
        scored = _idle_score()
        scored["planned_reduction"] = int(0 < previous_share)
        return scored
    share = float(choice["secondary_share_pct"])
    primary_share = float(choice["primary_share_pct"])
    active_seconds = HORIZON_SECONDS
    throttled = bool(actual_peak > primary_share + 1e-9)
    reduction = bool(share < previous_share - 1e-9)
    if throttled or reduction:
        active_seconds = max(0.0, HORIZON_SECONDS - reconfiguration_seconds)
    allocated_hours = share / 100 * HORIZON_SECONDS / 3600
    delivered_hours = share / 100 * active_seconds / 3600
    served = float(choice["implied_secondary_requests_per_second"]) * active_seconds
    return {
        "secondary_share_pct": share,
        "primary_share_pct": primary_share,
        "primary_observed_latency_ms": float(choice["primary_observed_latency_ms"]),
        "secondary_observed_latency_ms": float(choice["secondary_observed_latency_ms"]),
        "offered_gpu_hours": allocated_hours,
        "delivered_gpu_hours": delivered_hours,
        "served_requests": served,
        "primary_latency_violation": int(choice["primary_observed_latency_ms"] > primary_slo_ms),
        "secondary_slo_miss": int(choice["secondary_observed_latency_ms"] > secondary_slo_ms),
        "throttling_event": int(throttled),
        "planned_reduction": int(reduction),
        "contribution": delivered_hours * scenario_price - allocated_hours * gpu_cost,
    }


def run_sharing_policies(predictions: pd.DataFrame, output_dir: Path, split: str = "test",
                         primary_slo_ms: float = 20.0, secondary_slo_ms: float = 25.0,
                         fixed_secondary_share_pct: float = 20.0, utilization_threshold: float = 60.0,
                         forecast_buffer: float = 10.0, reconfiguration_seconds: float = 60.0,
                         scenario_price_per_gpu_hour: float = 1.0, gpu_cost_per_hour: float = 0.05) -> dict:
    """Score exclusive, fixed-threshold, and forecast-based sharing on one split."""
    global _PRIMARY_SLO
    settings = [primary_slo_ms, secondary_slo_ms, fixed_secondary_share_pct, utilization_threshold,
                forecast_buffer, reconfiguration_seconds, scenario_price_per_gpu_hour, gpu_cost_per_hour]
    if not np.isfinite(settings).all():
        raise ValueError("Policy settings must be finite.")
    if min(primary_slo_ms, secondary_slo_ms) <= 0 or not 0 < fixed_secondary_share_pct < 100:
        raise ValueError("Latency targets must be positive and the fixed share must be between 0 and 100.")
    if not 0 <= utilization_threshold <= 100 or forecast_buffer < 0 or reconfiguration_seconds < 0:
        raise ValueError("Threshold, buffer, and reconfiguration time are out of range.")
    if reconfiguration_seconds > HORIZON_SECONDS or min(scenario_price_per_gpu_hour, gpu_cost_per_hour) < 0:
        raise ValueError("Reconfiguration must fit in the horizon, and prices must be nonnegative.")
    output_dir.mkdir(parents=True, exist_ok=True)
    table = load_sharing_table()
    if not np.isclose(table["secondary_share_pct"], fixed_secondary_share_pct).any():
        raise ValueError("The predetermined secondary share is not one of the tested iGniter allocations.")
    eligible = eligible_configurations(table, primary_slo_ms)
    rows = _prepare_predictions(predictions, split)
    decisions = []
    for policy in ("exclusive", "fixed_sharing", "forecast_sharing"):
        for _, series in rows.groupby(["instance_id", "cluster_id"], sort=False):
            previous = 0.0
            for record in series.sort_values("time_s").to_dict("records"):
                share, reason = choose_secondary_share(
                    policy, record["latest_observation"], record["quantile_model"], eligible,
                    fixed_secondary_share_pct, utilization_threshold, forecast_buffer,
                )
                choice = None
                if share > 0:
                    choice = table.loc[np.isclose(table["secondary_share_pct"], share)].iloc[0]
                scored = _score_choice(
                    choice, float(record["target_peak_15m"]), previous, reconfiguration_seconds,
                    scenario_price_per_gpu_hour, gpu_cost_per_hour, primary_slo_ms, secondary_slo_ms,
                )
                previous = scored["secondary_share_pct"]
                decisions.append({
                    "policy": policy,
                    "reason": reason,
                    "instance_id": record["instance_id"],
                    "cluster_id": record["cluster_id"],
                    "time_s": record["time_s"],
                    "latest_observation": record["latest_observation"],
                    "trailing_max": record["trailing_max"],
                    "quantile_model": record["quantile_model"],
                    "target_peak_15m": record["target_peak_15m"],
                    **scored,
                })
    detail = pd.DataFrame(decisions)
    metrics = []
    for policy, group in detail.groupby("policy", sort=False):
        metrics.append({
            "policy": policy,
            "decisions": int(len(group)),
            "intervals_shared": int(group["secondary_share_pct"].gt(0).sum()),
            "offered_gpu_hours": float(group["offered_gpu_hours"].sum()),
            "delivered_gpu_hours": float(group["delivered_gpu_hours"].sum()),
            "served_requests": float(group["served_requests"].sum()),
            "primary_latency_violations": int(group["primary_latency_violation"].sum()),
            "secondary_slo_misses": int(group["secondary_slo_miss"].sum()),
            "throttling_events": int(group["throttling_event"].sum()),
            "planned_reductions": int(group["planned_reduction"].sum()),
            "contribution": float(group["contribution"].sum()),
        })
    exceeded = rows["target_peak_15m"] > rows["quantile_model"]
    summary = {
        "experiment": "15-minute sharing decisions on held-out Alibaba forecast rows",
        "split": split,
        "series": int(rows.groupby(["instance_id", "cluster_id"]).ngroups),
        "decisions_per_policy": int(len(rows)),
        "horizon_seconds": HORIZON_SECONDS,
        "primary_slo_ms": primary_slo_ms,
        "secondary_slo_ms": secondary_slo_ms,
        "fixed_secondary_share_pct": fixed_secondary_share_pct,
        "utilization_threshold": utilization_threshold,
        "forecast_buffer": forecast_buffer,
        "reconfiguration_seconds": reconfiguration_seconds,
        "scenario_price_per_gpu_hour": scenario_price_per_gpu_hour,
        "gpu_cost_per_hour": gpu_cost_per_hour,
        "eligible_secondary_shares": eligible["secondary_share_pct"].astype(int).tolist(),
        "bridge_rule": BRIDGE_RULE,
        "latency_scoring": "Primary latency violations use observed iGniter latency for the chosen allocation. They do not use the Alibaba trace.",
        "throttling_scoring": "Throttling uses the later Alibaba peak and the scenario rule. It is not an iGniter latency measurement.",
        "contribution_units": "Scenario dollars for delivered secondary GPU-time, minus the cost of the allocated GPU-time.",
        "forecast_on_decision_rows": {
            "rows": int(len(rows)),
            "quantile_exceedance_rate": float(exceeded.mean()),
            "mean_identified_headroom_fraction": float(((100 - rows["quantile_model"]) / 100).mean()),
        },
        "metrics": metrics,
    }
    detail.to_csv(output_dir / "policy_decisions.csv", index=False)
    pd.DataFrame(metrics).to_csv(output_dir / "policy_metrics.csv", index=False)
    (output_dir / "policy_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _plot_policies(pd.DataFrame(metrics), output_dir)
    return summary


def _plot_policies(metrics: pd.DataFrame, output_dir: Path) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(output_dir / ".matplotlib-cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(9.5, 4))
    positions = np.arange(len(metrics))
    axes[0].bar(positions, metrics["contribution"], color="#2f6f8f")
    axes[1].bar(positions, metrics["throttling_events"], color="#b85c38")
    axes[0].set_ylabel("Scenario contribution ($)")
    axes[1].set_ylabel("Throttling events")
    for axis in axes:
        axis.set_xticks(positions, metrics["policy"], rotation=15, ha="right")
        axis.grid(axis="y", alpha=.3)
    figure.suptitle("Sharing policies on held-out forecast intervals")
    figure.tight_layout()
    figure.savefig(output_dir / "policy_comparison.png", dpi=160)
    plt.close(figure)

"""Globally assign a finite pool of secondary jobs to already-running GPUs."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

CANDIDATE_COLUMNS = [
    "candidate_id", "gpu_id", "job_id", "primary_share_pct", "secondary_share_pct",
    "primary_throughput", "secondary_throughput", "primary_solo_throughput",
]
JOB_COLUMNS = ["job_id", "demand_items", "value_per_item"]


def _prepare(candidates: pd.DataFrame, jobs: pd.DataFrame, gamma: float,
             interval_seconds: float, cost_per_gpu_hour: float, admission_cost: float) -> pd.DataFrame:
    if not np.isfinite([gamma, interval_seconds, cost_per_gpu_hour, admission_cost]).all():
        raise ValueError("Optimization settings must be finite.")
    if not 0 < gamma <= 1 or interval_seconds <= 0 or min(cost_per_gpu_hour, admission_cost) < 0:
        raise ValueError("Require 0 < gamma <= 1, positive interval, and nonnegative costs.")
    for table, required in ((candidates, CANDIDATE_COLUMNS), (jobs, JOB_COLUMNS)):
        missing = set(required) - set(table.columns)
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")
    if candidates["candidate_id"].duplicated().any() or jobs["job_id"].duplicated().any():
        raise ValueError("Candidate IDs and job IDs must be unique.")
    if candidates[CANDIDATE_COLUMNS[:3]].isna().any().any() or jobs["job_id"].isna().any():
        raise ValueError("Identifiers cannot be missing.")
    numeric = candidates[CANDIDATE_COLUMNS[3:]].to_numpy(dtype=float)
    job_numeric = jobs[JOB_COLUMNS[1:]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or not np.isfinite(job_numeric).all():
        raise ValueError("Candidate and job quantities must be finite.")
    if (job_numeric < 0).any() or (numeric[:, 2:] < 0).any():
        raise ValueError("Demand, value, and throughput cannot be negative.")
    if (candidates["primary_solo_throughput"] <= 0).any():
        raise ValueError("Primary solo throughput must be positive.")
    shares = candidates[["primary_share_pct", "secondary_share_pct"]]
    if ((shares <= 0) | (shares >= 100)).any().any() or not np.allclose(shares.sum(axis=1), 100):
        raise ValueError("Candidates must use positive complementary shares summing to 100.")
    if not candidates["job_id"].isin(jobs["job_id"]).all():
        raise ValueError("Every candidate must refer to a known secondary job.")
    prepared = candidates.merge(jobs, on="job_id", how="left", validate="many_to_one")
    feasible = prepared["primary_throughput"] + 1e-10 >= gamma * prepared["primary_solo_throughput"]
    prepared = prepared.loc[feasible & (prepared["secondary_throughput"] > 0) &
                            (prepared["demand_items"] > 0) & (prepared["value_per_item"] > 0)].copy()
    prepared["capacity_items"] = prepared["secondary_throughput"] * interval_seconds
    prepared["operating_cost"] = admission_cost + cost_per_gpu_hour * prepared["secondary_share_pct"] / 100 * interval_seconds / 3600
    return prepared.reset_index(drop=True)


def _empty_result(prepared: pd.DataFrame) -> dict:
    selected = prepared.head(0).copy()
    for column in ("delivered_items", "gross_revenue", "contribution"):
        selected[column] = pd.Series(dtype=float)
    return {"selected": selected, "objective": 0.0, "solver_status": "optimal_no_sharing",
            "optimal": True, "mip_gap": 0.0, "eligible_candidates": len(prepared)}


def solve_allocation(candidates: pd.DataFrame, jobs: pd.DataFrame, gamma: float = .95,
                     interval_seconds: float = 300, cost_per_gpu_hour: float = 0,
                     admission_cost: float = 0) -> dict:
    """Choose binary configurations x and continuous delivered items w.

    Each GPU and each job participates in at most one selected configuration.
    The all-zero solution preserves exclusive primary use and is always feasible.
    """
    prepared = _prepare(candidates, jobs, gamma, interval_seconds, cost_per_gpu_hour, admission_cost)
    count = len(prepared)
    if not count:
        return _empty_result(prepared)
    gpu_groups = prepared.groupby("gpu_id", sort=False).indices
    job_groups = prepared.groupby("job_id", sort=False).indices
    matrix = lil_matrix((count + len(gpu_groups) + 2 * len(job_groups), 2 * count))
    upper = np.zeros(matrix.shape[0])
    for index, capacity in enumerate(prepared["capacity_items"]):
        matrix[index, index] = -capacity
        matrix[index, count + index] = 1
    row = count
    for indices in gpu_groups.values():
        matrix[row, indices] = 1
        upper[row] = 1
        row += 1
    for indices in job_groups.values():
        matrix[row, indices] = 1
        upper[row] = 1
        row += 1
        matrix[row, count + indices] = 1
        upper[row] = prepared.loc[indices[0], "demand_items"]
        row += 1
    objective = np.r_[prepared["operating_cost"].to_numpy(), -prepared["value_per_item"].to_numpy()]
    result = milp(
        c=objective,
        integrality=np.r_[np.ones(count), np.zeros(count)],
        bounds=Bounds(np.zeros(2 * count), np.r_[np.ones(count), prepared["capacity_items"].to_numpy()]),
        constraints=LinearConstraint(matrix.tocsc(), -np.inf, upper),
        options={"time_limit": 30, "mip_rel_gap": 1e-8},
    )
    if result.status != 0 or result.x is None:
        raise RuntimeError(f"MILP did not reach an optimum: {result.message}")
    active = np.flatnonzero(result.x[:count] > .5)
    selected = prepared.iloc[active].copy()
    selected["delivered_items"] = np.maximum(0, result.x[count + active])
    selected["gross_revenue"] = selected["delivered_items"] * selected["value_per_item"]
    selected["contribution"] = selected["gross_revenue"] - selected["operating_cost"]
    if selected["gpu_id"].duplicated().any() or selected["job_id"].duplicated().any():
        raise RuntimeError("Solver returned a duplicate assignment.")
    if not np.isclose(selected["contribution"].sum(), -result.fun, atol=1e-7):
        raise RuntimeError("Solver objective does not reconcile to the selected allocations.")
    return {"selected": selected.reset_index(drop=True), "objective": float(-result.fun),
            "solver_status": str(result.message), "optimal": True,
            "mip_gap": float(result.mip_gap), "eligible_candidates": count}


def greedy_allocation(candidates: pd.DataFrame, jobs: pd.DataFrame, gamma: float = .95,
                      interval_seconds: float = 300, cost_per_gpu_hour: float = 0,
                      admission_cost: float = 0) -> dict:
    prepared = _prepare(candidates, jobs, gamma, interval_seconds, cost_per_gpu_hour, admission_cost)
    if prepared.empty:
        return _empty_result(prepared)
    prepared["delivered_items"] = np.minimum(prepared["capacity_items"], prepared["demand_items"])
    prepared["gross_revenue"] = prepared["delivered_items"] * prepared["value_per_item"]
    prepared["contribution"] = prepared["gross_revenue"] - prepared["operating_cost"]
    occupied_gpus, assigned_jobs, indices = set(), set(), []
    for index, candidate in prepared.sort_values(["contribution", "candidate_id"], ascending=[False, True]).iterrows():
        if candidate["contribution"] <= 0:
            continue
        if candidate["gpu_id"] not in occupied_gpus and candidate["job_id"] not in assigned_jobs:
            indices.append(index)
            occupied_gpus.add(candidate["gpu_id"])
            assigned_jobs.add(candidate["job_id"])
    selected = prepared.loc[indices].reset_index(drop=True)
    return {"selected": selected, "objective": float(selected["contribution"].sum()),
            "solver_status": "greedy", "optimal": False, "mip_gap": None,
            "eligible_candidates": len(prepared)}

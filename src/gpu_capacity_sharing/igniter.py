"""Published iGniter latency measurements for one colocated pair."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TABLE_PATH = PROJECT_ROOT / "data" / "igniter" / "vgg19_ssd_latency.csv"
PROVENANCE_PATH = PROJECT_ROOT / "data" / "igniter" / "provenance.json"

MEASURED_COLUMNS = [
    "scenario",
    "primary_workload",
    "secondary_workload",
    "primary_share_pct",
    "secondary_share_pct",
    "batch_size",
    "primary_observed_latency_ms",
    "secondary_observed_latency_ms",
]
REFERENCE_SLOS = (
    ("App1", 20.0, 25.0),
    ("App2", 30.0, 40.0),
    ("App3", 40.0, 55.0),
)


def load_sharing_table(path: Path | None = None) -> pd.DataFrame:
    """Return the four published VGG-19/SSD allocations."""
    table = pd.read_csv(path or TABLE_PATH)
    missing = set(MEASURED_COLUMNS) - set(table.columns)
    if missing:
        raise ValueError(f"Sharing table is missing columns: {sorted(missing)}")
    if table.empty:
        raise ValueError("Sharing table has no configurations.")
    numeric = table[MEASURED_COLUMNS[3:]]
    if not numeric.apply(pd.to_numeric, errors="coerce").notna().all().all():
        raise ValueError("Shares, batch size, and latencies must be numeric.")
    table = table.copy()
    for column in MEASURED_COLUMNS[3:]:
        table[column] = pd.to_numeric(table[column])
    shares = table[["primary_share_pct", "secondary_share_pct"]]
    if ((shares <= 0) | (shares >= 100)).any().any() or not (shares.sum(axis=1) == 100).all():
        raise ValueError("Configurations must use positive complementary shares that sum to 100.")
    if (table["batch_size"] <= 0).any() or (table[["primary_observed_latency_ms", "secondary_observed_latency_ms"]] <= 0).any().any():
        raise ValueError("Batch size and observed latencies must be positive.")
    if table["primary_share_pct"].duplicated().any() or table["secondary_share_pct"].duplicated().any():
        raise ValueError("Each primary and secondary share can appear once.")
    table["implied_secondary_requests_per_second"] = table["batch_size"] / (table["secondary_observed_latency_ms"] / 1000)
    return table.sort_values("primary_share_pct").reset_index(drop=True)


def eligible_configurations(table: pd.DataFrame, primary_slo_ms: float) -> pd.DataFrame:
    """Keep allocations whose observed primary latency meets the latency target."""
    if not 0 < primary_slo_ms:
        raise ValueError("Primary latency target must be positive.")
    return table.loc[table["primary_observed_latency_ms"] <= primary_slo_ms].reset_index(drop=True)


def write_sharing_audit(output_dir: Path, primary_slo_ms: float = 20.0, secondary_slo_ms: float = 25.0) -> dict:
    """Write the latency table and which published allocations meet each paper target."""
    output_dir.mkdir(parents=True, exist_ok=True)
    table = load_sharing_table()
    provenance = json.loads(PROVENANCE_PATH.read_text(encoding="utf-8"))
    checks = []
    for name, primary, secondary in REFERENCE_SLOS:
        passing = eligible_configurations(table, primary)
        checks.append({
            "source_label": name,
            "primary_slo_ms": primary,
            "secondary_slo_ms": secondary,
            "primary_shares_meeting_target": passing["primary_share_pct"].astype(int).tolist(),
            "secondary_shares_meeting_primary_target": passing["secondary_share_pct"].astype(int).tolist(),
            "secondary_shares_also_meeting_secondary_target": passing.loc[
                passing["secondary_observed_latency_ms"] <= secondary, "secondary_share_pct"
            ].astype(int).tolist(),
        })
    audit = {
        "measurements": len(table),
        "primary_workload": table["primary_workload"].iloc[0],
        "secondary_workload": table["secondary_workload"].iloc[0],
        "batch_size": int(table["batch_size"].iloc[0]),
        "decision_primary_slo_ms": primary_slo_ms,
        "reported_secondary_slo_ms": secondary_slo_ms,
        "primary_shares_meeting_decision_target": eligible_configurations(table, primary_slo_ms)["primary_share_pct"].astype(int).tolist(),
        "reference_targets": checks,
        "implied_request_rate": "batch size divided by observed secondary latency, assuming the GPU keeps that batch busy. The workbook does not report throughput.",
        "provenance": provenance,
    }
    table.to_csv(output_dir / "sharing_measurements.csv", index=False)
    (output_dir / "sharing_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit

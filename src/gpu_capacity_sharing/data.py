"""Read published KACE throughput measurements without filling missing cells."""

from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

SHARING_FILE = "0520_inf-inf_share_steps_stage2.csv"
BASELINE_FILE = "0522baseline_steps_stage2.csv"
SHARE_PATTERN = re.compile(r"^\(LS(\d+), BE(\d+)\)$")
BASE_URL = "https://raw.githubusercontent.com/nba556677go/KACE-artifact/main/output/shared_throughput/"


def parse_throughput_pair(value: object) -> tuple[float, float] | None:
    """Return measured positive pairs; None entries represent unavailable runs."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError) as exc:
        raise ValueError(f"Invalid throughput tuple: {value!r}") from exc
    if not isinstance(parsed, tuple) or len(parsed) != 2:
        raise ValueError(f"Expected a two-value throughput tuple: {value!r}")
    if any(item is None for item in parsed):
        return None
    if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in parsed):
        raise ValueError(f"Non-numeric throughput: {value!r}")
    primary, secondary = map(float, parsed)
    if not np.isfinite([primary, secondary]).all() or min(primary, secondary) <= 0:
        raise ValueError(f"Throughput must be finite and positive: {value!r}")
    return primary, secondary


def load_measurements(data_dir: Path) -> tuple[pd.DataFrame, dict]:
    data_dir = Path(data_dir)
    sharing = pd.read_csv(data_dir / SHARING_FILE)
    baseline = pd.read_csv(data_dir / BASELINE_FILE)
    if not {"workload1", "workload2"}.issubset(sharing.columns):
        raise ValueError("Sharing data must contain workload1 and workload2.")
    if not {"workload", "100"}.issubset(baseline.columns):
        raise ValueError("Baseline data must contain workload and 100.")
    if baseline["workload"].duplicated().any():
        raise ValueError("Solo baseline workload identifiers must be unique.")
    baselines = pd.to_numeric(baseline.set_index("workload")["100"], errors="coerce")
    records = []
    missing_cells = 0
    oversubscribed_cells = 0
    for row in sharing.to_dict("records"):
        primary_name, secondary_name = row["workload1"], row["workload2"]
        for column, value in row.items():
            match = SHARE_PATTERN.fullmatch(column)
            if match is None:
                continue
            pair = parse_throughput_pair(value)
            primary_share, secondary_share = map(int, match.groups())
            if primary_share + secondary_share != 100:
                oversubscribed_cells += int(pair is not None)
                continue
            if pair is None:
                missing_cells += 1
                continue
            primary_solo = baselines.get(primary_name, np.nan)
            secondary_solo = baselines.get(secondary_name, np.nan)
            if not np.isfinite([primary_solo, secondary_solo]).all() or min(primary_solo, secondary_solo) <= 0:
                raise ValueError(f"Missing positive 100% solo baseline for {primary_name} or {secondary_name}.")
            records.append({
                "primary_workload": primary_name,
                "secondary_workload": secondary_name,
                "primary_share_pct": primary_share,
                "secondary_share_pct": secondary_share,
                "primary_throughput": pair[0],
                "secondary_throughput": pair[1],
                "primary_solo_throughput": float(primary_solo),
                "secondary_solo_throughput": float(secondary_solo),
                "primary_retention": pair[0] / primary_solo,
                "secondary_retention": pair[1] / secondary_solo,
                "pair_group": "||".join(sorted((primary_name, secondary_name))),
            })
    tidy = pd.DataFrame.from_records(records)
    if tidy.empty:
        raise ValueError("No complete complementary-share measurements found.")
    keys = ["primary_workload", "secondary_workload", "primary_share_pct", "secondary_share_pct"]
    if tidy.duplicated(keys).any():
        raise ValueError("Duplicate experimental conditions require explicit reconciliation.")
    tidy.insert(0, "measurement_id", np.arange(len(tidy)))
    sources = []
    for name in (SHARING_FILE, BASELINE_FILE):
        path = data_dir / name
        sources.append({"file": name, "url": BASE_URL + name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    audit = {
        "source_pair_rows": len(sharing),
        "measured_complementary_conditions": len(tidy),
        "missing_complementary_cells": missing_cells,
        "excluded_oversubscribed_conditions": oversubscribed_cells,
        "unordered_pair_groups": int(tidy["pair_group"].nunique()),
        "primary_variants": int(tidy["primary_workload"].nunique()),
        "secondary_variants": int(tidy["secondary_workload"].nunique()),
        "primary_retention_above_one": int((tidy["primary_retention"] > 1).sum()),
        "units": "workload-specific processed items per second",
        "allocation_controls": "MPS active-thread percentage controls, not measured utilization",
        "hardware": "NVIDIA Tesla V100 32 GB, per upstream artifact README",
        "sources": sources,
    }
    return tidy, audit


def screen_measurements(frame: pd.DataFrame, max_retention: float = 1.25) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Quarantine unusually large ratios under an explicit analysis assumption.

    Sharing can legitimately improve throughput. This configurable screen is
    a review threshold, not a statement that every flagged source row is wrong.
    Both returned tables retain their original measured values.
    """
    if not np.isfinite(max_retention) or max_retention < 1:
        raise ValueError("max_retention must be finite and at least one.")
    flagged = (frame["primary_retention"] > max_retention) | (frame["secondary_retention"] > max_retention)
    accepted, quarantine = frame.loc[~flagged].copy(), frame.loc[flagged].copy()
    accepted.attrs["quality_screen"] = {
        "max_retention": max_retention, "source_conditions": len(frame),
        "analysis_conditions": len(accepted), "quarantined_conditions": len(quarantine),
        "reason": "Either shared/solo throughput ratio exceeds the configurable review threshold. No values are clamped.",
    }
    quarantine["review_reason"] = "shared_to_solo_ratio_exceeds_review_threshold"
    return accepted, quarantine


def write_audit(data_dir: Path, output_dir: Path, max_retention: float = 1.25) -> dict:
    tidy, audit = load_measurements(data_dir)
    screened, quarantine = screen_measurements(tidy, max_retention)
    audit["quality_screen"] = screened.attrs["quality_screen"]
    output_dir.mkdir(parents=True, exist_ok=True)
    tidy.to_csv(output_dir / "measurements.csv", index=False)
    screened.to_csv(output_dir / "measurements_screened.csv", index=False)
    quarantine.to_csv(output_dir / "quarantined_measurements.csv", index=False)
    (output_dir / "data_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit

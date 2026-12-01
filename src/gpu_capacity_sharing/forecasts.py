"""Forecast observed five-minute GPU activity from a local Alibaba trace.

The target is the largest of the next three five-minute mean observations.
It is an activity target. It does not measure instantaneous demand, transferable
GPU capacity, or the latency of a workload sharing the device.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


WINDOW_SECONDS = 300
LOOKBACK_WINDOWS = 12
TARGET_WINDOWS = 3
GPU_TOLERANCE = 1e-6
REQUIRED_COLUMNS = (
    "instance_id",
    "time_s",
    "cluster_id",
    "gpu_count",
    "sm_util",
    "gpu_mem_util",
    "samples",
)
MODEL_FEATURES = (
    "latest_observation",
    "activity_lag_1",
    "activity_lag_2",
    "activity_lag_3",
    "activity_mean_3",
    "activity_mean_12",
    "activity_std_12",
    "trailing_max",
    "memory_latest",
    "memory_mean_3",
    "sample_count",
    "time_of_day_sin",
    "time_of_day_cos",
)


def _open_dataset(input_path: Path) -> Any:
    try:
        import pyarrow.dataset as arrow_dataset
    except ImportError as exc:
        raise ImportError(
            "Local Parquet forecasting requires pyarrow. Install the package "
            "dependencies before using the forecast command."
        ) from exc

    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Trace path does not exist: {input_path}")
    dataset = arrow_dataset.dataset(
        str(input_path), format="parquet", exclude_invalid_files=True
    )
    missing = sorted(set(REQUIRED_COLUMNS) - set(dataset.schema.names))
    if missing:
        raise ValueError(
            "Expected the Alibaba weekly instance schema. Missing columns: "
            + ", ".join(missing)
        )
    return dataset


def _timestamp_bounds(dataset: Any) -> tuple[float, float, int]:
    """Scan one column in bounded batches instead of loading the full trace."""
    first_time = np.inf
    last_time = -np.inf
    row_count = 0
    for batch in dataset.scanner(columns=["time_s"], batch_size=131_072).to_batches():
        values = pd.to_numeric(batch.column(0).to_pandas(), errors="coerce")
        finite = values[np.isfinite(values)]
        row_count += len(values)
        if not finite.empty:
            first_time = min(first_time, float(finite.min()))
            last_time = max(last_time, float(finite.max()))
    if not np.isfinite(first_time) or last_time <= first_time:
        raise ValueError("The input needs multiple finite five-minute timestamps.")
    return first_time, last_time, row_count


def _valid_observations(frame: pd.DataFrame) -> pd.Series:
    return (
        np.isfinite(frame["time_s"])
        & np.isfinite(frame["gpu_count"])
        & frame["gpu_count"].between(1 - GPU_TOLERANCE, 1 + GPU_TOLERANCE)
        & frame["sm_util"].between(0, 100)
        & frame["gpu_mem_util"].between(0, 100)
        & np.isfinite(frame["samples"])
        & frame["samples"].gt(0)
        & frame["instance_id"].notna()
        & frame["cluster_id"].notna()
    )


def _numeric_columns(frame: pd.DataFrame) -> pd.DataFrame:
    for name in ("time_s", "gpu_count", "sm_util", "gpu_mem_util", "samples"):
        frame[name] = pd.to_numeric(frame[name], errors="coerce")
    return frame


def _select_training_series(
    dataset: Any, train_boundary: float, max_instances: int
) -> list[dict[str, Any]]:
    """Rank stable series using training rows only, including allocation checks."""
    import pyarrow.dataset as arrow_dataset

    training_filter = arrow_dataset.field("time_s") <= train_boundary - WINDOW_SECONDS
    scanner = dataset.scanner(
        columns=list(REQUIRED_COLUMNS), filter=training_filter, batch_size=131_072
    )
    coverage: dict[tuple[Any, Any], dict[str, Any]] = {}
    for batch in scanner.to_batches():
        frame = _numeric_columns(batch.to_pandas())
        frame["valid_row"] = _valid_observations(frame).astype(int)
        # A missing gpu_count marks an empty placeholder row (the weekly trace
        # repeats some timestamps with all metrics null and samples=1). Those
        # rows are already excluded as invalid observations; only a reported
        # allocation other than one GPU counts as an allocation change.
        frame["invalid_allocation"] = (
            frame["gpu_count"].notna()
            & ~frame["gpu_count"].between(
                1 - GPU_TOLERANCE, 1 + GPU_TOLERANCE
            )
        ).astype(int)
        grouped = frame.groupby(["instance_id", "cluster_id"], sort=False).agg(
            valid_rows=("valid_row", "sum"),
            total_rows=("valid_row", "size"),
            invalid_allocations=("invalid_allocation", "sum"),
            first_time=("time_s", "min"),
            last_time=("time_s", "max"),
        )
        for key, row in grouped.iterrows():
            previous = coverage.get(key)
            if previous is None:
                coverage[key] = {
                    "instance_id": key[0],
                    "cluster_id": key[1],
                    "valid_rows": int(row["valid_rows"]),
                    "total_rows": int(row["total_rows"]),
                    "invalid_allocations": int(row["invalid_allocations"]),
                    "first_time": float(row["first_time"]),
                    "last_time": float(row["last_time"]),
                }
            else:
                previous["valid_rows"] += int(row["valid_rows"])
                previous["total_rows"] += int(row["total_rows"])
                previous["invalid_allocations"] += int(row["invalid_allocations"])
                previous["first_time"] = min(
                    previous["first_time"], float(row["first_time"])
                )
                previous["last_time"] = max(
                    previous["last_time"], float(row["last_time"])
                )
    minimum_rows = LOOKBACK_WINDOWS + TARGET_WINDOWS + 1
    candidates = [
        record
        for record in coverage.values()
        if record["invalid_allocations"] == 0
        and record["valid_rows"] >= minimum_rows
    ]
    candidates.sort(
        key=lambda record: (
            -record["valid_rows"],
            -(record["last_time"] - record["first_time"]),
            str(record["instance_id"]),
            str(record["cluster_id"]),
        )
    )
    return candidates[:max_instances]


def _json_scalar(value: Any) -> Any:
    return value.item() if isinstance(value, np.generic) else value


def _load_selected_series(dataset: Any, selected: list[dict[str, Any]]) -> pd.DataFrame:
    import pyarrow.dataset as arrow_dataset

    selection_filter = None
    for record in selected:
        series_filter = (
            arrow_dataset.field("instance_id")
            == _json_scalar(record["instance_id"])
        ) & (
            arrow_dataset.field("cluster_id")
            == _json_scalar(record["cluster_id"])
        )
        selection_filter = (
            series_filter
            if selection_filter is None
            else selection_filter | series_filter
        )
    batches = dataset.scanner(
        columns=list(REQUIRED_COLUMNS), filter=selection_filter, batch_size=65_536
    ).to_batches()
    frames = [batch.to_pandas() for batch in batches]
    if not frames:
        raise ValueError("The selected training series have no readable observations.")
    return _numeric_columns(pd.concat(frames, ignore_index=True))


def _segment_features(segment: pd.DataFrame) -> pd.DataFrame:
    segment = segment.copy()
    activity = segment["sm_util"]
    segment["feature_available_s"] = segment["time_s"] + WINDOW_SECONDS
    segment["label_end_s"] = (
        segment["feature_available_s"] + TARGET_WINDOWS * WINDOW_SECONDS
    )
    future = pd.concat(
        [activity.shift(-offset) for offset in range(1, TARGET_WINDOWS + 1)], axis=1
    )
    segment["target_peak_15m"] = future.max(axis=1, skipna=False)
    segment["latest_observation"] = activity
    for offset in (1, 2, 3):
        segment[f"activity_lag_{offset}"] = activity.shift(offset)
    segment["activity_mean_3"] = activity.rolling(3, min_periods=3).mean()
    history = activity.rolling(LOOKBACK_WINDOWS, min_periods=LOOKBACK_WINDOWS)
    segment["activity_mean_12"] = history.mean()
    segment["activity_std_12"] = history.std(ddof=0)
    segment["trailing_max"] = history.max()
    segment["memory_latest"] = segment["gpu_mem_util"]
    segment["memory_mean_3"] = segment["gpu_mem_util"].rolling(3, min_periods=3).mean()
    segment["sample_count"] = segment["samples"]
    phase = 2 * np.pi * (segment["feature_available_s"] % 86_400) / 86_400
    segment["time_of_day_sin"] = np.sin(phase)
    segment["time_of_day_cos"] = np.cos(phase)
    return segment.dropna(subset=[*MODEL_FEATURES, "target_peak_15m"])


def prepare_forecast_data(
    input_path: Path, max_instances: int = 20
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read selected local series and construct causal, chronologically split rows.

    Memory use grows with the selected series plus per-series training coverage
    metadata. Only those series are loaded as a complete DataFrame. The scan
    still visits the relevant Parquet row groups, so local processing can take
    time for an unpartitioned full release.
    """
    if max_instances < 1:
        raise ValueError("max_instances must be a positive integer.")
    dataset = _open_dataset(Path(input_path))
    first_time, last_time, input_rows = _timestamp_bounds(dataset)
    first_available = first_time + WINDOW_SECONDS
    last_available = last_time + WINDOW_SECONDS
    elapsed = last_available - first_available
    train_boundary = first_available + 0.6 * elapsed
    validation_boundary = first_available + 0.8 * elapsed
    selected = _select_training_series(dataset, train_boundary, max_instances)
    if not selected:
        raise ValueError(
            "No sufficiently observed instance/cluster series has a stable "
            "one-GPU-equivalent allocation during training."
        )

    raw = _load_selected_series(dataset, selected)
    valid = _valid_observations(raw)
    invalid_rows = int((~valid).sum())
    clean = raw.loc[valid].copy()
    duplicate = clean.duplicated(["instance_id", "cluster_id", "time_s"], keep=False)
    duplicate_rows = int(duplicate.sum())
    clean = clean.loc[~duplicate].sort_values(
        ["instance_id", "cluster_id", "time_s"], kind="stable"
    )

    pieces = []
    gap_count = 0
    for _, series in clean.groupby(["instance_id", "cluster_id"], sort=False):
        differences = series["time_s"].diff()
        breaks = differences.isna() | differences.ne(WINDOW_SECONDS)
        gap_count += int(breaks.sum()) - 1
        for _, segment in series.groupby(breaks.cumsum(), sort=False):
            if len(segment) >= LOOKBACK_WINDOWS + TARGET_WINDOWS:
                pieces.append(_segment_features(segment))
    if not pieces:
        raise ValueError(
            "No selected series contains enough consecutive 300-second windows "
            "for a one-hour lookback and 15-minute target."
        )
    features = pd.concat(pieces, ignore_index=True)
    features["split"] = "test"
    features.loc[features["feature_available_s"] <= validation_boundary, "split"] = (
        "validation"
    )
    features.loc[features["feature_available_s"] <= train_boundary, "split"] = "train"
    crossing_boundary = (
        features["split"].eq("train")
        & features["label_end_s"].gt(train_boundary)
    ) | (
        features["split"].eq("validation")
        & features["label_end_s"].gt(validation_boundary)
    )
    purged_rows = int(crossing_boundary.sum())
    features = features.loc[~crossing_boundary].sort_values(
        ["feature_available_s", "instance_id", "cluster_id"], kind="stable"
    ).reset_index(drop=True)
    split_counts = {name: int(features["split"].eq(name).sum()) for name in (
        "train", "validation", "test"
    )}
    if any(count == 0 for count in split_counts.values()):
        raise ValueError(
            "Train, validation, and test must each retain eligible chronological "
            f"rows after gap checks and label purging. Counts: {split_counts}"
        )
    audit = {
        "input_path": str(Path(input_path).resolve()),
        "input_rows_scanned_for_bounds": input_rows,
        "selected_series_count": len(selected),
        "selection": "training-only valid row coverage, then span, then identifiers",
        "selected_series": [
            {name: _json_scalar(value) for name, value in record.items()}
            for record in selected
        ],
        "selected_raw_rows": len(raw),
        "invalid_selected_rows_removed": invalid_rows,
        "ambiguous_duplicate_rows_removed": duplicate_rows,
        "gaps_or_irregular_intervals": gap_count,
        "incomplete_lookback_or_target_rows_removed": len(clean) - len(features) - purged_rows,
        "boundary_crossing_labels_purged": purged_rows,
        "train_boundary_s": train_boundary,
        "validation_boundary_s": validation_boundary,
        "split_counts": split_counts,
        "target": "maximum of next three five-minute mean SM observations",
        "feature_availability": "window start plus 300 seconds",
        "sample_count_note": "Positive sample counts retained, including incomplete windows.",
        "model_features": list(MODEL_FEATURES),
        "limitations": [
            "Five-minute means do not reveal instantaneous utilization spikes.",
            "One GPU equivalent does not identify an exclusive physical GPU.",
            "Activity forecasts do not establish safe concurrent capacity or latency.",
            "Series selection uses training row counts, which may include duplicates before audit.",
        ],
    }
    return features, audit


def _forecast_metrics(
    actual: np.ndarray, prediction: np.ndarray, quantile: float
) -> dict[str, float]:
    residual = actual - prediction
    exceedance = np.maximum(residual, 0)
    return {
        "pinball_loss": float(np.mean(np.maximum(quantile * residual, (quantile - 1) * residual))),
        "coverage": float(np.mean(actual <= prediction)),
        "exceedance_rate": float(np.mean(actual > prediction)),
        "mean_exceedance_percentage_points": float(np.mean(exceedance)),
        "max_exceedance_percentage_points": float(np.max(exceedance)),
        "mean_identified_headroom_fraction": float(np.mean((100 - prediction) / 100)),
        "mean_absolute_error": float(np.mean(np.abs(residual))),
    }


def run_forecast_experiment(
    input_path: Path,
    output_dir: Path,
    max_instances: int = 20,
    quantile: float = 0.95,
) -> dict[str, Any]:
    """Fit one quantile model and write held-out forecasts and metrics locally."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    if not 0 < quantile < 1:
        raise ValueError("quantile must lie strictly between zero and one.")
    features, audit = prepare_forecast_data(input_path, max_instances=max_instances)
    training = features.loc[features["split"].eq("train")]
    model = HistGradientBoostingRegressor(
        loss="quantile",
        quantile=quantile,
        learning_rate=0.08,
        max_iter=150,
        max_leaf_nodes=15,
        min_samples_leaf=20,
        early_stopping=False,
        random_state=0,
    )
    model.fit(training[list(MODEL_FEATURES)], training["target_peak_15m"])

    evaluation = features.loc[features["split"].ne("train")].copy()
    evaluation["quantile_model"] = np.clip(
        model.predict(evaluation[list(MODEL_FEATURES)]), 0, 100
    )
    metrics = []
    methods = ("latest_observation", "trailing_max", "quantile_model")
    for split, frame in evaluation.groupby("split", sort=True):
        actual = frame["target_peak_15m"].to_numpy(dtype=float)
        for method in methods:
            metrics.append({
                "split": split,
                "method": method,
                "rows": len(frame),
                "quantile": quantile,
                **_forecast_metrics(actual, frame[method].to_numpy(dtype=float), quantile),
            })

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metric_path = output_dir / "forecast_metrics.csv"
    prediction_path = output_dir / "forecast_predictions.parquet"
    prediction_csv_path = output_dir / "forecast_predictions.csv"
    audit_path = output_dir / "forecast_audit.json"
    pd.DataFrame(metrics).to_csv(metric_path, index=False)
    output_columns = [
        "instance_id", "cluster_id", "time_s", "feature_available_s", "label_end_s",
        "split", "gpu_count", "samples", "target_peak_15m", *methods,
    ]
    evaluation[output_columns].to_parquet(prediction_path, index=False)
    evaluation[output_columns].to_csv(prediction_csv_path, index=False)
    audit["quantile"] = quantile
    audit["model"] = "HistGradientBoostingRegressor with fixed hyperparameters"
    audit["validation_use"] = "Reporting only; no hyperparameter or buffer tuning."
    audit["baseline_note"] = (
        "Latest-observation and trailing-max baselines are direct heuristic upper "
        "estimates, without quantile calibration."
    )
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return {
        "status": "completed",
        "quantile": quantile,
        "split_counts": audit["split_counts"],
        "metrics": metrics,
        "audit": audit,
        "outputs": {
            "metrics": str(metric_path.resolve()),
            "predictions_parquet": str(prediction_path.resolve()),
            "predictions_csv": str(prediction_csv_path.resolve()),
            "audit": str(audit_path.resolve()),
        },
    }

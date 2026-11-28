"""Predict shared throughput, holding out complete unordered workload pairs."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

CATEGORICAL_FEATURES = ["primary_workload", "secondary_workload"]
NUMERIC_FEATURES = ["primary_share_pct", "secondary_share_pct", "primary_solo_throughput", "secondary_solo_throughput"]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def split_pairs(frame: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    if frame["pair_group"].nunique() < 6:
        raise ValueError("At least six independent pair groups are required for three-way splitting.")
    result = frame.reset_index(drop=True).copy()
    splitter = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed)
    development, test = next(splitter.split(result, groups=result["pair_group"]))
    validation_splitter = GroupShuffleSplit(n_splits=1, test_size=.25, random_state=seed + 1)
    _, validation_local = next(validation_splitter.split(result.iloc[development], groups=result.iloc[development]["pair_group"]))
    result["split"] = "train"
    result.loc[development[validation_local], "split"] = "validation"
    result.loc[test, "split"] = "test"
    return result


def _pipeline(seed: int):
    preprocessing = ColumnTransformer([
        ("workload", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ("numeric", "passthrough", NUMERIC_FEATURES),
    ])
    return make_pipeline(preprocessing, RandomForestRegressor(
        n_estimators=200, max_depth=10, min_samples_leaf=3, random_state=seed, n_jobs=1,
    ))


def train_interference_model(measurements: pd.DataFrame, output_dir: Path, seed: int = 42) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions = split_pairs(measurements, seed)
    train = predictions.loc[predictions["split"].eq("train")]
    validation = predictions.loc[predictions["split"].eq("validation")]
    primary_model, secondary_model = _pipeline(seed), _pipeline(seed + 1)
    primary_model.fit(train[FEATURES], train["primary_retention"])
    secondary_model.fit(train[FEATURES], train["secondary_retention"])
    predictions["predicted_primary_retention"] = np.maximum(0, primary_model.predict(predictions[FEATURES]))
    predictions["predicted_secondary_retention"] = np.maximum(0, secondary_model.predict(predictions[FEATURES]))
    validation_predictions = predictions.loc[validation.index]
    overestimate = validation_predictions["predicted_primary_retention"] - validation_predictions["primary_retention"]
    safety_margin = max(0.0, float(np.quantile(overestimate, .90, method="higher")))
    predictions["primary_retention_lower"] = np.maximum(0, predictions["predicted_primary_retention"] - safety_margin)
    predictions["decision_primary_throughput"] = predictions["primary_retention_lower"] * predictions["primary_solo_throughput"]
    predictions["decision_secondary_throughput"] = predictions["predicted_secondary_retention"] * predictions["secondary_solo_throughput"]
    predictions["naive_primary_retention"] = predictions["primary_share_pct"] / 100
    predictions["naive_secondary_retention"] = predictions["secondary_share_pct"] / 100
    metrics = []
    for split in ("validation", "test"):
        rows = predictions.loc[predictions["split"].eq(split)]
        for model, primary_column, secondary_column in (
            ("linear_share_baseline", "naive_primary_retention", "naive_secondary_retention"),
            ("random_forest", "predicted_primary_retention", "predicted_secondary_retention"),
        ):
            metrics.append({
                "split": split, "model": model, "conditions": len(rows),
                "pair_groups": int(rows["pair_group"].nunique()),
                "primary_retention_mae": float(mean_absolute_error(rows["primary_retention"], rows[primary_column])),
                "secondary_retention_mae": float(mean_absolute_error(rows["secondary_retention"], rows[secondary_column])),
            })
    pd.DataFrame(metrics).to_csv(output_dir / "model_metrics.csv", index=False)
    predictions.to_csv(output_dir / "sharing_predictions.csv", index=False)
    joblib.dump({"primary_model": primary_model, "secondary_model": secondary_model,
                 "safety_margin": safety_margin, "features": FEATURES}, output_dir / "sharing_models.joblib")
    test_rows = predictions.loc[predictions["split"].eq("test")]
    summary = {
        "seed": seed, "features": FEATURES, "metrics": metrics,
        "data_quality_screen": measurements.attrs.get("quality_screen", {}),
        "split_conditions": predictions.groupby("split").size().to_dict(),
        "split_pair_groups": predictions.groupby("split")["pair_group"].nunique().to_dict(),
        "primary_retention_safety_margin": safety_margin,
        "test_lower_estimate_coverage": float((test_rows["primary_retention"] >= test_rows["primary_retention_lower"]).mean()),
        "safety_margin_definition": "90th percentile of validation overestimation residuals; empirical calibration, not a guarantee",
    }
    (output_dir / "model_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary

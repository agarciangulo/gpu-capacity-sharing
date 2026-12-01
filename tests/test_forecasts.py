"""Exercise causal feature construction and gaps in observed telemetry."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gpu_capacity_sharing.forecasts import MODEL_FEATURES, _segment_features, prepare_forecast_data


def telemetry(count=160):
    return pd.DataFrame({
        "instance_id": ["instance-a"] * count,
        "cluster_id": ["cluster-a"] * count,
        "time_s": np.arange(count) * 300,
        "gpu_count": np.ones(count),
        "sm_util": np.arange(count) % 80,
        "gpu_mem_util": np.full(count, 40.0),
        "samples": np.full(count, 15),
    })


class CausalFeatureTests(unittest.TestCase):
    def test_target_and_availability_follow_observation_windows(self):
        features = _segment_features(telemetry())
        row = features.loc[features["time_s"].eq(20 * 300)].iloc[0]
        self.assertEqual(row["feature_available_s"], 21 * 300)
        self.assertEqual(row["label_end_s"], 24 * 300)
        self.assertEqual(row["target_peak_15m"], 23)
        self.assertEqual(row["activity_lag_1"], 19)
        self.assertEqual(row["activity_mean_3"], 19)
        self.assertEqual(row["trailing_max"], 20)

    def test_changing_future_observations_cannot_change_current_features(self):
        original = telemetry()
        changed = original.copy()
        changed.loc[changed["time_s"] > 60 * 300, ["sm_util", "gpu_mem_util"]] = 99
        before = _segment_features(original).set_index("time_s")
        after = _segment_features(changed).set_index("time_s")
        pd.testing.assert_series_equal(
            before.loc[60 * 300, list(MODEL_FEATURES)],
            after.loc[60 * 300, list(MODEL_FEATURES)],
        )
        self.assertNotEqual(before.loc[60 * 300, "target_peak_15m"],
                            after.loc[60 * 300, "target_peak_15m"])


@unittest.skipUnless(importlib.util.find_spec("pyarrow"), "pyarrow is required for local Parquet tests")
class ParquetPreparationTests(unittest.TestCase):
    def prepare(self, frame):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "telemetry.parquet"
            frame.to_parquet(path, index=False)
            return prepare_forecast_data(path, max_instances=1)

    def test_future_labels_do_not_cross_training_or_validation_boundary(self):
        features, audit = self.prepare(telemetry())
        training = features.loc[features["split"].eq("train")]
        validation = features.loc[features["split"].eq("validation")]
        testing = features.loc[features["split"].eq("test")]
        self.assertTrue((training["label_end_s"] <= audit["train_boundary_s"]).all())
        self.assertTrue((validation["label_end_s"] <= audit["validation_boundary_s"]).all())
        self.assertGreater(validation["feature_available_s"].min(), audit["train_boundary_s"])
        self.assertGreater(testing["feature_available_s"].min(), audit["validation_boundary_s"])
        self.assertGreater(audit["boundary_crossing_labels_purged"], 0)

    def test_missing_window_creates_gap_instead_of_zero_filled_history(self):
        frame = telemetry().drop(index=50)
        features, audit = self.prepare(frame)
        self.assertEqual(audit["gaps_or_irregular_intervals"], 1)
        # Any feature whose 12 observations or next 3 labels would include the
        # missing window must be unavailable.
        forbidden = features["time_s"].between(47 * 300, 61 * 300)
        self.assertFalse(forbidden.any())
        self.assertTrue(features["time_s"].eq(46 * 300).any())
        self.assertTrue(features["time_s"].eq(62 * 300).any())

    def test_ambiguous_duplicates_are_removed_and_break_the_sequence(self):
        frame = telemetry()
        frame = pd.concat([frame, frame.loc[[50]]], ignore_index=True)
        features, audit = self.prepare(frame)
        self.assertEqual(audit["ambiguous_duplicate_rows_removed"], 2)
        self.assertFalse(features["time_s"].between(47 * 300, 61 * 300).any())

    def test_series_selection_uses_training_coverage(self):
        frame = telemetry()
        future_only = pd.concat([frame.tail(30)] * 8, ignore_index=True)
        future_only["instance_id"] = "future-only"
        features, audit = self.prepare(pd.concat([frame, future_only], ignore_index=True))
        self.assertEqual(audit["selected_series_count"], 1)
        self.assertEqual(audit["selected_series"][0]["instance_id"], "instance-a")
        self.assertEqual(set(features["instance_id"]), {"instance-a"})

    def placeholder_row(self, frame, index):
        """The Alibaba week trace repeats some timestamps with an all-null row and samples=1."""
        row = frame.loc[[index]].copy()
        row[["gpu_count", "sm_util", "gpu_mem_util"]] = np.nan
        row["samples"] = 1
        return row

    def test_null_placeholder_row_is_not_an_allocation_change(self):
        frame = telemetry()
        shorter = telemetry().drop(index=range(5))
        shorter["instance_id"] = "instance-b"
        placeholder = self.placeholder_row(frame, 50)
        features, audit = self.prepare(pd.concat([frame, placeholder, shorter], ignore_index=True))
        self.assertEqual(audit["selected_series"][0]["instance_id"], "instance-a")
        self.assertEqual(audit["invalid_selected_rows_removed"], 1)
        self.assertEqual(audit["ambiguous_duplicate_rows_removed"], 0)
        self.assertEqual(audit["gaps_or_irregular_intervals"], 0)
        self.assertTrue(features["time_s"].eq(50 * 300).any())

    def test_real_allocation_change_still_excludes_series(self):
        frame = telemetry()
        frame.loc[50, "gpu_count"] = 2.0
        shorter = telemetry().drop(index=range(5))
        shorter["instance_id"] = "instance-b"
        _, audit = self.prepare(pd.concat([frame, shorter], ignore_index=True))
        self.assertEqual(audit["selected_series"][0]["instance_id"], "instance-b")

    def test_zero_sample_window_is_unobserved(self):
        frame = telemetry()
        frame.loc[50, "samples"] = 0
        features, audit = self.prepare(frame)
        self.assertEqual(audit["invalid_selected_rows_removed"], 1)
        self.assertFalse(features["time_s"].between(47 * 300, 61 * 300).any())


if __name__ == "__main__":
    unittest.main()

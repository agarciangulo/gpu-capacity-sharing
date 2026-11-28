"""Verify measurement lineage, missingness, and unsafe tuple handling."""

from __future__ import annotations

import csv
from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gpu_capacity_sharing.data import (
    BASELINE_FILE,
    SHARING_FILE,
    load_measurements,
    parse_throughput_pair,
    screen_measurements,
)


class TupleParsingTests(unittest.TestCase):
    def test_valid_pair_preserves_primary_secondary_order(self):
        self.assertEqual(parse_throughput_pair("(13, 7.5)"), (13.0, 7.5))

    def test_missing_member_does_not_become_zero(self):
        for value in ("(None, None)", "(13, None)", "(None, 7)", "", None):
            with self.subTest(value=value):
                self.assertIsNone(parse_throughput_pair(value))

    def test_invalid_or_nonpositive_measurements_raise(self):
        invalid = ("(0, 1)", "(-1, 2)", "(True, 2)", "('3', 4)",
                   "[3, 4]", "(1, 2, 3)", "(1e309, 2)")
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_throughput_pair(value)

    def test_python_code_is_rejected_as_data(self):
        with self.assertRaises(ValueError):
            parse_throughput_pair("__import__('os').getcwd()")


class MeasurementLoadingTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.directory = Path(self.temporary_directory.name)

    def write_sources(self, rows=None, primary_baseline=10, secondary_baseline=20):
        columns = ["workload1", "workload2", "(LS80, BE20)",
                   "(LS90, BE10)", "(LS100, BE100)"]
        if rows is None:
            rows = [["primary", "secondary", "(None, None)", "(12, 4)", "(9, 8)"]]
        with (self.directory / SHARING_FILE).open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(columns)
            writer.writerows(rows)
        with (self.directory / BASELINE_FILE).open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["workload", "100"])
            writer.writerows([
                ["primary", primary_baseline], ["secondary", secondary_baseline]
            ])

    def test_missing_and_oversubscribed_conditions_are_excluded(self):
        self.write_sources()
        measurements, audit = load_measurements(self.directory)
        self.assertEqual(len(measurements), 1)
        row = measurements.iloc[0]
        self.assertEqual(row["primary_share_pct"], 90)
        self.assertEqual(row["secondary_share_pct"], 10)
        self.assertEqual(row["primary_throughput"], 12)
        self.assertEqual(row["secondary_throughput"], 4)
        self.assertAlmostEqual(row["primary_retention"], 1.2)
        self.assertAlmostEqual(row["secondary_retention"], 0.2)
        self.assertEqual(audit["missing_complementary_cells"], 1)
        self.assertEqual(audit["excluded_oversubscribed_conditions"], 1)
        self.assertEqual(audit["primary_retention_above_one"], 1)
        self.assertEqual(len(audit["sources"]), 2)
        self.assertTrue(all(len(source["sha256"]) == 64 for source in audit["sources"]))

    def test_reverse_orientation_stays_in_same_split_group(self):
        self.write_sources(rows=[
            ["primary", "secondary", "(8, 4)", "(None, None)", "(None, None)"],
            ["secondary", "primary", "(16, 2)", "(None, None)", "(None, None)"],
        ])
        measurements, audit = load_measurements(self.directory)
        self.assertEqual(len(measurements), 2)
        self.assertEqual(measurements["pair_group"].nunique(), 1)
        self.assertEqual(audit["unordered_pair_groups"], 1)

    def test_missing_or_zero_solo_baseline_fails_explicitly(self):
        for baseline in ("", 0):
            with self.subTest(baseline=baseline):
                self.write_sources(primary_baseline=baseline)
                with self.assertRaisesRegex(ValueError, "positive 100% solo baseline"):
                    load_measurements(self.directory)

    def test_repeated_experimental_condition_requires_reconciliation(self):
        duplicate = ["primary", "secondary", "(8, 4)", "(None, None)", "(None, None)"]
        self.write_sources(rows=[duplicate, duplicate])
        with self.assertRaisesRegex(ValueError, "Duplicate experimental conditions"):
            load_measurements(self.directory)

    def test_duplicate_solo_baseline_does_not_silently_choose_one(self):
        self.write_sources()
        with (self.directory / BASELINE_FILE).open("a", newline="") as handle:
            csv.writer(handle).writerow(["primary", 100])
        with self.assertRaisesRegex(ValueError, "identifiers must be unique"):
            load_measurements(self.directory)


class QualityScreenTests(unittest.TestCase):
    def measurements(self):
        return pd.DataFrame({
            "measurement_id": [0, 1, 2, 3],
            "primary_retention": [1.17, 1.26, 0.9, 1.25],
            "secondary_retention": [0.9, 0.9, 2.0, 1.25],
            "primary_throughput": [117.0, 126.0, 90.0, 125.0],
            "secondary_throughput": [90.0, 90.0, 200.0, 125.0],
        })

    def test_both_roles_are_screened_and_boundary_is_retained(self):
        accepted, quarantine = screen_measurements(self.measurements(), max_retention=1.25)
        self.assertEqual(set(accepted["measurement_id"]), {0, 3})
        self.assertEqual(set(quarantine["measurement_id"]), {1, 2})
        self.assertEqual(len(accepted) + len(quarantine), 4)
        self.assertTrue(quarantine["review_reason"].astype(str).str.len().gt(0).all())
        self.assertIn("quality_screen", accepted.attrs)

    def test_valid_above_solo_measurement_is_preserved_without_clamping(self):
        accepted, _ = screen_measurements(self.measurements(), max_retention=1.25)
        retained = accepted.loc[accepted["measurement_id"].eq(0)].iloc[0]
        self.assertEqual(retained["primary_retention"], 1.17)
        self.assertEqual(retained["primary_throughput"], 117.0)

    def test_screening_keeps_raw_evidence_unchanged(self):
        raw = self.measurements()
        original = raw.copy(deep=True)
        accepted, quarantine = screen_measurements(raw, max_retention=1.25)
        pd.testing.assert_frame_equal(raw, original)
        self.assertNotIn("quality_screen", raw.attrs)
        accepted.loc[:, "primary_throughput"] = 0.0
        quarantine.loc[:, "primary_throughput"] = 0.0
        pd.testing.assert_frame_equal(raw, original)

    def test_nonfinite_or_below_one_thresholds_raise(self):
        for threshold in (float("nan"), float("inf"), -float("inf"), 0.99, -1.0):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                screen_measurements(self.measurements(), max_retention=threshold)


if __name__ == "__main__":
    unittest.main()

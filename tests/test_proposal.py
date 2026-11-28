"""Latency table and the three proposal policies."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gpu_capacity_sharing.igniter import eligible_configurations, load_sharing_table
from gpu_capacity_sharing.policies import choose_secondary_share, nonoverlapping_decisions, run_sharing_policies


def predictions(rows):
    frame = pd.DataFrame(rows)
    frame["split"] = "test"
    frame["cluster_id"] = "cluster-a"
    frame["instance_id"] = "instance-a"
    return frame


class SharingTableTests(unittest.TestCase):
    def test_published_pair_is_complementary(self):
        table = load_sharing_table()
        self.assertEqual(len(table), 4)
        self.assertTrue((table["primary_share_pct"] + table["secondary_share_pct"] == 100).all())
        self.assertEqual(table["primary_workload"].unique().tolist(), ["VGG-19"])
        self.assertEqual(table["secondary_workload"].unique().tolist(), ["SSD"])

    def test_twenty_millisecond_target_rejects_the_smallest_primary_share(self):
        table = load_sharing_table()
        eligible = eligible_configurations(table, 20)
        self.assertEqual(eligible["primary_share_pct"].tolist(), [40, 60, 80])
        self.assertEqual(eligible_configurations(table, 30)["primary_share_pct"].tolist(), [20, 40, 60, 80])


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.table = load_sharing_table()
        self.eligible = eligible_configurations(self.table, 20)

    def test_forecast_offers_the_largest_share_that_survives_the_latency_target(self):
        share, reason = choose_secondary_share(
            "forecast_sharing", 25, 25, self.eligible, 20, 60, 10,
        )
        self.assertEqual(share, 60)
        self.assertEqual(reason, "largest_safe_share_under_forecast")

    def test_later_peak_does_not_change_the_offered_share(self):
        calm = {"time_s": 0, "latest_observation": 25, "trailing_max": 30,
                "quantile_model": 25, "target_peak_15m": 30}
        spike = dict(calm, target_peak_15m=95)
        with tempfile.TemporaryDirectory() as directory:
            calm_summary = run_sharing_policies(predictions([calm]), Path(directory) / "calm")
            spike_summary = run_sharing_policies(predictions([spike]), Path(directory) / "spike")
        calm_metrics = {row["policy"]: row for row in calm_summary["metrics"]}
        spike_metrics = {row["policy"]: row for row in spike_summary["metrics"]}
        self.assertEqual(calm_metrics["forecast_sharing"]["offered_gpu_hours"],
                         spike_metrics["forecast_sharing"]["offered_gpu_hours"])
        self.assertEqual(calm_metrics["forecast_sharing"]["throttling_events"], 0)
        self.assertEqual(spike_metrics["forecast_sharing"]["throttling_events"], 1)
        self.assertEqual(spike_metrics["forecast_sharing"]["primary_latency_violations"], 0)

    def test_fixed_policy_uses_the_threshold_and_the_latency_table(self):
        offered, reason = choose_secondary_share("fixed_sharing", 50, 50, self.eligible, 20, 60, 10)
        blocked, blocked_reason = choose_secondary_share("fixed_sharing", 75, 50, self.eligible, 20, 60, 10)
        unsafe, unsafe_reason = choose_secondary_share(
            "fixed_sharing", 50, 50, eligible_configurations(self.table, 20), 80, 60, 10,
        )
        self.assertEqual((offered, reason), (20, "predetermined_share"))
        self.assertEqual((blocked, blocked_reason), (0, "recent_utilization_above_threshold"))
        self.assertEqual((unsafe, unsafe_reason), (0, "predetermined_share_misses_latency_target"))

    def test_decision_rows_cover_distinct_fifteen_minute_horizons(self):
        frame = predictions([
            {"time_s": step, "latest_observation": 10, "trailing_max": 10,
             "quantile_model": 10, "target_peak_15m": 10}
            for step in range(0, 1500, 300)
        ])
        kept = nonoverlapping_decisions(frame)
        self.assertEqual(kept["time_s"].tolist(), [0, 900])

    def test_contribution_prices_delivered_time_and_charges_for_the_allocation(self):
        row = {"time_s": 0, "latest_observation": 10, "trailing_max": 10,
               "quantile_model": 75, "target_peak_15m": 10}
        with tempfile.TemporaryDirectory() as directory:
            summary = run_sharing_policies(predictions([row]), Path(directory))
        metrics = {item["policy"]: item for item in summary["metrics"]}
        self.assertEqual(metrics["exclusive"]["contribution"], 0)
        self.assertAlmostEqual(metrics["fixed_sharing"]["offered_gpu_hours"], 0.05)
        self.assertAlmostEqual(metrics["fixed_sharing"]["contribution"], 0.0475)
        self.assertEqual(metrics["fixed_sharing"]["secondary_slo_misses"], 1)
        self.assertEqual(metrics["forecast_sharing"]["intervals_shared"], 0)

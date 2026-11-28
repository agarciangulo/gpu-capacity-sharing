"""Check allocation decisions against an independent exhaustive oracle."""

from __future__ import annotations

import itertools
from pathlib import Path
import random
import sys
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gpu_capacity_sharing.optimizer import solve_allocation


def candidate(candidate_id, gpu_id, job_id, secondary_rate, primary_rate=100.0,
              secondary_share=50.0):
    return {
        "candidate_id": candidate_id,
        "gpu_id": gpu_id,
        "job_id": job_id,
        "primary_share_pct": 100.0 - secondary_share,
        "secondary_share_pct": secondary_share,
        "primary_throughput": primary_rate,
        "secondary_throughput": secondary_rate,
        "primary_solo_throughput": 100.0,
    }


def exhaustive_objective(candidates, jobs, gamma=0.95, interval_seconds=1.0,
                         cost_per_gpu_hour=0.0, admission_cost=0.0):
    """Enumerate feasible actions without calling the production optimizer."""
    jobs_by_id = {row["job_id"]: row for row in jobs.to_dict("records")}
    records = candidates.to_dict("records")
    best = 0.0
    for flags in itertools.product((False, True), repeat=len(records)):
        chosen = [row for row, selected in zip(records, flags) if selected]
        if len({row["gpu_id"] for row in chosen}) != len(chosen):
            continue
        if len({row["job_id"] for row in chosen}) != len(chosen):
            continue
        if any(row["primary_throughput"] < gamma * row["primary_solo_throughput"]
               for row in chosen):
            continue
        profit = 0.0
        for row in chosen:
            job = jobs_by_id[row["job_id"]]
            delivered = min(row["secondary_throughput"] * interval_seconds,
                            job["demand_items"])
            profit += delivered * job["value_per_item"]
            profit -= (row["secondary_share_pct"] / 100.0
                       * interval_seconds / 3600.0 * cost_per_gpu_hour)
            profit -= admission_cost
        best = max(best, profit)
    return best


class AllocationTests(unittest.TestCase):
    def assert_valid_solution(self, result, jobs, gamma, interval_seconds):
        self.assertTrue(result["optimal"], result.get("solver_status"))
        selected = result["selected"]
        self.assertIsInstance(selected, pd.DataFrame)
        if selected.empty:
            return
        self.assertFalse(selected["gpu_id"].duplicated().any())
        self.assertFalse(selected["job_id"].duplicated().any())
        self.assertTrue((selected["primary_throughput"] + 1e-8
                         >= gamma * selected["primary_solo_throughput"]).all())
        self.assertTrue((selected["delivered_items"] >= -1e-8).all())
        self.assertTrue((selected["delivered_items"]
                         <= selected["secondary_throughput"] * interval_seconds
                         + 1e-7).all())
        limits = jobs.set_index("job_id")["demand_items"]
        for job_id, delivered in selected.groupby("job_id")["delivered_items"].sum().items():
            self.assertLessEqual(delivered, limits.loc[job_id] + 1e-7)

    def test_global_assignment_beats_greedy_choice(self):
        choices = pd.DataFrame([
            candidate("ax", "a", "x", 10),
            candidate("ay", "a", "y", 9),
            candidate("bx", "b", "x", 8),
            candidate("by", "b", "y", 1),
        ])
        jobs = pd.DataFrame([
            {"job_id": "x", "demand_items": 10, "value_per_item": 1},
            {"job_id": "y", "demand_items": 9, "value_per_item": 1},
        ])
        result = solve_allocation(choices, jobs, interval_seconds=1)
        self.assertAlmostEqual(result["objective"], 17.0, places=6)
        self.assertEqual(set(result["selected"]["candidate_id"]), {"ay", "bx"})
        self.assert_valid_solution(result, jobs, 0.95, 1)

    def test_delivery_is_capped_by_customer_demand(self):
        choices = pd.DataFrame([candidate("fast", "gpu", "job", 100)])
        jobs = pd.DataFrame([
            {"job_id": "job", "demand_items": 7, "value_per_item": 3}
        ])
        result = solve_allocation(choices, jobs, interval_seconds=10)
        self.assertAlmostEqual(result["objective"], 21.0)
        self.assertAlmostEqual(result["selected"]["delivered_items"].sum(), 7.0)
        self.assert_valid_solution(result, jobs, 0.95, 10)

    def test_primary_floor_excludes_profitable_but_unsafe_candidate(self):
        choices = pd.DataFrame([
            candidate("unsafe", "gpu", "job", 100, primary_rate=94.999),
            candidate("boundary", "gpu", "job", 2, primary_rate=95.0),
        ])
        jobs = pd.DataFrame([
            {"job_id": "job", "demand_items": 100, "value_per_item": 1}
        ])
        result = solve_allocation(choices, jobs, gamma=0.95, interval_seconds=1)
        self.assertEqual(set(result["selected"]["candidate_id"]), {"boundary"})
        self.assertAlmostEqual(result["objective"], 2.0)

    def test_one_job_cannot_be_assigned_to_two_gpus(self):
        choices = pd.DataFrame([
            candidate("a", "gpu-a", "job", 10),
            candidate("b", "gpu-b", "job", 9),
        ])
        jobs = pd.DataFrame([
            {"job_id": "job", "demand_items": 100, "value_per_item": 1}
        ])
        result = solve_allocation(choices, jobs, interval_seconds=1)
        self.assertAlmostEqual(result["objective"], 10.0)
        self.assertEqual(len(result["selected"]), 1)

    def test_idle_is_feasible_when_every_sharing_choice_fails_primary_floor(self):
        choices = pd.DataFrame([candidate("unsafe", "gpu", "job", 100, 50)])
        jobs = pd.DataFrame([
            {"job_id": "job", "demand_items": 100, "value_per_item": 1}
        ])
        result = solve_allocation(choices, jobs, interval_seconds=1)
        self.assertTrue(result["selected"].empty)
        self.assertAlmostEqual(result["objective"], 0.0)
        self.assertTrue(result["optimal"])

    def test_admission_and_gpu_share_costs_use_correct_units(self):
        choices = pd.DataFrame([
            candidate("choice", "gpu", "job", 1, secondary_share=25)
        ])
        jobs = pd.DataFrame([
            {"job_id": "job", "demand_items": 10000, "value_per_item": 0.5}
        ])
        result = solve_allocation(choices, jobs, interval_seconds=3600,
                                  cost_per_gpu_hour=5, admission_cost=3)
        self.assertAlmostEqual(result["objective"], 1800 - 1.25 - 3, places=6)

    def test_unprofitable_admission_is_rejected(self):
        choices = pd.DataFrame([candidate("choice", "gpu", "job", 1)])
        jobs = pd.DataFrame([
            {"job_id": "job", "demand_items": 1, "value_per_item": 1}
        ])
        result = solve_allocation(choices, jobs, interval_seconds=1, admission_cost=2)
        self.assertTrue(result["selected"].empty)
        self.assertAlmostEqual(result["objective"], 0.0)

    def test_zero_demand_cannot_generate_revenue(self):
        choices = pd.DataFrame([candidate("choice", "gpu", "job", 100)])
        jobs = pd.DataFrame([
            {"job_id": "job", "demand_items": 0, "value_per_item": 1}
        ])
        result = solve_allocation(choices, jobs, interval_seconds=300)
        self.assertAlmostEqual(result["objective"], 0.0)
        if not result["selected"].empty:
            self.assertAlmostEqual(result["selected"]["delivered_items"].sum(), 0.0)

    def test_small_random_instances_match_exhaustive_oracle(self):
        rng = random.Random(8147)
        for example in range(15):
            jobs = pd.DataFrame([
                {"job_id": job, "demand_items": rng.randint(0, 15),
                 "value_per_item": rng.choice((0.5, 1.0, 2.0))}
                for job in ("x", "y", "z")
            ])
            choices = pd.DataFrame([
                candidate(f"{gpu}-{job}", gpu, job, rng.randint(1, 10),
                          primary_rate=rng.choice((90, 95, 100)),
                          secondary_share=rng.choice((10, 50, 90)))
                for gpu in ("a", "b") for job in ("x", "y", "z")
            ])
            kwargs = {"gamma": 0.95, "interval_seconds": 2,
                      "cost_per_gpu_hour": 1.0, "admission_cost": 0.2}
            with self.subTest(example=example):
                expected = exhaustive_objective(choices, jobs, **kwargs)
                result = solve_allocation(choices, jobs, **kwargs)
                self.assertAlmostEqual(result["objective"], expected, places=6)
                self.assert_valid_solution(result, jobs, 0.95, 2)


if __name__ == "__main__":
    unittest.main()

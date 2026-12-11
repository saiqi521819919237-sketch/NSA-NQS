from __future__ import annotations

import math
import unittest

from competition_107.build_107_report import (
    all_finite,
    benchmark_passed,
    lattice_sites,
    model_sync_ok,
    nonfinite_event_count,
    platform_runtime_passed,
)


class ReportContractTests(unittest.TestCase):
    def test_lattice_sites_is_inferred_from_energy_pair(self) -> None:
        history = [{"energy": -6.0, "energy_per_site": -0.375}]
        self.assertEqual(lattice_sites(history, {}), 16)

    def test_nonfinite_values_fail(self) -> None:
        self.assertFalse(all_finite({"energy": math.nan}))
        self.assertFalse(all_finite([1.0, math.inf]))

    def test_model_divergence_fails(self) -> None:
        history = [
            {"distributed_training": {"model_max_abs_difference": 0.0}},
            {"distributed_training": {"model_max_abs_difference": 1e-7}},
        ]
        passed, maximum = model_sync_ok(history)
        self.assertFalse(passed)
        self.assertEqual(maximum, 1e-7)

    def test_nonfinite_event_names_are_counted(self) -> None:
        events = {
            "counts": {
                "GRADIENT_NONFINITE": 2,
                "PHYSICAL_VARIANCE_EXACT_FALLBACK": 3,
            }
        }
        self.assertEqual(nonfinite_event_count(events), 2)

    def test_benchmark_contract_accepts_valid_json(self) -> None:
        payload = {
            "exact": {
                "sector_dimension": 36,
                "ground_residual_norm": 1e-14,
                "hermiticity_max_abs": 0.0,
            },
            "initialized_model": {
                "sector_dimension": 36,
                "variational_bound_ok": True,
                "local_energy_identity_abs_error": 1e-15,
                "imaginary_energy_abs": 0.0,
            },
        }
        import json

        self.assertTrue(benchmark_passed(json.dumps(payload)))

    def test_benchmark_contract_rejects_misleading_pass_text(self) -> None:
        self.assertFalse(benchmark_passed("PASS"))

    def test_benchmark_contract_rejects_large_residual(self) -> None:
        payload = {
            "exact": {
                "sector_dimension": 36,
                "ground_residual_norm": 1e-3,
                "hermiticity_max_abs": 0.0,
            },
            "initialized_model": {
                "sector_dimension": 36,
                "variational_bound_ok": True,
                "local_energy_identity_abs_error": 1e-15,
                "imaginary_energy_abs": 0.0,
            },
        }
        import json

        self.assertFalse(benchmark_passed(json.dumps(payload)))

    def test_real_partition_rejects_cpu_runtime(self) -> None:
        runtime = {
            "python": "3.10",
            "torch": "2.8",
            "device": "cpu",
            "cuda": None,
            "device_name": "cpu",
            "slurm_job_id": "123",
        }
        self.assertFalse(
            platform_runtime_passed(runtime, "P107-RTX5090", "123")
        )

    def test_real_partition_requires_matching_slurm_job(self) -> None:
        runtime = {
            "python": "3.10",
            "torch": "2.8",
            "device": "cuda",
            "cuda": "12.8",
            "device_name": "NVIDIA RTX 5090",
            "slurm_job_id": "123",
        }
        self.assertTrue(
            platform_runtime_passed(runtime, "P107-RTX5090", "123")
        )
        self.assertFalse(
            platform_runtime_passed(runtime, "P107-RTX5090", "124")
        )


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import json
import copy
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

from nsanqs.paired_evidence import (
    build_paired_nsa_evidence,
    file_sha256,
    write_strict_json,
)
from nsanqs.release import (
    CHECKPOINT_SCHEMA_VERSION,
    PREFLIGHT_REPORT_SCHEMA_VERSION,
    RELEASE_ID,
    release_contract,
)
from nsanqs.sampler_aware.provenance import runtime_fingerprint
from nsanqs.source_hash import source_tree_hash


def _synthetic_report(
    variant: str,
    *,
    checkpoint: Path,
    checkpoint_sha256: str,
    source_sha256: str,
    parameter_version: int,
    energy: float,
    physical_variance: float,
) -> dict[str, object]:
    diagnostic = {
        "chains": 64,
        "draws_per_chain": 512,
        "ess": 24_576.0,
        "split_rhat": 1.01,
        "estimate_available": True,
        "status": "ok",
    }
    rows = []
    for index, seed in enumerate((101, 202, 303)):
        rows.append({
            "seed": seed,
            "fixed_target_convergence_verified": True,
            "trainable_parameters_unchanged": True,
            "target_wavefunction_unchanged": True,
            "num_chains": 64,
            "warmup_sweeps": 100,
            "retained_draws_per_chain": 512,
            "sweeps_between_retained_draws": 2,
            "local_energy_mode": "exact",
            "sample_count": 32_768,
            "energy": energy + (index - 1) * 0.001,
            "energy_estimator_variance": 0.008**2 * 24_576.0,
            "energy_mc_standard_error": 0.008,
            "imaginary_energy_mean": 0.0,
            "imaginary_energy_estimator_variance": 1e-6,
            "imaginary_energy_ess": 24_576.0,
            "imaginary_energy_mc_standard_error": (1e-6 / 24_576.0) ** 0.5,
            "physical_variance_available": True,
            "physical_variance_estimate": physical_variance,
            "physical_variance_raw": physical_variance,
            "finite": True,
            "sampler": {
                "chain_acceptance_min": 0.25,
                "chain_acceptance_max": 0.45,
                "chains_without_legal_proposals": [],
                "chains_without_accepts": [],
            },
            "diagnostics": {
                name: dict(diagnostic)
                for name in (
                    "energy_real",
                    "log_probability",
                    "doublon_count",
                    "staggered_spin",
                    "energy_imag",
                )
            },
        })
    return {
        "target_variant": variant,
        "diagnostic_only": True,
        "frozen_parameters_verified": True,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_completed_steps": 2,
        "training_seed": 42,
        "parameter_version": (
            parameter_version
            if variant == "full_nsa" else parameter_version + 1
        ),
        "checkpoint_source_sha256": source_sha256,
        "evaluation_source_sha256": source_sha256,
        "evaluation_seeds": [101, 202, 303],
        "provenance": {
            "release": {"release_id": RELEASE_ID},
            "physics_sha256": "e" * 64,
            "experiment_contract_sha256": "f" * 64,
        },
        "target_derivation": (
            None if variant == "full_nsa" else {
                "parent_parameter_version": parameter_version,
                "local_and_reference_parameters_unchanged": True,
                "exact_local_target_path_enabled": True,
            }
        ),
        "seed_reports": rows,
        "combined": {
            "independent_seed_count": 3,
            "combined_chain_count": 192,
            "retained_draws_per_chain": 512,
            "sample_count": 98_304,
            "energy": energy,
            "energy_estimator_variance": 0.005**2 * 73_728.0,
            "energy_mc_standard_error": 0.005,
            "imaginary_energy_mean": 0.0,
            "imaginary_energy_estimator_variance": 1e-6,
            "imaginary_energy_ess": 73_728.0,
            "imaginary_energy_mc_standard_error": (1e-6 / 73_728.0) ** 0.5,
            "physical_variance_available": True,
            "physical_variance_estimate": physical_variance,
            "physical_variance_raw": physical_variance,
            "finite": True,
            "diagnostics": {
                name: {
                    **diagnostic,
                    "chains": 192,
                    "ess": 73_728.0,
                }
                for name in (
                    "energy_real",
                    "log_probability",
                    "doublon_count",
                    "staggered_spin",
                    "energy_imag",
                )
            },
        },
    }


def _run(command: list[str]) -> None:
    result = subprocess.run(
        command,
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "command failed with code "
            f"{result.returncode}: {' '.join(command)}\n{result.stderr}"
        )


def _write_current_preflight(path: Path, source_sha256: str) -> None:
    """Write a minimal release/runtime-bound PASS fixture for resume tests."""

    payload = {
        "report_schema_version": PREFLIGHT_REPORT_SCHEMA_VERSION,
        "release_id": RELEASE_ID,
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "release": release_contract(),
        "status": "PASS",
        "code_sha256": source_sha256,
        "initial_code_sha256": source_sha256,
        "runtime": runtime_fingerprint(torch.device("cpu"), 1),
        "checks": [{"name": "integration_fixture", "returncode": 0}],
    }
    write_strict_json(path, payload)


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="nsanqs-v731-stage3-") as temporary:
        root = Path(temporary)
        initial = root / "initial"
        resumed = root / "resumed"
        _run([
            sys.executable,
            "-m",
            "nsanqs.train_sampler_aware",
            "--smoke",
            "--device",
            "cpu",
            "--checkpoint-every",
            "1",
            "--output-dir",
            str(initial),
        ])

        original = torch.load(
            initial / "checkpoint.pt", map_location="cpu", weights_only=False
        )
        if int(original["completed_steps"]) != 2:
            raise AssertionError("smoke fixture did not stop at the Stage-2 deadline")
        original["manifest"]["training"]["require_stage2_gate"] = True
        original["manifest"]["training"]["require_stage3_gate"] = True
        original["training_state"]["current_stage"] = 2
        original["training_state"]["previous_stage"] = 1
        original["training_state"]["latest_stage2_gate"] = {
            "passed": False,
            "reason": "criteria_not_met",
            "blocking_criteria": ["improvement_ok"],
            "improvement_ok": False,
            "sampler_health_ok": True,
            "route_ok": True,
            "audit_ok": True,
            "evaluated_parameter_version": int(
                original["model_parameter_version"]
            ),
            "evaluated_completed_steps": int(original["completed_steps"]),
        }
        checkpoint = root / "stage2_deadline_checkpoint.pt"
        torch.save(original, checkpoint)

        checkpoint_hash = file_sha256(checkpoint)
        source_hash = source_tree_hash()
        preflight_path = root / "current_runtime_preflight.json"
        _write_current_preflight(preflight_path, source_hash)
        parameter_version = int(original["model_parameter_version"])
        full = _synthetic_report(
            "full_nsa",
            checkpoint=checkpoint,
            checkpoint_sha256=checkpoint_hash,
            source_sha256=source_hash,
            parameter_version=parameter_version,
            energy=-11.12,
            physical_variance=2.30,
        )
        ablated = _synthetic_report(
            "nsa_residual_ablated",
            checkpoint=checkpoint,
            checkpoint_sha256=checkpoint_hash,
            source_sha256=source_hash,
            parameter_version=parameter_version,
            energy=-11.08,
            physical_variance=2.50,
        )
        full_path = root / "full.json"
        ablated_path = root / "ablated.json"
        evidence_path = root / "paired.json"
        write_strict_json(full_path, full)
        write_strict_json(ablated_path, ablated)
        evidence = build_paired_nsa_evidence(
            full,
            ablated,
            full_report_sha256=file_sha256(full_path),
            ablated_report_sha256=file_sha256(ablated_path),
            comparison_source_sha256=source_hash,
        )
        write_strict_json(evidence_path, evidence)

        missing_preflight = subprocess.run(
            [
                sys.executable,
                "-m",
                "nsanqs.train_sampler_aware",
                "--resume",
                str(checkpoint),
                "--steps",
                "2",
                "--max-steps",
                "2",
                "--stage3-min-steps",
                "1",
                "--device",
                "cpu",
                "--output-dir",
                str(root / "unverified_resume"),
            ],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        if missing_preflight.returncode == 0 or (
            "formal resume requires a fresh --preflight-report"
            not in missing_preflight.stderr
        ):
            raise AssertionError(
                "formal resume without a current preflight did not fail closed: "
                + missing_preflight.stderr
            )

        _run([
            sys.executable,
            "-m",
            "nsanqs.train_sampler_aware",
            "--resume",
            str(checkpoint),
            "--stage2-paired-evidence",
            str(evidence_path),
            "--stage2-full-report",
            str(full_path),
            "--stage2-ablated-report",
            str(ablated_path),
            "--steps",
            "2",
            "--max-steps",
            "2",
            "--stage3-min-steps",
            "1",
            "--preflight-report",
            str(preflight_path),
            "--device",
            "cpu",
            "--checkpoint-every",
            "1",
            "--log-every",
            "1",
            "--output-dir",
            str(resumed),
        ])

        history = json.loads((resumed / "history.json").read_text())
        if len(history) != 3 or history[-1].get("stage") != 3:
            raise AssertionError("external evidence did not produce one Stage-3 step")
        transition = history[-1].get("stage_transition")
        if not isinstance(transition, dict) or transition.get(
            "transition_source"
        ) != "external_frozen_ablation_evidence":
            raise AssertionError("Stage-3 transition provenance was not recorded")
        boundary_path = resumed / "checkpoint_stage2_complete.pt"
        if not boundary_path.is_file():
            raise AssertionError("Stage-2 boundary checkpoint was not written")
        boundary = torch.load(
            boundary_path, map_location="cpu", weights_only=False
        )
        if (
            int(boundary["completed_steps"]) != 2
            or int(boundary["training_state"]["current_stage"]) != 3
            or len(boundary["history"]) != 2
        ):
            raise AssertionError(
                "boundary checkpoint is not the pre-update Stage-3 state"
            )
        final = torch.load(
            resumed / "checkpoint.pt", map_location="cpu", weights_only=False
        )
        if int(final["completed_steps"]) != 3:
            raise AssertionError("resume did not consume the complete Stage-3 budget")
        manifest = json.loads((resumed / "run_manifest.json").read_text())
        if "stage2_external_evidence" not in manifest:
            raise AssertionError("evidence provenance is absent from the manifest")

        stale = copy.deepcopy(original)
        stale["training_state"]["latest_stage2_gate"][
            "evaluated_parameter_version"
        ] = parameter_version - 1
        stale_checkpoint = root / "post_update_stale_gate_checkpoint.pt"
        torch.save(stale, stale_checkpoint)
        stale_hash = file_sha256(stale_checkpoint)
        stale_full = _synthetic_report(
            "full_nsa",
            checkpoint=stale_checkpoint,
            checkpoint_sha256=stale_hash,
            source_sha256=source_hash,
            parameter_version=parameter_version,
            energy=-11.12,
            physical_variance=2.30,
        )
        stale_ablated = _synthetic_report(
            "nsa_residual_ablated",
            checkpoint=stale_checkpoint,
            checkpoint_sha256=stale_hash,
            source_sha256=source_hash,
            parameter_version=parameter_version,
            energy=-11.08,
            physical_variance=2.50,
        )
        stale_full_path = root / "stale_full.json"
        stale_ablated_path = root / "stale_ablated.json"
        stale_evidence_path = root / "stale_paired.json"
        write_strict_json(stale_full_path, stale_full)
        write_strict_json(stale_ablated_path, stale_ablated)
        stale_evidence = build_paired_nsa_evidence(
            stale_full,
            stale_ablated,
            full_report_sha256=file_sha256(stale_full_path),
            ablated_report_sha256=file_sha256(stale_ablated_path),
            comparison_source_sha256=source_hash,
        )
        write_strict_json(stale_evidence_path, stale_evidence)
        stale_result = subprocess.run(
            [
                sys.executable,
                "-m",
                "nsanqs.train_sampler_aware",
                "--resume",
                str(stale_checkpoint),
                "--stage2-paired-evidence",
                str(stale_evidence_path),
                "--stage2-full-report",
                str(stale_full_path),
                "--stage2-ablated-report",
                str(stale_ablated_path),
                "--steps",
                "2",
                "--max-steps",
                "2",
                "--stage3-min-steps",
                "1",
                "--preflight-report",
                str(preflight_path),
                "--device",
                "cpu",
                "--output-dir",
                str(root / "stale_resume"),
            ],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        if stale_result.returncode == 0 or (
            "checkpoint parameter version" not in stale_result.stderr
        ):
            raise AssertionError(
                "a post-update checkpoint with a stale online gate was not "
                f"rejected as intended: {stale_result.stderr}"
            )

    print("stage2 external-evidence resume verification: PASS")


if __name__ == "__main__":
    main()

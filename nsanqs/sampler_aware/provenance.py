from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from typing import Any

import numpy as np
import torch

from .config import HamiltonianConfig, ModelConfig, SamplerConfig, TrainingConfig
from nsanqs.release import (
    CHECKPOINT_SCHEMA_VERSION,
    PREFLIGHT_REPORT_SCHEMA_VERSION,
    RELEASE_ID,
    release_contract,
)
from nsanqs.source_hash import source_tree_hash


def canonical_json_hash(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def physics_payload(hcfg: HamiltonianConfig) -> dict[str, Any]:
    return asdict(hcfg)


def experiment_payload(
    hcfg: HamiltonianConfig,
    mcfg: ModelConfig,
    scfg: SamplerConfig,
    tcfg: TrainingConfig,
) -> dict[str, Any]:
    training = asdict(tcfg)
    for mutable_key in ("steps", "max_steps", "output_dir", "log_every"):
        training.pop(mutable_key, None)
    return {
        "hamiltonian": asdict(hcfg),
        "model": asdict(mcfg),
        "sampler": asdict(scfg),
        "training_contract": training,
    }


def runtime_fingerprint(device: torch.device, threads: int) -> dict[str, Any]:
    cuda_version = torch.version.cuda
    cudnn_version = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
    device_name = (
        torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor()
    )
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "cuda": cuda_version,
        "cudnn": cudnn_version,
        "device": str(device),
        "device_name": device_name,
        "threads": int(threads),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }


def build_provenance(
    hcfg: HamiltonianConfig,
    mcfg: ModelConfig,
    scfg: SamplerConfig,
    tcfg: TrainingConfig,
    *,
    device: torch.device,
    threads: int,
) -> dict[str, Any]:
    physics = physics_payload(hcfg)
    experiment = experiment_payload(hcfg, mcfg, scfg, tcfg)
    code_hash = source_tree_hash()
    return {
        "release": release_contract(),
        "code_sha256": code_hash,
        "physics_sha256": canonical_json_hash(physics),
        "experiment_contract_sha256": canonical_json_hash(experiment),
        "runtime": runtime_fingerprint(device, threads),
    }


def _runtime_devices_compatible(
    report_device: Any,
    expected_device: Any,
) -> bool:
    """Compare device kinds while treating CUDA ordinals as rank-local."""

    try:
        report = torch.device(str(report_device))
        expected = torch.device(str(expected_device))
    except (RuntimeError, TypeError, ValueError):
        return False
    if report.type != expected.type:
        return False
    if report.type == "cuda":
        return True
    return report == expected


def validate_preflight_report(
    path: str | Path,
    expected_code_hash: str,
    expected_runtime: dict[str, Any],
) -> dict[str, Any]:
    report_path = Path(path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("status") != "PASS":
        raise ValueError("preflight report did not pass")
    if int(report.get("report_schema_version", 0)) < PREFLIGHT_REPORT_SCHEMA_VERSION:
        raise ValueError(
            "preflight report predates release-bound schema "
            f"v{PREFLIGHT_REPORT_SCHEMA_VERSION}"
        )
    if report.get("release_id") != RELEASE_ID:
        raise ValueError(
            "preflight release does not match the source being trained; "
            "rerun preflight from this release"
        )
    if int(report.get("checkpoint_schema_version", 0)) != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError("preflight checkpoint schema does not match this release")
    if report.get("code_sha256") != expected_code_hash:
        raise ValueError(
            "preflight code hash does not match the source being trained; rerun preflight"
        )
    report_runtime = report.get("runtime")
    if not isinstance(report_runtime, dict):
        raise ValueError("preflight report has no runtime fingerprint")
    compatibility_keys = (
        "python", "platform", "machine", "torch", "numpy", "cuda", "cudnn",
        "device_name",
    )
    mismatches = [
        key for key in compatibility_keys
        if report_runtime.get(key) != expected_runtime.get(key)
    ]
    if not _runtime_devices_compatible(
        report_runtime.get("device"),
        expected_runtime.get("device"),
    ):
        mismatches.append("device")
    if mismatches:
        raise ValueError(
            "preflight runtime differs from the training runtime for: "
            + ", ".join(mismatches)
            + "; rerun preflight in the target environment"
        )
    return report

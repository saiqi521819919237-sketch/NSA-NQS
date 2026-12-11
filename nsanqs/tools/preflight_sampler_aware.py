from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from nsanqs.source_hash import source_tree_hash
from nsanqs.release import (
    CHECKPOINT_SCHEMA_VERSION,
    PREFLIGHT_REPORT_SCHEMA_VERSION,
    RELEASE_ID,
    release_contract,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run mandatory sampler-aware production preflight checks"
    )
    parser.add_argument("--output", default="preflight_sampler_aware.json")
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def write_report(path: str | Path, payload: dict[str, object]) -> None:
    # Like provenance, the generic JSON sanitizer supports tensors and imports
    # Torch. It is only needed after the numerical children have terminated.
    from nsanqs.sampler_aware.json_utils import write_strict_json

    write_strict_json(path, payload)


def main():
    args = parse_args()
    started = datetime.now(timezone.utc).isoformat()
    initial_code_hash = source_tree_hash()
    checks = []
    with tempfile.TemporaryDirectory(prefix="nsanqs-preflight-") as smoke_output:
        commands = (
            ("smoke", [sys.executable, "-m", "nsanqs.tools.smoke_sampler_aware"]),
            (
                "numerical_verification",
                [sys.executable, "-m", "nsanqs.tools.verify_sampler_aware"],
            ),
            (
                "training_cli_smoke",
                [
                    sys.executable,
                    "-m",
                    "nsanqs.train_sampler_aware",
                    "--smoke",
                    "--threads",
                    "1",
                    "--device",
                    args.device,
                    "--output-dir",
                    smoke_output,
                ],
            ),
        )
        for name, command in commands:
            start = time.perf_counter()
            result = subprocess.run(command, text=True, capture_output=True)
            elapsed = time.perf_counter() - start
            validation_error = None
            if result.returncode == 0 and name == "training_cli_smoke":
                try:
                    def reject_nonstandard_constant(value):
                        raise ValueError(f"nonstandard JSON constant: {value}")

                    summary = json.loads(
                        (Path(smoke_output) / "run_summary.json").read_text(
                            encoding="utf-8"
                        ),
                        parse_constant=reject_nonstandard_constant,
                    )
                    if summary.get("production_qualified") is not False:
                        raise ValueError(
                            "unverified smoke run must not be production-qualified"
                        )
                    if not (
                        Path(smoke_output) / "final_fixed_target_diagnostics.json"
                    ).is_file():
                        raise ValueError("final fixed-target diagnostics missing")
                except Exception as error:  # surfaced in the hash-bound report
                    validation_error = f"{type(error).__name__}: {error}"
            checks.append({
                "name": name,
                "command": command,
                "returncode": result.returncode,
                "elapsed_seconds": elapsed,
                "stdout_tail": result.stdout[-4000:],
                "stderr_tail": result.stderr[-4000:],
                "validation_error": validation_error,
            })
            if result.returncode != 0 or validation_error is not None:
                payload = {
                    "report_schema_version": PREFLIGHT_REPORT_SCHEMA_VERSION,
                    "release_id": RELEASE_ID,
                    "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
                    "release": release_contract(),
                    "status": "FAIL",
                    "started_utc": started,
                    "finished_utc": datetime.now(timezone.utc).isoformat(),
                    "code_sha256": source_tree_hash(),
                    "initial_code_sha256": initial_code_hash,
                    "checks": checks,
                }
                write_report(args.output, payload)
                print(result.stdout, end="")
                print(result.stderr, file=sys.stderr, end="")
                if validation_error is not None:
                    print(validation_error, file=sys.stderr)
                raise SystemExit(result.returncode or 1)
            if name == "training_cli_smoke":
                print("sampler-aware training CLI smoke: PASS")
            else:
                print(result.stdout, end="")
    final_code_hash = source_tree_hash()
    if final_code_hash != initial_code_hash:
        payload = {
            "report_schema_version": PREFLIGHT_REPORT_SCHEMA_VERSION,
            "release_id": RELEASE_ID,
            "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
            "release": release_contract(),
            "status": "FAIL",
            "started_utc": started,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "code_sha256": final_code_hash,
            "initial_code_sha256": initial_code_hash,
            "checks": checks,
            "failure_reason": "source_tree_changed_during_preflight",
        }
        write_report(args.output, payload)
        raise SystemExit("source tree changed during preflight; rerun from a stable tree")

    import torch

    from nsanqs.sampler_aware.provenance import runtime_fingerprint

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto" else torch.device(args.device)
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA preflight requested but CUDA is unavailable")
    payload = {
        "report_schema_version": PREFLIGHT_REPORT_SCHEMA_VERSION,
        "release_id": RELEASE_ID,
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "release": release_contract(),
        "status": "PASS",
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "code_sha256": final_code_hash,
        "initial_code_sha256": initial_code_hash,
        "runtime": runtime_fingerprint(device, torch.get_num_threads()),
        "checks": checks,
    }
    write_report(args.output, payload)
    print(f"production preflight: PASS ({Path(args.output).resolve()})")


if __name__ == "__main__":
    main()

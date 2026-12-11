"""Bounded two-rank save/resume verification of the formal trainer."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import socket
import sys

import torch
import torch.multiprocessing as mp

from nsanqs.sampler_aware.distributed_checkpoint import (
    DISTRIBUTED_CHECKPOINT_PROTOCOL,
)
from nsanqs.train_sampler_aware import main as training_main


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as handle:
        handle.bind(("127.0.0.1", 0))
        return int(handle.getsockname()[1])


def _worker(
    rank: int,
    port: int,
    output_dir: str,
    resume: bool,
    resume_sha256: str | None,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = "2"
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    arguments = [
        "train_sampler_aware",
        "--allow-unverified-run",
        "--disable-mixing-recovery",
        "--allow-ungated-stage2",
        "--allow-ungated-stage3",
        "--device",
        "cpu",
        "--threads",
        "1",
        "--lx",
        "2",
        "--ly",
        "2",
        "--n-up",
        "2",
        "--n-down",
        "2",
        "--rank",
        "2",
        "--selected-blocks",
        "1",
        "--heads",
        "2",
        "--chains",
        "4",
        "--batch-size",
        "4",
        "--warmup",
        "1",
        "--residual-samples",
        "4",
        "--residual-samples-min",
        "4",
        "--residual-samples-max",
        "8",
        "--mcmc-diagnostic-sweeps",
        "1",
        "--mcmc-diagnostic-every",
        "1",
        "--mcmc-diagnostic-min-draws",
        "8",
        "--stage3-min-steps",
        "1",
        "--checkpoint-every",
        "1",
        "--steps",
        "4" if resume else "2",
        "--max-steps",
        "4" if resume else "2",
        "--output-dir",
        output_dir,
    ]
    if resume:
        if resume_sha256 is None:
            raise ValueError("resume verification requires a checkpoint hash")
        arguments.extend([
            "--resume",
            str(Path(output_dir) / "checkpoint.pt"),
            "--resume-sha256",
            resume_sha256,
        ])
    sys.argv = arguments
    training_main()


def _run(
    output_dir: Path,
    *,
    resume: bool,
    resume_sha256: str | None = None,
) -> None:
    mp.spawn(
        _worker,
        args=(
            _free_port(),
            str(output_dir),
            resume,
            resume_sha256,
        ),
        nprocs=2,
        join=True,
    )


def main() -> None:
    output_dir = Path(
        os.environ.get(
            "FORMAL_DISTRIBUTED_RESUME_OUTPUT",
            "formal_distributed_resume_smoke",
        )
    ).resolve()
    if output_dir.exists():
        raise FileExistsError(
            f"verification output already exists: {output_dir}"
        )
    _run(output_dir, resume=False)
    first_history = json.loads(
        (output_dir / "history.json").read_text(encoding="utf-8")
    )
    first_checkpoint = torch.load(
        output_dir / "checkpoint.pt",
        map_location="cpu",
        weights_only=True,
    )
    assert len(first_history) == 2
    assert first_checkpoint["completed_steps"] == 2
    assert len(first_checkpoint["rank_states"]) == 2

    resume_sha256 = hashlib.sha256(
        (output_dir / "checkpoint.pt").read_bytes()
    ).hexdigest()
    _run(
        output_dir,
        resume=True,
        resume_sha256=resume_sha256,
    )
    history = json.loads(
        (output_dir / "history.json").read_text(encoding="utf-8")
    )
    manifest = json.loads(
        (output_dir / "run_manifest.json").read_text(encoding="utf-8")
    )
    checkpoint = torch.load(
        output_dir / "checkpoint.pt",
        map_location="cpu",
        weights_only=True,
    )
    assert history[:2] == first_history
    assert len(history) == 4
    assert [row["step"] for row in history] == [1, 2, 3, 4]
    assert all(
        row["distributed_training"]["model_max_abs_difference"] == 0.0
        for row in history
    )
    assert len(manifest["resume_events"]) == 1
    assert (
        manifest["resume_events"][0]["resumed_from_completed_steps"] == 2
    )
    assert (
        checkpoint["distributed_checkpoint_protocol"]
        == DISTRIBUTED_CHECKPOINT_PROTOCOL
    )
    assert checkpoint["completed_steps"] == 4
    assert len(checkpoint["rank_states"]) == 2
    assert checkpoint["shared_state"]["history"] == history
    print("sampler-aware formal distributed resume: PASS")


if __name__ == "__main__":
    main()

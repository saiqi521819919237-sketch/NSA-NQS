"""Bounded two-rank verification of the formal stagewise training entry point."""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import sys

import torch
import torch.multiprocessing as mp

from nsanqs.release import RELEASE_ID
from nsanqs.sampler_aware.distributed_checkpoint import (
    DISTRIBUTED_CHECKPOINT_PROTOCOL,
)
from nsanqs.sampler_aware.distributed_recovery import (
    DISTRIBUTED_RECOVERY_PROTOCOL,
)
from nsanqs.train_sampler_aware import main as training_main


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as handle:
        handle.bind(("127.0.0.1", 0))
        return int(handle.getsockname()[1])


def _worker(rank: int, port: int, output_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = "2"
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    sys.argv = [
        "train_sampler_aware",
        "--smoke",
        "--allow-unverified-run",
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
        "--output-dir",
        output_dir,
    ]
    if os.environ.get("FORMAL_DISTRIBUTED_ENABLE_RECOVERY") != "1":
        sys.argv.append("--disable-mixing-recovery")
    training_main()


def main() -> None:
    output_dir = Path(
        os.environ.get(
            "FORMAL_DISTRIBUTED_TRAINER_OUTPUT",
            "formal_distributed_trainer_smoke",
        )
    ).resolve()
    if output_dir.exists():
        raise FileExistsError(
            f"verification output already exists: {output_dir}"
        )
    mp.spawn(
        _worker,
        args=(_free_port(), str(output_dir)),
        nprocs=2,
        join=True,
    )
    history = json.loads(
        (output_dir / "history.json").read_text(encoding="utf-8")
    )
    summary = json.loads(
        (output_dir / "run_summary.json").read_text(encoding="utf-8")
    )
    manifest = json.loads(
        (output_dir / "run_manifest.json").read_text(encoding="utf-8")
    )
    checkpoint = torch.load(
        output_dir / "checkpoint.pt",
        map_location="cpu",
        weights_only=True,
    )
    assert len(history) == 2
    assert all(
        row["distributed_training"]["enabled"] is True
        and row["distributed_training"]["world_size"] == 2
        and row["distributed_training"]["global_chains"] == 4
        and row["distributed_training"]["global_batch_size"] == 4
        and row["distributed_training"]["model_max_abs_difference"] == 0.0
        for row in history
    )
    assert summary["completed_steps"] == 2
    assert manifest["distributed_training"]["world_size"] == 2
    assert (
        checkpoint["distributed_checkpoint_protocol"]
        == DISTRIBUTED_CHECKPOINT_PROTOCOL
    )
    assert checkpoint["release_id"] == RELEASE_ID
    assert checkpoint["world_size"] == 2
    assert checkpoint["global_chains"] == 4
    assert len(checkpoint["rank_states"]) == 2
    assert checkpoint["shared_state"]["history"] == history
    if os.environ.get("FORMAL_DISTRIBUTED_ENABLE_RECOVERY") == "1":
        final_report = json.loads(
            (
                output_dir / "final_fixed_target_diagnostics.json"
            ).read_text(encoding="utf-8")
        )
        assert (
            final_report["distributed_evidence"]["protocol"]
            == DISTRIBUTED_RECOVERY_PROTOCOL
        )
        assert final_report["distributed_evidence"]["world_size"] == 2
        assert len(final_report["acceptance"]["per_chain"]) == 4
        assert final_report["recovery"]["attempts"]
    print("sampler-aware formal distributed trainer: PASS")


if __name__ == "__main__":
    main()

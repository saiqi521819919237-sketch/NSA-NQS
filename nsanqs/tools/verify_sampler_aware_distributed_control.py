"""End-to-end CPU/Gloo checks for distributed live diagnostic control."""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import tempfile
from typing import Callable

import torch
import torch.multiprocessing as mp

from nsanqs.sampler_aware.config import (
    HamiltonianConfig,
    ModelConfig,
    SamplerConfig,
)
from nsanqs.sampler_aware.distributed import (
    DistributedContext,
    DistributedContractError,
    broadcast_module_state,
    derive_rank_seed,
)
from nsanqs.sampler_aware.distributed_control import (
    DISTRIBUTED_CONTROL_PROTOCOL,
    run_global_diagnostic_control_step,
)
from nsanqs.sampler_aware.distributed_diagnostics import (
    DISTRIBUTED_DIAGNOSTIC_PROTOCOL,
)
from nsanqs.sampler_aware.model import SamplerAwareNSANQS
from nsanqs.sampler_aware.physics import random_sector_configs
from nsanqs.sampler_aware.sampler import DelayedAcceptanceSampler


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as handle:
        handle.bind(("127.0.0.1", 0))
        return int(handle.getsockname()[1])


def _build_sampler(
    *,
    rank: int,
    world_size: int,
) -> DelayedAcceptanceSampler:
    torch.manual_seed(20260729)
    hcfg = HamiltonianConfig(
        lx=2,
        ly=2,
        U=4.0,
        n_up=2,
        n_down=2,
    )
    mcfg = ModelConfig(
        embed_dim=8,
        local_layers=1,
        nsa_layers=1,
        num_heads=2,
        num_kv_heads=1,
        ffn_dim=16,
        rank=2,
        selected_blocks=1,
        target_blocks_per_axis=2,
        max_block_side=2,
    )
    model = SamplerAwareNSANQS(hcfg, mcfg).to(torch.device("cpu"))
    calibration_generator = torch.Generator(device="cpu").manual_seed(
        derive_rank_seed(
            20260729,
            rank=0,
            purpose="distributed_control_shared_calibration",
        )
    )
    calibration = random_sector_configs(
        32,
        hcfg,
        torch.device("cpu"),
        calibration_generator,
    )
    sampler_seed = derive_rank_seed(
        20260729,
        rank=rank if world_size > 1 else 0,
        purpose="distributed_control_sampler",
    )
    sampler = DelayedAcceptanceSampler(
        model,
        SamplerConfig(
            num_chains=4,
            warmup_sweeps=0,
            proposals_per_sweep=1,
            seed=sampler_seed,
            sweeps_between=1,
            max_sweeps_between=4,
            adaptive_sampling=True,
            mixing_recovery_enabled=False,
        ),
        torch.device("cpu"),
        shared_calibration_configs=calibration,
    )
    model.eval()
    return sampler


def _expect_collective_failure(callback: Callable[[], object]) -> None:
    detected = False
    try:
        callback()
    except DistributedContractError:
        detected = True
    assert detected


def _verify_single_process_identity() -> None:
    legacy_sampler = _build_sampler(rank=0, world_size=1)
    control_sampler = _build_sampler(rank=0, world_size=1)
    legacy_probe = legacy_sampler.run_diagnostic_probe(
        num_sweeps=8,
        min_draws=8,
    )
    legacy_probe["adaptation"] = legacy_sampler.adapt_from_probe(
        legacy_probe
    )
    context = DistributedContext(
        enabled=False,
        rank=0,
        local_rank=0,
        world_size=1,
        backend=None,
        device=torch.device("cpu"),
    )
    control_probe = run_global_diagnostic_control_step(
        control_sampler,
        context,
        global_chains=4,
        local_chain_start=0,
        num_sweeps=8,
        min_draws=8,
    )
    assert control_probe == legacy_probe
    assert (
        control_sampler.sweep_controller.state_dict()
        == legacy_sampler.sweep_controller.state_dict()
    )
    assert torch.equal(
        control_sampler.current_configs(),
        legacy_sampler.current_configs(),
    )


def _worker(
    rank: int,
    world_size: int,
    port: int,
    result_path: str,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    context = DistributedContext.from_torchrun_env(
        device="cpu", timeout_seconds=120
    )
    try:
        sampler = _build_sampler(rank=rank, world_size=world_size)
        broadcast_module_state(sampler.model, context)

        initial_populations = context.all_gather_object(
            sampler.current_configs()
        )
        assert not torch.equal(
            initial_populations[0], initial_populations[1]
        )

        if rank != 0:
            def forbidden_local_decision(
                probe: dict[str, object],
            ) -> dict[str, object]:
                raise AssertionError(
                    "non-primary rank attempted an adaptive decision"
                )

            sampler.adapt_from_probe = forbidden_local_decision

        report = run_global_diagnostic_control_step(
            sampler,
            context,
            global_chains=8,
            local_chain_start=rank * 4,
            num_sweeps=8,
            min_draws=8,
        )
        reports = context.all_gather_object(report)
        assert reports[0] == reports[1]
        assert "_raw_chain_traces" not in report
        assert "_raw_acceptance_counts" not in report
        assert "_raw_target_identity" not in report
        assert report["adaptation"]["next_sweeps_between"] == (
            sampler.sweep_controller.current_sweeps
        )
        for observable in report["observables"].values():
            assert observable["chains"] == 8
            assert observable["draws_per_chain"] == 8
        evidence = report["distributed_evidence"]
        assert (
            evidence["protocol"] == DISTRIBUTED_DIAGNOSTIC_PROTOCOL
        )
        assert evidence["world_size"] == 2
        assert evidence["global_chains"] == 8
        assert (
            evidence["target_state_consistency"]["status"]
            == "exact_module_state_verified"
        )
        states = context.all_gather_object(
            sampler.sweep_controller.state_dict()
        )
        assert states[0] == states[1]

        _expect_collective_failure(
            lambda: run_global_diagnostic_control_step(
                sampler,
                context,
                global_chains=8,
                local_chain_start=rank * 4,
                num_sweeps=8 + rank,
                min_draws=8,
            )
        )

        if rank == 1:
            current = sampler.sweep_controller.current_sweeps
            sampler.sweep_controller.current_sweeps = (
                current + 1
                if current < sampler.sweep_controller.max_sweeps
                else current - 1
            )
        _expect_collective_failure(
            lambda: run_global_diagnostic_control_step(
                sampler,
                context,
                global_chains=8,
                local_chain_start=rank * 4,
                num_sweeps=8,
                min_draws=8,
            )
        )

        if context.is_primary:
            Path(result_path).write_text(
                json.dumps(
                    {
                        "status": "PASS",
                        "protocol": DISTRIBUTED_CONTROL_PROTOCOL,
                        "world_size": world_size,
                        "global_chains": 8,
                        "live_raw_trace_union_verified": True,
                        "rank0_only_adaptation_verified": True,
                        "controller_state_broadcast_verified": True,
                        "request_mismatch_rejected": True,
                        "controller_divergence_rejected": True,
                    },
                    sort_keys=True,
                    allow_nan=False,
                ),
                encoding="utf-8",
            )
    finally:
        context.destroy()


def main() -> None:
    if not __debug__:
        raise RuntimeError(
            "distributed control verification forbids optimized Python"
        )
    _verify_single_process_identity()
    with tempfile.TemporaryDirectory(
        prefix="nsanqs-distributed-control-"
    ) as temporary:
        result_path = Path(temporary) / "result.json"
        mp.spawn(
            _worker,
            args=(2, _free_local_port(), str(result_path)),
            nprocs=2,
            join=True,
        )
        result = json.loads(result_path.read_text(encoding="utf-8"))
    assert result["status"] == "PASS"
    result["single_process_identity_verified"] = True
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    print("distributed live diagnostic control verification: PASS")


if __name__ == "__main__":
    main()

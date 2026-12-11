"""Bounded CPU/Gloo verification for distributed training evidence."""

from __future__ import annotations

import json
import os
import socket

import torch
import torch.multiprocessing as mp

from nsanqs.sampler_aware.adaptation import AdaptiveResidualController
from nsanqs.sampler_aware.distributed import DistributedContext
from nsanqs.sampler_aware.distributed_training_evidence import (
    globalize_chain_batch,
    globalize_paired_values,
    run_rank0_stateful_controller,
    synchronized_termination_signal,
)
from nsanqs.sampler_aware.optimization import energy_batch_diagnostics
from nsanqs.sampler_aware.qualification import double_replica_variance


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as handle:
        handle.bind(("127.0.0.1", 0))
        return int(handle.getsockname()[1])


def _controller() -> AdaptiveResidualController:
    return AdaptiveResidualController(
        enabled=True,
        initial_samples=4,
        min_samples=2,
        max_samples=16,
        allowed_noise_fraction=0.2,
        absolute_noise_tolerance=0.0,
        min_audits=2,
        audit_window=4,
        decrease_patience=2,
        exact_threshold_fraction=0.8,
    )


def _worker(rank: int, port: int, result_path: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = "2"
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    context = DistributedContext.from_torchrun_env(
        device="cpu", timeout_seconds=120
    )
    try:
        values = (
            torch.tensor([1.0 + 0.1j, 3.0 + 0.2j])
            if rank == 0
            else torch.tensor([2.0 - 0.1j, 4.0 + 0.0j])
        ).to(torch.complex64)
        chain_ids = torch.tensor([0, 1], dtype=torch.long)
        batch = globalize_chain_batch(
            values,
            chain_ids,
            context,
            global_chains=4,
            local_chain_start=rank * 2,
            local_chain_count=2,
        )
        expected_values = torch.tensor(
            [
                1.0 + 0.1j,
                3.0 + 0.2j,
                2.0 - 0.1j,
                4.0 + 0.0j,
            ],
            dtype=torch.complex64,
        )
        assert torch.equal(batch.values, expected_values)
        assert batch.chain_ids.tolist() == [0, 1, 2, 3]
        diagnostics = energy_batch_diagnostics(
            batch.values, batch.chain_ids
        )
        assert diagnostics["energy_sample_count"] == 4
        assert diagnostics["energy_chain_clusters"] == 4

        second = values + torch.tensor(
            [0.25 + 0.05j, -0.25 - 0.05j],
            dtype=torch.complex64,
        )
        global_first, global_second = globalize_paired_values(
            values, second, context
        )
        variance = double_replica_variance(global_first, global_second)
        direct_variance = double_replica_variance(
            batch.values,
            torch.cat(
                (
                    torch.tensor(
                        [1.25 + 0.15j, 2.75 + 0.15j],
                        dtype=torch.complex64,
                    ),
                    torch.tensor(
                        [2.25 - 0.05j, 3.75 - 0.05j],
                        dtype=torch.complex64,
                    ),
                )
            ),
        )
        assert variance == direct_variance

        controller = _controller()
        callback_calls = 0

        def decide() -> dict[str, object]:
            nonlocal callback_calls
            callback_calls += 1
            return controller.observe(
                {
                    "usable_stochastic_audits": 4,
                    "noise_constant_estimate": 2.0,
                    "exact_energy_real_variance": 1.0,
                },
                typical_connected_terms=32.0,
            )

        decision = run_rank0_stateful_controller(
            controller,
            context,
            decide,
            phase="residual_budget",
        )
        assert callback_calls == (1 if rank == 0 else 0)
        assert decision["next_residual_samples"] == 10
        assert controller.current_samples == 10
        assert synchronized_termination_signal(
            15 if rank == 1 else None, context
        ) == 15

        states = context.all_gather_object(controller.state_dict())
        assert states[0] == states[1]
        if context.is_primary:
            with open(result_path, "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "status": "PASS",
                        "world_size": context.world_size,
                        "global_values": [
                            [float(value.real), float(value.imag)]
                            for value in batch.values
                        ],
                        "global_chain_ids": batch.chain_ids.tolist(),
                        "energy_diagnostics": diagnostics,
                        "double_replica_variance": variance,
                        "controller_decision": decision,
                        "termination_signal": 15,
                    },
                    handle,
                    sort_keys=True,
                    allow_nan=False,
                )
                handle.write("\n")
        context.barrier()
    finally:
        context.destroy()


def main() -> None:
    result_path = os.environ.get(
        "DISTRIBUTED_TRAINING_EVIDENCE_RESULT",
        "distributed_training_evidence_result.json",
    )
    mp.spawn(
        _worker,
        args=(_free_port(), result_path),
        nprocs=2,
        join=True,
    )
    print("sampler-aware distributed training evidence: PASS")


if __name__ == "__main__":
    main()

"""Self-contained CPU/Gloo verification of distributed VMC primitives.

Run with::

    python -m nsanqs.tools.verify_sampler_aware_distributed

The verifier starts two local worker processes itself.  It intentionally uses
unequal local sample counts so a mistaken average-of-ranks implementation
cannot pass accidentally.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import tempfile

import torch
from torch import nn
import torch.multiprocessing as mp

from nsanqs.sampler_aware.distributed import (
    DistributedContext,
    DistributedContractError,
    any_rank_failed,
    broadcast_module_state,
    check_module_state_consistency,
    derive_rank_seed,
    distributed_vmc_local_sum_loss,
    global_complex_mean,
    synchronize_gradients,
)
from nsanqs.sampler_aware.optimization import vmc_surrogate_loss
from nsanqs.sampler_aware.sampler import diagnose_raw_chain_traces


class _TinyWavefunction(nn.Module):
    def __init__(self, *, root_state: bool):
        super().__init__()
        self.real_weight = nn.Parameter(torch.empty(2, dtype=torch.float64))
        self.complex_weight = nn.Parameter(torch.empty(2, dtype=torch.complex128))
        self.unused = nn.Parameter(torch.empty(1, dtype=torch.float32))
        self.register_buffer("feature_scale", torch.empty((), dtype=torch.float64))
        with torch.no_grad():
            if root_state:
                self.real_weight.copy_(
                    torch.tensor([0.25, -0.40], dtype=torch.float64)
                )
                self.complex_weight.copy_(
                    torch.tensor(
                        [0.15 + 0.05j, -0.08 + 0.12j],
                        dtype=torch.complex128,
                    )
                )
                self.unused.fill_(0.3)
                self.feature_scale.fill_(1.25)
            else:
                self.real_weight.copy_(
                    torch.tensor([7.0, -9.0], dtype=torch.float64)
                )
                self.complex_weight.copy_(
                    torch.tensor(
                        [-4.0 + 3.0j, 2.0 - 5.0j],
                        dtype=torch.complex128,
                    )
                )
                self.unused.fill_(-2.0)
                self.feature_scale.fill_(0.5)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        scaled = features * self.feature_scale
        real_part = scaled @ self.real_weight
        complex_part = scaled.to(torch.complex128) @ self.complex_weight
        return real_part.to(torch.complex128) + complex_part


class _PresenceModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.left = nn.Parameter(torch.tensor(1.0, dtype=torch.float64))
        self.right = nn.Parameter(torch.tensor(2.0, dtype=torch.float64))


def _rank_data(rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    if rank == 0:
        features = torch.tensor(
            [[1.0, -0.5], [0.25, 1.50]], dtype=torch.float64
        )
        energies = torch.tensor(
            [-1.20 + 0.10j, 0.35 - 0.08j], dtype=torch.complex128
        )
    else:
        features = torch.tensor(
            [[-1.0, 0.75], [1.75, 0.20], [0.60, -1.25]],
            dtype=torch.float64,
        )
        energies = torch.tensor(
            [0.80 + 0.03j, 2.10 - 0.11j, -0.45 + 0.06j],
            dtype=torch.complex128,
        )
    return features, energies


def _oracle_gradients() -> dict[str, torch.Tensor | None]:
    model = _TinyWavefunction(root_state=True)
    features = torch.cat([_rank_data(0)[0], _rank_data(1)[0]])
    energies = torch.cat([_rank_data(0)[1], _rank_data(1)[1]])
    vmc_surrogate_loss(energies, model(features)).backward()
    return {
        name: None if parameter.grad is None else parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
    }


def _distributed_worker(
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
        model = _TinyWavefunction(root_state=rank == 0)
        before = check_module_state_consistency(model, context)
        assert not before.consistent
        assert before.max_abs_difference > 0.0
        broadcast_report = broadcast_module_state(model, context)
        after = check_module_state_consistency(model, context)
        assert after.consistent, after
        assert broadcast_report.parameter_count == 3
        assert broadcast_report.buffer_count == 1
        torch.testing.assert_close(
            model.feature_scale, torch.tensor(1.25, dtype=torch.float64)
        )

        features, energies = _rank_data(rank)
        global_mean = global_complex_mean(energies, context)
        expected_mean = torch.cat(
            [_rank_data(0)[1], _rank_data(1)[1]]
        ).mean()
        torch.testing.assert_close(
            global_mean, expected_mean, rtol=1e-14, atol=1e-14
        )

        loss = distributed_vmc_local_sum_loss(
            energies,
            model(features),
            context,
            global_energy_mean=global_mean,
        )
        loss.backward()
        sync_report = synchronize_gradients(
            model,
            local_sample_count=len(energies),
            context=context,
        )
        assert sync_report.local_sample_count == (2 if rank == 0 else 3)
        assert sync_report.global_sample_count == 5
        assert sync_report.synchronized_parameter_count == 2
        assert sync_report.absent_parameter_count == 1
        assert sync_report.bucket_count == 2

        oracle = _oracle_gradients()
        max_gradient_error = 0.0
        for name, parameter in model.named_parameters():
            expected = oracle[name]
            if expected is None:
                assert parameter.grad is None
                continue
            assert parameter.grad is not None
            torch.testing.assert_close(
                parameter.grad, expected, rtol=2e-13, atol=2e-13
            )
            max_gradient_error = max(
                max_gradient_error,
                float(torch.max(torch.abs(parameter.grad - expected))),
            )

        presence_model = _PresenceModel()
        selected = (
            presence_model.left if rank == 0 else presence_model.right
        )
        selected.backward()
        presence_divergence_detected = False
        try:
            synchronize_gradients(
                presence_model,
                local_sample_count=1,
                context=context,
            )
        except DistributedContractError as exc:
            presence_divergence_detected = (
                "gradient presence differs across ranks" in str(exc)
            )
        assert presence_divergence_detected

        requires_grad_model = _PresenceModel()
        if rank == 1:
            requires_grad_model.right.requires_grad_(False)
        requires_grad_divergence_detected = False
        try:
            synchronize_gradients(
                requires_grad_model,
                local_sample_count=1,
                context=context,
            )
        except DistributedContractError as exc:
            requires_grad_divergence_detected = (
                "requires_grad differs across ranks" in str(exc)
            )
        assert requires_grad_divergence_detected

        assert any_rank_failed(rank == 1, context)
        context.barrier()
        if context.is_primary:
            Path(result_path).write_text(
                json.dumps(
                    {
                        "status": "PASS",
                        "world_size": world_size,
                        "global_sample_count": sync_report.global_sample_count,
                        "local_sample_counts": [2, 3],
                        "max_gradient_error": max_gradient_error,
                        "presence_divergence_detected": True,
                        "requires_grad_divergence_detected": True,
                        "parameter_broadcast_verified": True,
                        "global_failure_flag_verified": True,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
    finally:
        context.destroy()


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _test_local_centering_counterexample() -> float:
    """Show that independently centered rank losses are mathematically wrong."""

    group_features = (
        torch.tensor([0.0, 1.0], dtype=torch.float64),
        torch.tensor([10.0, 11.0, 12.0], dtype=torch.float64),
    )
    group_energies = (
        torch.tensor([0.0, 1.0], dtype=torch.complex128),
        torch.tensor([10.0, 11.0, 12.0], dtype=torch.complex128),
    )

    global_weight = nn.Parameter(torch.tensor(0.7, dtype=torch.float64))
    all_features = torch.cat(group_features)
    all_energies = torch.cat(group_energies)
    all_log_psi = torch.complex(
        global_weight * all_features, torch.zeros_like(all_features)
    )
    correct = torch.autograd.grad(
        vmc_surrogate_loss(all_energies, all_log_psi), global_weight
    )[0]

    locally_centered = torch.zeros((), dtype=torch.float64)
    total = sum(len(values) for values in group_features)
    for features, energies in zip(group_features, group_energies):
        local_weight = nn.Parameter(torch.tensor(0.7, dtype=torch.float64))
        local_log_psi = torch.complex(
            local_weight * features, torch.zeros_like(features)
        )
        local_gradient = torch.autograd.grad(
            vmc_surrogate_loss(energies, local_log_psi), local_weight
        )[0]
        locally_centered += len(features) * local_gradient / total
    discrepancy = float(torch.abs(correct - locally_centered))
    assert discrepancy > 10.0, discrepancy
    return discrepancy


def _test_seed_derivation() -> None:
    purposes = ("sampler", "local_energy", "calibration", "gradient_audit")
    first = derive_rank_seed(
        20260729, rank=3, purpose="sampler", stream=7
    )
    second = derive_rank_seed(
        20260729, rank=3, purpose="sampler", stream=7
    )
    assert first == second
    assert first == 4287923093249047838
    values = {
        derive_rank_seed(
            20260729, rank=rank, purpose=purpose, stream=stream
        )
        for rank in range(16)
        for purpose in purposes
        for stream in range(2)
    }
    assert len(values) == 16 * len(purposes) * 2


def _test_single_process_contract() -> None:
    saved = {
        name: os.environ.get(name)
        for name in ("WORLD_SIZE", "RANK", "LOCAL_RANK")
    }
    try:
        for name in saved:
            os.environ.pop(name, None)
        context = DistributedContext.from_torchrun_env(device="cpu")
        assert not context.enabled
        model = _TinyWavefunction(root_state=True)
        features, energies = _rank_data(0)
        loss = distributed_vmc_local_sum_loss(
            energies, model(features), context
        )
        loss.backward()
        report = synchronize_gradients(
            model,
            local_sample_count=len(energies),
            context=context,
        )

        oracle = _TinyWavefunction(root_state=True)
        vmc_surrogate_loss(energies, oracle(features)).backward()
        for (name, parameter), (oracle_name, expected) in zip(
            model.named_parameters(), oracle.named_parameters()
        ):
            assert name == oracle_name
            if expected.grad is None:
                assert parameter.grad is None
            else:
                torch.testing.assert_close(
                    parameter.grad, expected.grad, rtol=2e-13, atol=2e-13
                )
        assert report.global_sample_count == len(energies)
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _test_raw_trace_global_diagnostics() -> dict[str, float]:
    """Reject averaging rank-local R-hat when ranks occupy different modes."""

    generator = torch.Generator().manual_seed(1)
    rank_zero = 0.1 * torch.randn(4, 128, generator=generator)
    rank_one = 10.0 + 0.1 * torch.randn(4, 128, generator=generator)
    local_zero = diagnose_raw_chain_traces(
        {"mode": rank_zero}, min_draws=32
    )["mode"]
    local_one = diagnose_raw_chain_traces(
        {"mode": rank_one}, min_draws=32
    )["mode"]
    global_row = diagnose_raw_chain_traces(
        {"mode": torch.cat((rank_zero, rank_one), dim=0)},
        min_draws=32,
    )["mode"]
    assert float(local_zero["split_rhat"]) <= 1.05
    assert float(local_one["split_rhat"]) <= 1.05
    assert float(global_row["split_rhat"]) > 1.5
    assert float(global_row["ess"]) < min(
        float(local_zero["ess"]), float(local_one["ess"])
    )
    return {
        "rank0_split_rhat": float(local_zero["split_rhat"]),
        "rank1_split_rhat": float(local_one["split_rhat"]),
        "global_split_rhat": float(global_row["split_rhat"]),
        "global_ess": float(global_row["ess"]),
    }


def main() -> None:
    local_centering_error = _test_local_centering_counterexample()
    _test_seed_derivation()
    _test_single_process_contract()
    trace_diagnostics = _test_raw_trace_global_diagnostics()
    with tempfile.TemporaryDirectory(prefix="nsanqs-dist-verify-") as tmp:
        result_path = Path(tmp) / "distributed-result.json"
        mp.spawn(
            _distributed_worker,
            args=(2, _free_local_port(), str(result_path)),
            nprocs=2,
            join=True,
        )
        result = json.loads(result_path.read_text(encoding="utf-8"))
    assert result["status"] == "PASS"
    result["local_centering_counterexample_gradient_error"] = (
        local_centering_error
    )
    result["seed_derivation_verified"] = True
    result["single_process_contract_verified"] = True
    result["raw_trace_global_diagnostics"] = trace_diagnostics
    print(json.dumps(result, sort_keys=True))
    print("sampler-aware distributed verification: PASS")


if __name__ == "__main__":
    main()

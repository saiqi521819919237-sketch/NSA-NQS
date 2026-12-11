"""CPU/Gloo oracle tests for global sampler diagnostics."""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import tempfile

import torch
import torch.multiprocessing as mp

from nsanqs.sampler_aware.config import HamiltonianConfig, ModelConfig
from nsanqs.sampler_aware.distributed import (
    DistributedContext,
    DistributedContractError,
    all_gather_equal_tensor,
    any_rank_failed,
)
from nsanqs.sampler_aware.model import SamplerAwareNSANQS
from nsanqs.sampler_aware.distributed_diagnostics import (
    DISTRIBUTED_DIAGNOSTIC_PROTOCOL,
    acceptance_from_raw_chain_counts,
    globalize_diagnostic_probe,
)
from nsanqs.sampler_aware.sampler import (
    SamplerDiagnostics,
    diagnose_raw_chain_traces,
)


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as handle:
        handle.bind(("127.0.0.1", 0))
        return int(handle.getsockname()[1])


def _rank_traces(rank: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(20260729)
    base = torch.randn(8, 128, generator=generator)[
        rank * 4 : (rank + 1) * 4
    ]
    return {
        "log_probability": base + 10.0 * rank,
        "doublon_count": 0.1 * base + 2.0 * rank,
        "staggered_spin": 0.5 * base - 5.0 * rank,
    }


def _rank_counts(rank: int) -> dict[str, list[int]]:
    proposals = [100 + 4 * rank + chain for chain in range(4)]
    self_loops = [5 + (chain % 2) for chain in range(4)]
    stage1_pass = [50 + rank + chain for chain in range(4)]
    stage2_accept = [25 + rank + chain for chain in range(4)]
    return {
        "proposals": proposals,
        "self_loops": self_loops,
        "stage1_pass": stage1_pass,
        "stage2_accept": stage2_accept,
        "full_nsa_evals": stage1_pass.copy(),
    }


def _synthetic_target_identity() -> dict[str, object]:
    return {
        "protocol": "NSA-NQS-DIAGNOSTIC-TARGET-v1",
        "module_type": "single-process-pass-through",
        "parameter_version": 17,
        "target_variant": "full_nsa",
        "nsa_residual_ablation_enabled": False,
        "training": False,
        "hamiltonian_config": {},
        "model_config": {},
    }


def _local_probe(
    rank: int,
    target_identity: dict[str, object] | None = None,
) -> dict[str, object]:
    traces = _rank_traces(rank)
    counts = _rank_counts(rank)
    return {
        "parameter_version": 17,
        "sweeps": 8,
        "draws_per_chain": 128,
        "proposal_rounds_per_sweep": 16.0,
        "trace_unit": "one_proposal_round_per_chain",
        "minimum_draws_required": 32,
        "observables": diagnose_raw_chain_traces(
            traces, min_draws=32
        ),
        "acceptance": acceptance_from_raw_chain_counts(counts),
        "_raw_target_identity": (
            _synthetic_target_identity()
            if target_identity is None
            else target_identity
        ),
        "_raw_chain_traces": traces,
        "_raw_acceptance_counts": counts,
    }


def _target_model() -> SamplerAwareNSANQS:
    torch.manual_seed(20260729)
    model = SamplerAwareNSANQS(
        HamiltonianConfig(
            lx=2,
            ly=2,
            U=4.0,
            n_up=2,
            n_down=2,
        ),
        ModelConfig(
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
        ),
    )
    model.parameter_version = 17
    model.eval()
    return model


def _coordinated_raise_if_error(
    context: DistributedContext,
    error: Exception | None,
    *,
    phase: str,
) -> None:
    if not any_rank_failed(error is not None, context):
        return
    messages = context.all_gather_object(
        None if error is None else f"{type(error).__name__}: {error}"
    )
    raise DistributedContractError(f"{phase} failed: {messages}")


def _expect_collective_failure(
    context: DistributedContext,
    callback: object,
) -> None:
    detected = False
    try:
        callback()
    except DistributedContractError:
        detected = True
    assert detected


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
        target_module = _target_model()

        def probe(rank_value: int) -> dict[str, object]:
            return _local_probe(
                rank_value,
                target_module.diagnostic_target_identity(),
            )

        def globalize(
            probe: dict[str, object],
            *,
            local_start: int | None = None,
        ) -> dict[str, object]:
            return globalize_diagnostic_probe(
                probe,
                context,
                target_module=target_module,
                global_chains=8,
                local_chain_start=(
                    rank * 4 if local_start is None else local_start
                ),
                return_raw_traces=True,
            )

        local_probe = probe(rank)
        global_report = globalize(local_probe)

        expected_traces = {
            name: torch.cat(
                (_rank_traces(0)[name], _rank_traces(1)[name]), dim=0
            )
            for name in sorted(_rank_traces(0))
        }
        expected_counts = {
            key: _rank_counts(0)[key] + _rank_counts(1)[key]
            for key in _rank_counts(0)
        }
        expected_observables = diagnose_raw_chain_traces(
            expected_traces, min_draws=32
        )
        expected_acceptance = acceptance_from_raw_chain_counts(
            expected_counts
        )

        oracle_error: Exception | None = None
        try:
            assert global_report["observables"] == expected_observables
            assert global_report["acceptance"] == expected_acceptance
            assert [
                row["chain_id"]
                for row in global_report["acceptance"]["per_chain"]
            ] == list(range(8))
            for name, expected in expected_traces.items():
                torch.testing.assert_close(
                    global_report["_raw_chain_traces"][name], expected
                )
            assert (
                global_report["_raw_acceptance_counts"]
                == expected_counts
            )
            evidence = global_report["distributed_evidence"]
            assert evidence["protocol"] == DISTRIBUTED_DIAGNOSTIC_PROTOCOL
            assert evidence["world_size"] == 2
            assert evidence["global_chains"] == 8
            assert evidence["rank_chain_ranges"] == [
                {"rank": 0, "start": 0, "stop": 4},
                {"rank": 1, "start": 4, "stop": 8},
            ]
            assert (
                evidence["target_state_consistency"]["status"]
                == "exact_module_state_verified"
            )
            assert (
                evidence["target_state_consistency"][
                    "max_abs_difference"
                ]
                == 0.0
            )
            assert (
                evidence["target_identity"]
                == target_module.diagnostic_target_identity()
                == global_report["_raw_target_identity"]
            )
            local_rhat = float(
                local_probe["observables"]["log_probability"][
                    "split_rhat"
                ]
            )
            global_rhat = float(
                global_report["observables"]["log_probability"][
                    "split_rhat"
                ]
            )
            assert local_rhat <= 1.05
            assert global_rhat > 1.5
        except Exception as error:
            oracle_error = error
        _coordinated_raise_if_error(
            context, oracle_error, phase="explicit-concat-oracle"
        )

        parameter_mismatch = probe(rank)
        parameter_mismatch["parameter_version"] = 17 + rank
        _expect_collective_failure(
            context,
            lambda: globalize(parameter_mismatch),
        )

        key_mismatch = probe(rank)
        if rank == 1:
            key_mismatch["_raw_chain_traces"].pop("doublon_count")
        _expect_collective_failure(
            context,
            lambda: globalize(key_mismatch),
        )

        missing_production_observable = probe(rank)
        missing_production_observable["_raw_chain_traces"].pop(
            "staggered_spin"
        )
        _expect_collective_failure(
            context,
            lambda: globalize(missing_production_observable),
        )

        shape_mismatch = probe(rank)
        if rank == 1:
            shape_mismatch["draws_per_chain"] = 64
            shape_mismatch["proposal_rounds_per_sweep"] = 8.0
            shape_mismatch["_raw_chain_traces"] = {
                name: values[:, :64]
                for name, values in shape_mismatch[
                    "_raw_chain_traces"
                ].items()
            }
        _expect_collective_failure(
            context,
            lambda: globalize(shape_mismatch),
        )

        dtype_mismatch = probe(rank)
        if rank == 1:
            dtype_mismatch["_raw_chain_traces"] = {
                name: values.to(torch.float64)
                for name, values in dtype_mismatch[
                    "_raw_chain_traces"
                ].items()
            }
        _expect_collective_failure(
            context,
            lambda: globalize(dtype_mismatch),
        )

        acceptance_mismatch = probe(rank)
        if rank == 1:
            acceptance_mismatch["acceptance"][
                "overall_acceptance_max"
            ] = 0.999
        _expect_collective_failure(
            context,
            lambda: globalize(acceptance_mismatch),
        )

        full_request_mismatch = probe(rank)
        if rank == 1:
            full_request_mismatch["_raw_acceptance_counts"][
                "full_nsa_evals"
            ][0] += 1
        _expect_collective_failure(
            context,
            lambda: globalize(full_request_mismatch),
        )

        _expect_collective_failure(
            context,
            lambda: globalize(
                probe(rank),
                local_start=rank * 4 + (1 if rank == 1 else 0),
            ),
        )

        stale_probe = probe(rank)
        stale_probe["parameter_version"] = 16
        stale_probe["_raw_target_identity"] = {
            **stale_probe["_raw_target_identity"],
            "parameter_version": 16,
        }
        _expect_collective_failure(
            context,
            lambda: globalize(stale_probe),
        )

        if rank == 1:
            target_module.set_nsa_residual_ablation(True)
        _expect_collective_failure(
            context,
            lambda: globalize(probe(rank)),
        )
        if rank == 1:
            target_module.set_nsa_residual_ablation(False)

        if rank == 1:
            target_module.train()
        _expect_collective_failure(
            context,
            lambda: globalize(probe(rank)),
        )
        if rank == 1:
            target_module.eval()

        if rank == 1:
            target_module.surrogate_median_logabs.fill_(0.0)
        _expect_collective_failure(
            context,
            lambda: globalize(probe(rank)),
        )
        if rank == 1:
            target_module.surrogate_median_logabs.fill_(float("nan"))

        target_parameter = next(target_module.parameters())
        original_target_parameter = target_parameter.detach().clone()
        if rank == 1:
            with torch.no_grad():
                target_parameter.add_(1.0)
        _expect_collective_failure(
            context,
            lambda: globalize(probe(rank)),
        )
        if rank == 1:
            with torch.no_grad():
                target_parameter.copy_(original_target_parameter)

        _expect_collective_failure(
            context,
            lambda: all_gather_equal_tensor(
                torch.ones((2, 2), dtype=torch.float64),
                context,
                concatenate_dimension=rank,
            ),
        )

        if context.is_primary:
            result = {
                "status": "PASS",
                "world_size": world_size,
                "global_chains": 8,
                "global_split_rhat": float(
                    global_report["observables"]["log_probability"][
                        "split_rhat"
                    ]
                ),
                "rank0_local_split_rhat": float(
                    _local_probe(0)["observables"]["log_probability"][
                        "split_rhat"
                    ]
                ),
                "rank1_local_split_rhat": float(
                    _local_probe(1)["observables"]["log_probability"][
                        "split_rhat"
                    ]
                ),
                "explicit_concat_oracle": True,
                "global_chain_ids_verified": True,
                "distributed_evidence_verified": True,
                "parameter_mismatch_rejected": True,
                "trace_key_mismatch_rejected": True,
                "missing_production_observable_rejected": True,
                "trace_shape_mismatch_rejected": True,
                "trace_dtype_mismatch_rejected": True,
                "acceptance_mismatch_rejected": True,
                "full_request_mismatch_rejected": True,
                "chain_topology_mismatch_rejected": True,
                "stale_target_version_rejected": True,
                "ablation_target_mismatch_rejected": True,
                "training_mode_mismatch_rejected": True,
                "nonfinite_buffer_mismatch_rejected": True,
                "target_state_mismatch_rejected": True,
                "concat_dimension_mismatch_rejected": True,
            }
            result_error: Exception | None = None
            try:
                Path(result_path).write_text(
                    json.dumps(result, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
            except Exception as error:
                result_error = error
        else:
            result_error = None
        _coordinated_raise_if_error(
            context, result_error, phase="result-write"
        )
        context.barrier()
    finally:
        context.destroy()


def _verify_single_process() -> None:
    context = DistributedContext(
        enabled=False,
        rank=0,
        local_rank=0,
        world_size=1,
        backend=None,
        device=torch.device("cpu"),
    )
    local_probe = _local_probe(0)
    global_report = globalize_diagnostic_probe(
        local_probe,
        context,
        target_module=None,
        global_chains=4,
        local_chain_start=0,
        return_raw_traces=True,
    )
    assert set(global_report) == set(local_probe)
    for key, value in local_probe.items():
        if key == "observables":
            assert global_report[key] == value
        elif key == "acceptance":
            assert global_report[key] == value
        elif key == "_raw_chain_traces":
            for name, traces in value.items():
                torch.testing.assert_close(
                    global_report[key][name], traces
                )
        else:
            assert global_report[key] == value


def _verify_acceptance_builder_matches_sampler() -> None:
    diagnostics = SamplerDiagnostics(num_chains=3)
    start = diagnostics.snapshot()
    diagnostics.record_proposal(0, self_loop=False)
    diagnostics.record_proposal(0, self_loop=False)
    diagnostics.record_stage1_pass([0])
    diagnostics.record_stage2_accept([0])
    diagnostics.record_proposal(1, self_loop=True)
    diagnostics.record_proposal(1, self_loop=False)
    diagnostics.record_proposal(2, self_loop=False)
    diagnostics.record_proposal(2, self_loop=False)
    diagnostics.record_stage1_pass([2])
    end = diagnostics.snapshot()
    raw_counts = {
        key: [now - old for now, old in zip(end[key], start[key])]
        for key in end
    }
    assert (
        acceptance_from_raw_chain_counts(raw_counts)
        == diagnostics.interval_as_dict(start)
    )


def main() -> None:
    if not __debug__:
        raise RuntimeError(
            "distributed diagnostic verification forbids optimized Python"
        )
    _verify_acceptance_builder_matches_sampler()
    _verify_single_process()
    with tempfile.TemporaryDirectory(
        prefix="nsanqs-distributed-diagnostics-"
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
    result["acceptance_builder_matches_sampler"] = True
    result["single_process_identity_verified"] = True
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    print("distributed global diagnostic verification: PASS")


if __name__ == "__main__":
    main()

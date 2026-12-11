"""Two-GPU/NCCL verification for global sampler diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from nsanqs.sampler_aware.distributed import (
    DistributedContext,
    DistributedContractError,
)
from nsanqs.sampler_aware.distributed_diagnostics import (
    DISTRIBUTED_DIAGNOSTIC_PROTOCOL,
    acceptance_from_raw_chain_counts,
    globalize_diagnostic_probe,
)
from nsanqs.sampler_aware.sampler import diagnose_raw_chain_traces
from nsanqs.tools.verify_sampler_aware_distributed_diagnostics import (
    _coordinated_raise_if_error,
    _local_probe,
    _rank_counts,
    _rank_traces,
    _target_model,
)


def _expect_collective_failure(
    context: DistributedContext,
    callback: object,
) -> None:
    detected = False
    try:
        callback()
    except DistributedContractError:
        detected = True
    if not detected:
        raise AssertionError(
            "the NCCL diagnostic contract accepted an invalid input"
        )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-json", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    if not __debug__:
        raise RuntimeError(
            "distributed CUDA diagnostic verification forbids optimized Python"
        )
    args = _parse_args()
    context = DistributedContext.from_torchrun_env(timeout_seconds=180)
    try:
        if (
            context.world_size != 2
            or context.backend != "nccl"
            or context.device.type != "cuda"
        ):
            raise RuntimeError(
                "CUDA diagnostic verification requires exactly two NCCL ranks"
            )
        target_module = _target_model().to(context.device)

        def probe() -> dict[str, object]:
            return _local_probe(
                context.rank,
                target_module.diagnostic_target_identity(),
            )

        def globalize(local_probe: dict[str, object]) -> dict[str, object]:
            return globalize_diagnostic_probe(
                local_probe,
                context,
                target_module=target_module,
                global_chains=8,
                local_chain_start=context.rank * 4,
                return_raw_traces=True,
            )

        global_report = globalize(probe())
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
            if global_report["observables"] != expected_observables:
                raise AssertionError(
                    "NCCL global observables differ from the concat oracle"
                )
            if global_report["acceptance"] != expected_acceptance:
                raise AssertionError(
                    "NCCL global acceptance differs from the count oracle"
                )
            for name, expected in expected_traces.items():
                torch.testing.assert_close(
                    global_report["_raw_chain_traces"][name], expected
                )
            if global_report["_raw_acceptance_counts"] != expected_counts:
                raise AssertionError("NCCL raw counts are not rank ordered")
            evidence = global_report["distributed_evidence"]
            if evidence["protocol"] != DISTRIBUTED_DIAGNOSTIC_PROTOCOL:
                raise AssertionError("NCCL report protocol mismatch")
            if (
                evidence["target_identity"]
                != target_module.diagnostic_target_identity()
            ):
                raise AssertionError("NCCL target identity is not bound")
            if (
                evidence["target_state_consistency"]["status"]
                != "exact_module_state_verified"
            ):
                raise AssertionError("NCCL target state was not verified")
        except Exception as error:
            oracle_error = error
        _coordinated_raise_if_error(
            context, oracle_error, phase="cuda-explicit-concat-oracle"
        )

        if context.rank == 1:
            target_module.set_nsa_residual_ablation(True)
        _expect_collective_failure(context, lambda: globalize(probe()))
        if context.rank == 1:
            target_module.set_nsa_residual_ablation(False)

        parameter = next(target_module.parameters())
        original_parameter = parameter.detach().clone()
        if context.rank == 1:
            with torch.no_grad():
                parameter.add_(1.0)
        _expect_collective_failure(context, lambda: globalize(probe()))
        if context.rank == 1:
            with torch.no_grad():
                parameter.copy_(original_parameter)

        if context.rank == 1:
            target_module.to("cpu")
        _expect_collective_failure(context, lambda: globalize(probe()))
        if context.rank == 1:
            target_module.to(context.device)

        result = {
            "status": "PASS",
            "backend": context.backend,
            "world_size": context.world_size,
            "global_chains": 8,
            "global_split_rhat": float(
                global_report["observables"]["log_probability"]["split_rhat"]
            ),
            "explicit_concat_oracle": True,
            "gpu_to_cpu_trace_transfer_verified": True,
            "nccl_object_collectives_verified": True,
            "target_identity_verified": True,
            "ablation_target_mismatch_rejected": True,
            "target_tensor_mismatch_rejected": True,
            "wrong_rank_local_device_rejected": True,
        }
        write_error: Exception | None = None
        if context.is_primary:
            try:
                args.output_json.parent.mkdir(parents=True, exist_ok=False)
                args.output_json.write_text(
                    json.dumps(result, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
            except Exception as error:
                write_error = error
        _coordinated_raise_if_error(
            context, write_error, phase="cuda-result-write"
        )
        context.barrier()
        if context.is_primary:
            print(json.dumps(result, sort_keys=True, allow_nan=False))
            print("distributed CUDA global diagnostic verification: PASS")
    finally:
        context.destroy()


if __name__ == "__main__":
    main()

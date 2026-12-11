"""CPU/Gloo oracle checks for global stage-gate accounting."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import socket
from types import SimpleNamespace
import tempfile

import torch
import torch.multiprocessing as mp

from nsanqs.sampler_aware.distributed import (
    DistributedContext,
    DistributedContractError,
)
from nsanqs.sampler_aware.distributed_stage_control import (
    DISTRIBUTED_STAGE_CONTROL_PROTOCOL,
    audit_summary_between,
    global_audit_gate_view,
    global_audit_snapshot,
    global_sampler_gate_view,
    run_rank0_decision,
)


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as handle:
        handle.bind(("127.0.0.1", 0))
        return int(handle.getsockname()[1])


def _sampler(rank: int) -> object:
    return SimpleNamespace(
        stats=SimpleNamespace(
            proposals=100 + 10 * rank,
            self_loops=5 + rank,
            full_nsa_evals=30 + 2 * rank,
            chain_resets=rank,
        )
    )


def _audit_estimator(rank: int) -> object:
    errors = (
        [(0.2, -0.1), (-0.3, 0.4)]
        if rank == 0
        else [(0.5, -0.2), (0.1, 0.3), (-0.4, 0.2)]
    )
    return SimpleNamespace(
        audit_snapshot=lambda: {
            "num_audits": len(errors),
            "real_sum": math.fsum(real for real, _ in errors),
            "real_sq_sum": math.fsum(real * real for real, _ in errors),
            "imag_sum": math.fsum(imag for _, imag in errors),
            "imag_sq_sum": math.fsum(imag * imag for _, imag in errors),
        }
    )


def _expect_failure(callback: object) -> None:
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
        sampler_view = global_sampler_gate_view(
            _sampler(rank), context
        )
        assert sampler_view.stats.proposals == 210
        assert sampler_view.stats.self_loops == 11
        assert sampler_view.stats.full_nsa_evals == 62
        assert sampler_view.stats.chain_resets == 1

        audit_snapshot = global_audit_snapshot(
            _audit_estimator(rank), context
        )
        audit_view = global_audit_gate_view(
            _audit_estimator(rank), context
        )
        summary = audit_view.audit_summary_since()
        explicit_real = [0.2, -0.3, 0.5, 0.1, -0.4]
        explicit_imag = [-0.1, 0.4, -0.2, 0.3, 0.2]

        def expected_mean_se(
            values: list[float],
        ) -> tuple[float, float]:
            mean = math.fsum(values) / len(values)
            variance = math.fsum(
                (value - mean) ** 2 for value in values
            ) / (len(values) - 1)
            return mean, math.sqrt(variance / len(values))

        real_mean, real_se = expected_mean_se(explicit_real)
        imag_mean, imag_se = expected_mean_se(explicit_imag)
        assert summary["audit_count"] == 5
        assert math.isclose(
            summary["audit_error_real_mean"], real_mean, abs_tol=1e-15
        )
        assert math.isclose(
            summary["audit_error_real_se"], real_se, abs_tol=1e-15
        )
        assert math.isclose(
            summary["audit_error_imag_mean"], imag_mean, abs_tol=1e-15
        )
        assert math.isclose(
            summary["audit_error_imag_se"], imag_se, abs_tol=1e-15
        )
        assert audit_summary_between(
            audit_snapshot, audit_snapshot
        ) == {
            "audit_count": 0,
            "audit_error_real_mean": None,
            "audit_error_real_se": None,
            "audit_error_imag_mean": None,
            "audit_error_imag_se": None,
        }

        def decision_callback() -> dict[str, object]:
            if rank != 0:
                raise AssertionError(
                    "non-primary rank executed the stage decision"
                )
            return {
                "protocol": DISTRIBUTED_STAGE_CONTROL_PROTOCOL,
                "passed": True,
                "global_proposals": sampler_view.stats.proposals,
                "global_audit_count": summary["audit_count"],
            }

        decision = run_rank0_decision(
            context,
            decision_callback,
            phase="positive_gate_oracle",
        )
        decisions = context.all_gather_object(decision)
        assert decisions[0] == decisions[1]

        invalid_sampler = _sampler(rank)
        if rank == 1:
            invalid_sampler.stats.proposals = float("nan")
        _expect_failure(
            lambda: global_sampler_gate_view(
                invalid_sampler, context
            )
        )

        _expect_failure(
            lambda: run_rank0_decision(
                context,
                lambda: (
                    (_ for _ in ()).throw(
                        ValueError("intentional rank-zero failure")
                    )
                    if rank == 0
                    else {"must_not_run": True}
                ),
                phase="negative_gate_oracle",
            )
        )

        if context.is_primary:
            Path(result_path).write_text(
                json.dumps(
                    {
                        "status": "PASS",
                        "protocol": (
                            DISTRIBUTED_STAGE_CONTROL_PROTOCOL
                        ),
                        "world_size": world_size,
                        "global_sampler_totals_verified": True,
                        "global_audit_moments_verified": True,
                        "rank0_only_gate_decision_verified": True,
                        "rank_local_invalid_counter_rejected": True,
                        "rank0_decision_failure_coordinated": True,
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
            "distributed stage-control verification forbids optimized Python"
        )
    with tempfile.TemporaryDirectory(
        prefix="nsanqs-distributed-stage-control-"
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
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    print("distributed global stage-control verification: PASS")


if __name__ == "__main__":
    main()

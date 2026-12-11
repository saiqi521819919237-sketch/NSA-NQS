"""Globally diagnosed fixed-target recovery for sampler-parallel training.

Every rank advances only its own Markov chains.  At each rolling-window check
the raw traces are concatenated in deterministic rank order, so ESS and R-hat
are computed for the union of chains before a convergence decision is made.
The shared decision keeps all ranks on the same sweep schedule.  If ordinary
single-temperature recovery fails, the existing bounded parallel-tempering
kernel is used locally on each shard while its cold-replica traces are judged
globally.

No transition probability, diagnostic estimator, or qualification threshold
is redefined here.
"""

from __future__ import annotations

import math
from statistics import median
from typing import Mapping

import torch

from .distributed import (
    DistributedContext,
    DistributedContractError,
    all_gather_equal_tensor,
    assert_module_state_consistent,
    any_rank_failed,
)
from .profiling import StepCostLedger
from .sampler import (
    DelayedAcceptanceSampler,
    diagnose_raw_chain_traces,
)
from .distributed_training_evidence import (
    run_rank0_stateful_controller,
)


DISTRIBUTED_RECOVERY_PROTOCOL = "NSA-NQS-DISTRIBUTED-RECOVERY-v1"
_TRACE_KEYS = {
    "log_probability",
    "doublon_count",
    "staggered_spin",
}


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
    raise DistributedContractError(
        f"distributed recovery phase {phase!r} failed: {messages}"
    )


def _sweep_error_guard(
    context: DistributedContext,
    error: Exception | None,
    phase: str,
) -> None:
    _coordinated_raise_if_error(context, error, phase=phase)


def _global_trace_diagnostics(
    raw_traces: dict[str, torch.Tensor],
    min_draws: int,
    context: DistributedContext,
    *,
    local_chain_count: int,
) -> dict[str, dict[str, object]]:
    """Diagnose one rank-ordered union of rolling-window traces."""

    local_error: Exception | None = None
    try:
        if set(raw_traces) != _TRACE_KEYS:
            raise ValueError(
                "recovery traces must contain the production observable set"
            )
        shapes = set()
        for name, values in raw_traces.items():
            if (
                not isinstance(values, torch.Tensor)
                or values.layout != torch.strided
                or values.ndim != 2
                or not values.is_floating_point()
            ):
                raise TypeError(
                    f"recovery trace {name!r} must be a floating tensor "
                    "with shape [chains, draws]"
                )
            shapes.add(tuple(int(value) for value in values.shape))
        if len(shapes) != 1:
            raise ValueError("rank-local recovery trace shapes differ")
        shape = next(iter(shapes))
        if shape != (int(local_chain_count), int(min_draws)):
            raise ValueError(
                "recovery trace shape disagrees with chain/window contract"
            )
    except Exception as error:
        local_error = error
    _coordinated_raise_if_error(
        context, local_error, phase="trace_validation"
    )

    metadata = {
        "trace_keys": tuple(sorted(raw_traces)),
        "shape": shape,
        "min_draws": int(min_draws),
        "dtypes": tuple(
            (name, str(raw_traces[name].dtype))
            for name in sorted(raw_traces)
        ),
    }
    metadata_by_rank = context.all_gather_object(metadata)
    if any(
        value != metadata_by_rank[0] for value in metadata_by_rank[1:]
    ):
        raise DistributedContractError(
            "recovery trace metadata differs across ranks: "
            f"{metadata_by_rank}"
        )

    gathered: dict[str, torch.Tensor] = {}
    for name in sorted(raw_traces):
        preparation_error: Exception | None = None
        local_tensor: torch.Tensor | None = None
        try:
            local_tensor = raw_traces[name].to(context.device)
        except Exception as error:
            preparation_error = error
        _coordinated_raise_if_error(
            context,
            preparation_error,
            phase=f"trace_preparation:{name}",
        )
        if not isinstance(local_tensor, torch.Tensor):
            raise DistributedContractError(
                "recovery trace preparation returned no tensor"
            )
        gathered[name] = all_gather_equal_tensor(
            local_tensor,
            context,
            concatenate_dimension=0,
        ).cpu()

    report: dict[str, dict[str, object]] | None = None
    diagnostic_error: Exception | None = None
    if context.is_primary:
        try:
            report = diagnose_raw_chain_traces(
                gathered,
                min_draws=int(min_draws),
            )
        except Exception as error:
            diagnostic_error = error
    _coordinated_raise_if_error(
        context, diagnostic_error, phase="global_trace_diagnostics"
    )
    report = context.broadcast_object(report, source_rank=0)
    if not isinstance(report, dict):
        raise DistributedContractError(
            "global recovery diagnostics are malformed"
        )
    return report


def _global_acceptance(
    local_acceptance: Mapping[str, object],
    context: DistributedContext,
    *,
    local_chain_count: int,
) -> dict[str, object]:
    reports = context.all_gather_object(dict(local_acceptance))
    rows: list[dict[str, object]] = []
    rates: list[float] = []
    no_legal: list[int] = []
    no_accepts: list[int] = []
    for rank, report in enumerate(reports):
        local_rows = report.get("per_chain")
        if not isinstance(local_rows, list) or len(local_rows) != local_chain_count:
            raise DistributedContractError(
                "rank-local recovery acceptance has the wrong chain count"
            )
        offset = rank * local_chain_count
        for expected_id, row in enumerate(local_rows):
            if not isinstance(row, Mapping):
                raise DistributedContractError(
                    "rank-local acceptance row is malformed"
                )
            if row.get("chain_id") != expected_id:
                raise DistributedContractError(
                    "rank-local acceptance chain ids are not contiguous"
                )
            global_row = dict(row)
            global_row["chain_id"] = offset + expected_id
            rows.append(global_row)
            rate = global_row.get("overall_acceptance")
            if rate is not None:
                if (
                    isinstance(rate, bool)
                    or not isinstance(rate, (int, float))
                    or not math.isfinite(float(rate))
                    or not 0.0 <= float(rate) <= 1.0
                ):
                    raise DistributedContractError(
                        "rank-local acceptance rate is invalid"
                    )
                rates.append(float(rate))
        for value in report.get("chains_without_legal_proposals", []):
            no_legal.append(offset + int(value))
        for value in report.get("chains_without_accepts", []):
            no_accepts.append(offset + int(value))
    return {
        "per_chain": rows,
        "overall_acceptance_min": min(rates) if rates else None,
        "overall_acceptance_median": median(rates) if rates else None,
        "overall_acceptance_max": max(rates) if rates else None,
        "chains_without_legal_proposals": no_legal,
        "chains_without_accepts": no_accepts,
    }


def _aggregate_parallel_tempering_metadata(
    recovery: dict[str, object],
    recoveries: list[Mapping[str, object]],
) -> None:
    swap_rows_by_rank = [
        value.get("swap_pairs") for value in recoveries
    ]
    if any(not isinstance(rows, list) for rows in swap_rows_by_rank):
        raise DistributedContractError(
            "parallel-tempering swap evidence is malformed"
        )
    reference_rows = swap_rows_by_rank[0]
    aggregated_rows = []
    for index, reference in enumerate(reference_rows):
        if not isinstance(reference, Mapping):
            raise DistributedContractError(
                "parallel-tempering swap row is malformed"
            )
        attempts = 0
        accepts = 0
        for rows in swap_rows_by_rank:
            row = rows[index]
            if (
                not isinstance(row, Mapping)
                or row.get("left_beta") != reference.get("left_beta")
                or row.get("right_beta") != reference.get("right_beta")
            ):
                raise DistributedContractError(
                    "parallel-tempering beta ladder differs across ranks"
                )
            attempts += int(row["attempts"])
            accepts += int(row["accepts"])
        aggregated_rows.append({
            "left_beta": reference["left_beta"],
            "right_beta": reference["right_beta"],
            "attempts": attempts,
            "accepts": accepts,
            "acceptance": accepts / attempts if attempts else None,
        })
    recovery["swap_pairs"] = aggregated_rows

    origin_rows = [
        value.get("cold_state_origin_fractions")
        for value in recoveries
    ]
    if any(not isinstance(row, list) for row in origin_rows):
        raise DistributedContractError(
            "parallel-tempering origin evidence is malformed"
        )
    if any(len(row) != len(origin_rows[0]) for row in origin_rows):
        raise DistributedContractError(
            "parallel-tempering origin dimensions differ across ranks"
        )
    recovery["cold_state_origin_fractions"] = [
        math.fsum(float(row[index]) for row in origin_rows)
        / len(origin_rows)
        for index in range(len(origin_rows[0]))
    ]
    recovery["hot_support_retries"] = sum(
        int(value.get("hot_support_retries", 0))
        for value in recoveries
    )


def _globalize_recovery_report(
    local_report: Mapping[str, object],
    context: DistributedContext,
    *,
    global_chains: int,
    local_chain_start: int,
    local_chain_count: int,
) -> dict[str, object]:
    reports = context.all_gather_object(dict(local_report))
    common_keys = (
        "parameter_version",
        "sweeps",
        "draws_per_chain",
        "proposal_rounds_per_sweep",
        "ess_fraction_scale",
        "trace_unit",
        "minimum_draws_required",
        "observables",
    )
    for key in common_keys:
        values = [report.get(key) for report in reports]
        if any(value != values[0] for value in values[1:]):
            raise DistributedContractError(
                f"recovery report field {key!r} differs across ranks"
            )
    recoveries = [report.get("recovery") for report in reports]
    if any(not isinstance(value, Mapping) for value in recoveries):
        raise DistributedContractError(
            "rank-local recovery metadata is malformed"
        )
    common_recovery_keys = (
        "mode",
        "converged",
        "window_sweeps",
        "max_sweeps",
        "hard_max_sweeps_with_grace",
        "grace_sweeps",
        "check_interval_sweeps",
        "required_consecutive_good_checks",
        "completed_sweeps",
        "checks",
        "final_quality",
    )
    for key in common_recovery_keys:
        values = [value.get(key) for value in recoveries]
        if any(value != values[0] for value in values[1:]):
            raise DistributedContractError(
                f"recovery metadata {key!r} differs across ranks"
            )

    report = dict(reports[0])
    report["acceptance"] = _global_acceptance(
        local_report["acceptance"],
        context,
        local_chain_count=local_chain_count,
    )
    recovery = dict(recoveries[0])
    if recovery.get("mode") == "parallel_tempering":
        _aggregate_parallel_tempering_metadata(recovery, recoveries)
    report["recovery"] = recovery
    report["distributed_evidence"] = {
        "protocol": DISTRIBUTED_RECOVERY_PROTOCOL,
        "world_size": context.world_size,
        "global_chains": int(global_chains),
        "partition_policy": "equal_contiguous_rank_order_v1",
        "rank_chain_ranges": [
            {
                "rank": rank,
                "start": rank * local_chain_count,
                "stop": (rank + 1) * local_chain_count,
            }
            for rank in range(context.world_size)
        ],
    }
    return report


def run_distributed_sampler_mixing_recovery(
    sampler: DelayedAcceptanceSampler,
    context: DistributedContext,
    *,
    global_chains: int,
    local_chain_start: int,
    cost_ledger: StepCostLedger | None = None,
) -> dict[str, object]:
    """Run the existing bounded recovery with global convergence evidence."""

    if not context.enabled:
        raise ValueError(
            "distributed recovery requires world_size greater than one"
        )
    if not sampler.cfg.mixing_recovery_enabled:
        raise RuntimeError("mixing recovery is disabled")
    local_chain_count = int(sampler.cfg.num_chains)
    if (
        global_chains != local_chain_count * context.world_size
        or local_chain_start != context.rank * local_chain_count
    ):
        raise ValueError(
            "distributed recovery requires an equal contiguous chain partition"
        )
    target_identity = sampler.model.diagnostic_target_identity()
    identities = context.all_gather_object(target_identity)
    if any(value != identities[0] for value in identities[1:]):
        raise DistributedContractError(
            "recovery target identity differs across ranks"
        )
    model_consistency = assert_module_state_consistent(
        sampler.model,
        context,
        atol=0.0,
        rtol=0.0,
    )

    def diagnose(
        raw_traces: dict[str, torch.Tensor],
        min_draws: int,
    ) -> dict[str, dict[str, object]]:
        return _global_trace_diagnostics(
            raw_traces,
            min_draws,
            context,
            local_chain_count=local_chain_count,
        )

    def guard(error: Exception | None, phase: str) -> None:
        _sweep_error_guard(context, error, phase)

    attempts: list[dict[str, object]] = []
    local_single = sampler.run_fixed_target_convergence(
        cost_ledger=cost_ledger,
        trace_diagnostics=diagnose,
        sweep_error_guard=guard,
    )
    single = _globalize_recovery_report(
        local_single,
        context,
        global_chains=global_chains,
        local_chain_start=local_chain_start,
        local_chain_count=local_chain_count,
    )
    attempts.append({
        "mode": "single_temperature",
        "converged": bool(single["recovery"]["converged"]),
        "completed_sweeps": single["recovery"]["completed_sweeps"],
        "final_quality": single["recovery"]["final_quality"],
    })
    final = single
    if (
        not bool(single["recovery"]["converged"])
        and sampler.cfg.parallel_tempering_recovery
    ):
        local_tempering = sampler.run_parallel_tempering_convergence(
            cost_ledger=cost_ledger,
            trace_diagnostics=diagnose,
            sweep_error_guard=guard,
        )
        final = _globalize_recovery_report(
            local_tempering,
            context,
            global_chains=global_chains,
            local_chain_start=local_chain_start,
            local_chain_count=local_chain_count,
        )
        attempts.append({
            "mode": "parallel_tempering",
            "converged": bool(final["recovery"]["converged"]),
            "completed_sweeps": final["recovery"]["completed_sweeps"],
            "final_quality": final["recovery"]["final_quality"],
            "swap_pairs": final["recovery"].get("swap_pairs", []),
        })
    final["recovery"]["attempts"] = attempts
    final["distributed_evidence"]["target_state_consistency"] = {
        "status": "exact_module_state_verified",
        "source_rank": model_consistency.source_rank,
        "tensor_count": model_consistency.tensor_count,
        "max_abs_difference": model_consistency.max_abs_difference,
    }
    final["distributed_evidence"]["target_identity"] = target_identity
    final["adaptation"] = run_rank0_stateful_controller(
        sampler.sweep_controller,
        context,
        lambda: sampler.adapt_from_probe(final),
        phase="distributed_recovery_adaptation",
    )
    return final


__all__ = [
    "DISTRIBUTED_RECOVERY_PROTOCOL",
    "run_distributed_sampler_mixing_recovery",
]

"""Global sample evidence and synchronized stateful decisions for training.

This module is deliberately small.  It does not redefine any VMC, variance,
qualification, or controller formula.  It only:

* concatenates equal rank-local sample batches in deterministic rank order;
* assigns globally unique chain ids to the concatenated batch;
* runs a stateful controller exactly once on rank zero and broadcasts both its
  report and resulting state;
* synchronizes scheduler termination requests at safe step boundaries.

For ``world_size == 1`` every operation returns the original object or invokes
the original callback directly.  That is the zero-regression contract used by
the formal trainer integration.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Mapping, Protocol, Sequence, TypeVar

import torch

from .distributed import (
    DistributedContext,
    DistributedContractError,
    all_gather_equal_tensor,
    any_rank_failed,
)
from .local_energy import ControlVariateLocalEnergy
from .sampler import DelayedAcceptanceSampler, SamplerDiagnostics


DISTRIBUTED_TRAINING_EVIDENCE_PROTOCOL = (
    "NSA-NQS-DISTRIBUTED-TRAINING-EVIDENCE-v1"
)
_T = TypeVar("_T")


class StatefulController(Protocol):
    def state_dict(self) -> dict[str, object]: ...

    def load_state_dict(self, state: Mapping[str, object]) -> None: ...


@dataclass(frozen=True)
class GlobalChainBatch:
    """Rank-ordered union of values and globally unique chain identities."""

    values: torch.Tensor
    chain_ids: torch.Tensor
    global_sample_count: int
    global_chain_count: int
    local_sample_count: int
    local_chain_start: int
    local_chain_count: int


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
        f"distributed training-evidence phase {phase!r} failed: {messages}"
    )


def _validate_partition(
    *,
    context: DistributedContext,
    global_chains: int,
    local_chain_start: int,
    local_chain_count: int,
) -> None:
    if global_chains <= 0 or local_chain_count <= 0:
        raise ValueError("global and local chain counts must be positive")
    if global_chains != local_chain_count * context.world_size:
        raise ValueError(
            "global chains disagree with the equal rank partition"
        )
    expected_start = context.rank * local_chain_count
    if local_chain_start != expected_start:
        raise ValueError(
            "local chain start violates rank-contiguous chain identity"
        )


def globalize_chain_batch(
    local_values: torch.Tensor,
    local_chain_ids: torch.Tensor,
    context: DistributedContext,
    *,
    global_chains: int,
    local_chain_start: int,
    local_chain_count: int,
) -> GlobalChainBatch:
    """Concatenate a rank-local sample vector and offset its chain ids.

    Equal local batch and chain counts are an intentional formal contract.  It
    keeps chain-cluster uncertainty and checkpoint topology unambiguous.
    """

    local_error: Exception | None = None
    try:
        _validate_partition(
            context=context,
            global_chains=int(global_chains),
            local_chain_start=int(local_chain_start),
            local_chain_count=int(local_chain_count),
        )
        if local_values.ndim != 1 or local_chain_ids.ndim != 1:
            raise ValueError("values and chain ids must be one-dimensional")
        if local_values.numel() == 0:
            raise ValueError("rank-local sample batch must be nonempty")
        if local_values.numel() != local_chain_ids.numel():
            raise ValueError("values and chain ids must have equal length")
        if local_chain_ids.dtype != torch.long:
            raise TypeError("chain ids must use torch.long")
        if local_values.device != local_chain_ids.device:
            raise ValueError("values and chain ids must share a device")
        if int(local_chain_ids.min()) < 0:
            raise ValueError("rank-local chain ids must be nonnegative")
        if int(local_chain_ids.max()) >= local_chain_count:
            raise ValueError("rank-local chain id exceeds local chain count")
    except Exception as error:
        local_error = error
    _coordinated_raise_if_error(
        context, local_error, phase="chain_batch_validation"
    )

    if context.world_size == 1:
        return GlobalChainBatch(
            values=local_values,
            chain_ids=local_chain_ids,
            global_sample_count=int(local_values.numel()),
            global_chain_count=int(global_chains),
            local_sample_count=int(local_values.numel()),
            local_chain_start=int(local_chain_start),
            local_chain_count=int(local_chain_count),
        )

    global_values = all_gather_equal_tensor(local_values, context)
    offset_ids = local_chain_ids + int(local_chain_start)
    global_ids = all_gather_equal_tensor(offset_ids, context)
    return GlobalChainBatch(
        values=global_values,
        chain_ids=global_ids,
        global_sample_count=int(global_values.numel()),
        global_chain_count=int(global_chains),
        local_sample_count=int(local_values.numel()),
        local_chain_start=int(local_chain_start),
        local_chain_count=int(local_chain_count),
    )


def globalize_paired_values(
    local_first: torch.Tensor,
    local_second: torch.Tensor,
    context: DistributedContext,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the rank-ordered union of paired replica values."""

    local_error: Exception | None = None
    try:
        if (
            local_first.ndim != 1
            or local_second.ndim != 1
            or local_first.shape != local_second.shape
            or local_first.numel() == 0
        ):
            raise ValueError(
                "paired rank-local values must be equal nonempty vectors"
            )
        if (
            local_first.device != local_second.device
            or local_first.dtype != local_second.dtype
        ):
            raise ValueError(
                "paired rank-local values must share dtype and device"
            )
    except Exception as error:
        local_error = error
    _coordinated_raise_if_error(
        context, local_error, phase="paired_values_validation"
    )
    if context.world_size == 1:
        return local_first, local_second
    return (
        all_gather_equal_tensor(local_first, context),
        all_gather_equal_tensor(local_second, context),
    )


def run_rank0_stateful_controller(
    controller: StatefulController,
    context: DistributedContext,
    callback: Callable[[], _T],
    *,
    phase: str,
) -> _T:
    """Apply one controller decision globally without changing its formula."""

    if context.world_size == 1:
        return callback()

    before = controller.state_dict()
    before_by_rank = context.all_gather_object(before)
    if any(state != before_by_rank[0] for state in before_by_rank[1:]):
        raise DistributedContractError(
            f"controller state differs before {phase!r}: {before_by_rank}"
        )

    report: _T | None = None
    decision_error: Exception | None = None
    if context.is_primary:
        try:
            report = callback()
        except Exception as error:
            decision_error = error
    _coordinated_raise_if_error(
        context, decision_error, phase=f"{phase}_rank0_decision"
    )
    payload = context.broadcast_object(
        (
            {
                "report": report,
                "state": controller.state_dict(),
            }
            if context.is_primary
            else None
        ),
        source_rank=0,
    )
    if not isinstance(payload, dict):
        raise DistributedContractError(
            f"controller decision {phase!r} returned a malformed payload"
        )
    state = payload.get("state")
    if not isinstance(state, Mapping):
        raise DistributedContractError(
            f"controller decision {phase!r} lacks a state mapping"
        )
    if not context.is_primary:
        controller.load_state_dict(state)
    after_by_rank = context.all_gather_object(controller.state_dict())
    if any(state != after_by_rank[0] for state in after_by_rank[1:]):
        raise DistributedContractError(
            f"controller state differs after {phase!r}: {after_by_rank}"
        )
    return payload["report"]


def run_rank0_action(
    context: DistributedContext,
    callback: Callable[[], None],
    *,
    phase: str,
) -> None:
    """Run one side effect on rank zero and fail all ranks together."""

    error: Exception | None = None
    if context.is_primary:
        try:
            callback()
        except Exception as caught:
            error = caught
    _coordinated_raise_if_error(context, error, phase=phase)
    context.barrier()


def run_coordinated_rank_local(
    context: DistributedContext,
    callback: Callable[[], _T],
    *,
    phase: str,
) -> _T:
    """Run equal rank-local work and surface any exception on every rank.

    This wrapper does not make the work global.  It only prevents a healthy
    rank from entering the next collective while a peer has already failed.
    World-size one invokes the original callback directly.
    """

    if context.world_size == 1:
        return callback()
    result: _T | None = None
    local_error: Exception | None = None
    try:
        result = callback()
    except Exception as error:
        local_error = error
    _coordinated_raise_if_error(context, local_error, phase=phase)
    return result


def _sample_variance(values: Sequence[float]) -> float | None:
    if len(values) < 2:
        return None
    mean = math.fsum(float(value) for value in values) / len(values)
    return math.fsum((float(value) - mean) ** 2 for value in values) / (
        len(values) - 1
    )


def global_recent_audit_report(
    estimator: ControlVariateLocalEnergy,
    context: DistributedContext,
    *,
    max_records: int,
) -> dict[str, float | int | None]:
    """Rebuild the residual-control audit window from all ranks.

    The formal partition is equal, so recent rank-local records are
    deterministically interleaved by local record index and rank.  At most the
    same configured number of records is retained globally.
    """

    if max_records <= 0:
        raise ValueError("max_records must be positive")
    if context.world_size == 1:
        return estimator.recent_audit_report(max_records)
    local_keep = max(1, math.ceil(max_records / context.world_size))
    gathered = context.all_gather_object(
        [dict(record) for record in estimator.audit_records[-local_keep:]]
    )
    interleaved: list[dict[str, object]] = []
    longest = max((len(records) for records in gathered), default=0)
    for index in range(longest):
        for records in gathered:
            offset = index - (longest - len(records))
            if offset >= 0:
                interleaved.append(dict(records[offset]))
    records = interleaved[-max_records:]
    usable = [
        record
        for record in records
        if not bool(record["used_exact_fallback"])
    ]
    if not usable:
        return {
            "audit_records_in_window": len(records),
            "usable_stochastic_audits": 0,
            "noise_constant_estimate": None,
            "exact_energy_real_variance": None,
            "audit_error_real_mean": None,
            "audit_error_imag_mean": None,
        }
    error_real = [float(record["error_real"]) for record in usable]
    error_imag = [float(record["error_imag"]) for record in usable]
    exact_real = [float(record["exact_real"]) for record in usable]
    noise_constants = [
        int(record["residual_samples"])
        * (
            float(record["error_real"]) ** 2
            + float(record["error_imag"]) ** 2
        )
        for record in usable
    ]
    real_variance = _sample_variance(error_real)
    imag_variance = _sample_variance(error_imag)
    return {
        "audit_records_in_window": len(records),
        "usable_stochastic_audits": len(usable),
        "noise_constant_estimate": (
            math.fsum(noise_constants) / len(noise_constants)
        ),
        "exact_energy_real_variance": _sample_variance(exact_real),
        "audit_error_real_mean": math.fsum(error_real) / len(error_real),
        "audit_error_imag_mean": math.fsum(error_imag) / len(error_imag),
        "audit_error_real_standard_error": (
            None
            if real_variance is None
            else math.sqrt(max(real_variance, 0.0) / len(usable))
        ),
        "audit_error_imag_standard_error": (
            None
            if imag_variance is None
            else math.sqrt(max(imag_variance, 0.0) / len(usable))
        ),
    }


def global_sum_mapping(
    local: Mapping[str, int | float],
    context: DistributedContext,
) -> dict[str, float]:
    """Sum an equal-schema finite numeric mapping over ranks."""

    local_error: Exception | None = None
    normalized: dict[str, float] | None = None
    try:
        normalized = {}
        for key, value in local.items():
            if (
                not isinstance(key, str)
                or isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise ValueError("mapping must contain finite numeric values")
            normalized[key] = float(value)
    except Exception as error:
        local_error = error
    _coordinated_raise_if_error(
        context, local_error, phase="sum_mapping_validation"
    )
    if normalized is None:
        raise DistributedContractError("numeric mapping normalization failed")
    gathered = context.all_gather_object(normalized)
    if any(set(row) != set(normalized) for row in gathered):
        raise DistributedContractError(
            "numeric mapping keys differ across ranks"
        )
    return {
        key: math.fsum(row[key] for row in gathered)
        for key in normalized
    }


def global_post_update_diagnostics(
    local: Mapping[str, object],
    context: DistributedContext,
    *,
    local_chain_start: int,
) -> dict[str, object]:
    """Return a conservative global view of rank-local rejuvenation reports."""

    if context.world_size == 1:
        return dict(local)
    gathered = context.all_gather_object(dict(local))
    versions = {int(row["parameter_version"]) for row in gathered}
    if len(versions) != 1:
        raise DistributedContractError(
            "post-update parameter versions differ across ranks"
        )
    severity_order = {
        "mild_parameter_drift": 0,
        "adaptive_sampling_disabled": 0,
        "moderate_parameter_drift": 1,
        "severe_parameter_drift_full_warmup": 2,
        "nonfinite_parameter_drift_full_warmup": 3,
        "support_reset_full_warmup": 4,
    }
    reasons = [str(row.get("reason", "")) for row in gathered]
    reason = max(reasons, key=lambda item: severity_order.get(item, 5))
    reset_ids: list[int] = []
    rank_rows: list[dict[str, object]] = []
    for rank, row in enumerate(gathered):
        count = int(row["persistent_configs_retained"]) + len(
            row["reset_chain_ids"]
        )
        start = rank * count
        reset_ids.extend(start + int(value) for value in row["reset_chain_ids"])
        rank_rows.append(
            {
                "rank": rank,
                "persistent_configs_retained": int(
                    row["persistent_configs_retained"]
                ),
                "reset_chain_ids": [
                    start + int(value) for value in row["reset_chain_ids"]
                ],
                "rejuvenation_sweeps": int(row["rejuvenation_sweeps"]),
                "reason": str(row.get("reason", "")),
                "parameter_drift": row.get("parameter_drift"),
            }
        )
    # local_chain_start is checked against the rank-contiguous topology by
    # other formal helpers; retaining it here makes provenance explicit.
    expected_start = context.rank * (
        int(gathered[context.rank]["persistent_configs_retained"])
        + len(gathered[context.rank]["reset_chain_ids"])
    )
    if int(local_chain_start) != expected_start:
        raise DistributedContractError(
            "post-update report chain partition is inconsistent"
        )
    return {
        "parameter_version": versions.pop(),
        "persistent_configs_retained": sum(
            int(row["persistent_configs_retained"]) for row in gathered
        ),
        "reset_chain_ids": reset_ids,
        "rejuvenation_sweeps": max(
            int(row["rejuvenation_sweeps"]) for row in gathered
        ),
        "reason": reason,
        "parameter_drift": {
            "status": "rank_local_reports",
            "rank_reports": [
                row.get("parameter_drift") for row in gathered
            ],
        },
        "distributed_rank_reports": rank_rows,
    }


def global_sampler_diagnostics(
    sampler: DelayedAcceptanceSampler,
    context: DistributedContext,
) -> dict[str, object]:
    """Rebuild the ordinary sampler diagnostics over all chain shards."""

    if context.world_size == 1:
        return sampler.stats.as_dict()
    states = context.all_gather_object(sampler.stats.state_dict())
    scalar_keys = (
        "proposals",
        "self_loops",
        "stage1_pass",
        "stage2_accept",
        "full_nsa_evals",
        "chain_resets",
        "local_candidate_configs",
        "unique_local_candidate_configs",
        "full_candidate_configs",
        "unique_full_candidate_configs",
    )
    chain_keys = (
        "proposals_by_chain",
        "self_loops_by_chain",
        "stage1_pass_by_chain",
        "stage2_accept_by_chain",
        "full_nsa_evals_by_chain",
        "chain_resets_by_chain",
    )
    kernel_keys = (
        "kernel_proposals",
        "kernel_self_loops",
        "kernel_stage1_pass",
        "kernel_stage2_accept",
    )
    combined: dict[str, object] = {
        key: sum(int(state.get(key, 0)) for state in states)
        for key in scalar_keys
    }
    for key in chain_keys:
        combined[key] = [
            int(value)
            for state in states
            for value in state[key]
        ]
    for key in kernel_keys:
        names = sorted(
            {
                str(name)
                for state in states
                for name in state.get(key, {})
            }
        )
        combined[key] = {
            name: sum(
                int(state.get(key, {}).get(name, 0))
                for state in states
            )
            for name in names
        }
    global_stats = SamplerDiagnostics(
        num_chains=sum(
            len(state["proposals_by_chain"]) for state in states
        )
    )
    global_stats.load_state_dict(combined)
    report = global_stats.as_dict()
    report["distributed_rank_counters"] = [
        {
            "rank": rank,
            "proposals": int(state["proposals"]),
            "self_loops": int(state["self_loops"]),
            "full_nsa_evals": int(state["full_nsa_evals"]),
            "chain_resets": int(state["chain_resets"]),
        }
        for rank, state in enumerate(states)
    ]
    return report


def synchronized_termination_signal(
    local_signal: int | None,
    context: DistributedContext,
) -> int | None:
    """Return one deterministic signal request observed by any rank."""

    if local_signal is not None and int(local_signal) <= 0:
        raise ValueError("termination signal must be positive")
    requests = context.all_gather_object(
        None if local_signal is None else int(local_signal)
    )
    requested = sorted(
        {int(value) for value in requests if value is not None}
    )
    if not requested:
        return None
    # Multiple near-simultaneous scheduler/user signals are all requests for
    # the same safe checkpoint.  Choosing the smallest is deterministic and
    # preserves an actual signal number in the run status.
    return requested[0]


__all__ = [
    "DISTRIBUTED_TRAINING_EVIDENCE_PROTOCOL",
    "GlobalChainBatch",
    "globalize_chain_batch",
    "globalize_paired_values",
    "global_post_update_diagnostics",
    "global_recent_audit_report",
    "global_sampler_diagnostics",
    "global_sum_mapping",
    "run_rank0_action",
    "run_coordinated_rank_local",
    "run_rank0_stateful_controller",
    "synchronized_termination_signal",
]

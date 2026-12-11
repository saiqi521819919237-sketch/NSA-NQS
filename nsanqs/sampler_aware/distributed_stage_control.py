"""Global accounting and rank-zero decisions for stagewise training.

This module does not define new physics criteria.  It converts rank-local
sampler and stochastic-local-energy counters into the same cumulative totals
that the existing single-process gates expect, then provides a fail-closed
rank-zero decision broadcast.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Mapping, TypeVar

from .distributed import (
    DistributedContext,
    DistributedContractError,
    any_rank_failed,
)
from .local_energy import ControlVariateLocalEnergy
from .sampler import DelayedAcceptanceSampler


DISTRIBUTED_STAGE_CONTROL_PROTOCOL = (
    "NSA-NQS-DISTRIBUTED-STAGE-CONTROL-v1"
)
_T = TypeVar("_T")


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
        f"distributed stage-control phase {phase!r} failed: {messages}"
    )


def _require_finite_number(value: object, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


@dataclass(frozen=True)
class GlobalSamplerStats:
    proposals: int
    self_loops: int
    full_nsa_evals: int
    chain_resets: int


@dataclass(frozen=True)
class GlobalSamplerGateView:
    """Minimal sampler-compatible view consumed by existing gate functions."""

    stats: GlobalSamplerStats


@dataclass(frozen=True)
class GlobalAuditGateView:
    """Minimal estimator-compatible view consumed by the Stage-2 gate."""

    current_snapshot: dict[str, float]

    def audit_summary_since(
        self,
        snapshot: Mapping[str, object] | None = None,
    ) -> dict[str, float | int | None]:
        return audit_summary_between(self.current_snapshot, snapshot)


def _sum_rank_mappings(
    local: Mapping[str, object],
    context: DistributedContext,
    *,
    keys: tuple[str, ...],
    label: str,
) -> dict[str, float]:
    local_error: Exception | None = None
    normalized: dict[str, float] | None = None
    try:
        if set(local) != set(keys):
            raise ValueError(
                f"{label} keys differ from the distributed contract"
            )
        normalized = {
            key: _require_finite_number(
                local[key], label=f"{label}.{key}"
            )
            for key in keys
        }
    except Exception as error:
        local_error = error
    _coordinated_raise_if_error(
        context, local_error, phase=f"{label}_validation"
    )
    if normalized is None:
        raise DistributedContractError(f"{label} normalization failed")
    gathered = context.all_gather_object(normalized)
    return {
        key: math.fsum(float(rank_state[key]) for rank_state in gathered)
        for key in keys
    }


def global_sampler_gate_view(
    sampler: DelayedAcceptanceSampler,
    context: DistributedContext,
) -> GlobalSamplerGateView:
    """Sum the cumulative sampler counters used by Stage-1/2 gates."""

    local = {
        "proposals": sampler.stats.proposals,
        "self_loops": sampler.stats.self_loops,
        "full_nsa_evals": sampler.stats.full_nsa_evals,
        "chain_resets": sampler.stats.chain_resets,
    }
    totals = _sum_rank_mappings(
        local,
        context,
        keys=(
            "proposals",
            "self_loops",
            "full_nsa_evals",
            "chain_resets",
        ),
        label="sampler_gate_counters",
    )
    integer_totals: dict[str, int] = {}
    for key, value in totals.items():
        if value < 0 or not float(value).is_integer():
            raise DistributedContractError(
                f"global sampler counter {key} is not a nonnegative integer"
            )
        integer_totals[key] = int(value)
    if integer_totals["self_loops"] > integer_totals["proposals"]:
        raise DistributedContractError(
            "global sampler self-loop count exceeds proposal count"
        )
    if (
        integer_totals["full_nsa_evals"]
        > integer_totals["proposals"]
    ):
        raise DistributedContractError(
            "global full-NSA count exceeds proposal count"
        )
    return GlobalSamplerGateView(
        stats=GlobalSamplerStats(**integer_totals)
    )


_AUDIT_KEYS = (
    "num_audits",
    "real_sum",
    "real_sq_sum",
    "imag_sum",
    "imag_sq_sum",
)


def global_audit_snapshot(
    estimator: ControlVariateLocalEnergy,
    context: DistributedContext,
) -> dict[str, float]:
    """Return cumulative stochastic-local-energy audit moments."""

    return _sum_rank_mappings(
        estimator.audit_snapshot(),
        context,
        keys=_AUDIT_KEYS,
        label="local_energy_audit",
    )


def audit_summary_between(
    current: Mapping[str, object],
    start: Mapping[str, object] | None = None,
) -> dict[str, float | int | None]:
    """Reproduce the existing audit mean/SE from global sufficient moments."""

    zero = {key: 0.0 for key in _AUDIT_KEYS}
    start = zero if start is None else start
    if set(current) != set(_AUDIT_KEYS) or set(start) != set(_AUDIT_KEYS):
        raise ValueError("global audit snapshot keys are malformed")
    values = {
        key: _require_finite_number(
            current[key], label=f"current.{key}"
        )
        - _require_finite_number(start[key], label=f"start.{key}")
        for key in _AUDIT_KEYS
    }
    count_value = values["num_audits"]
    if count_value < 0 or not count_value.is_integer():
        raise ValueError("global audit count difference is invalid")
    count = int(count_value)
    if any(
        values[key] < -1.0e-12
        for key in ("real_sq_sum", "imag_sq_sum")
    ):
        raise ValueError("global squared audit moments decreased")

    def mean_and_se(
        total: float,
        squared_total: float,
    ) -> tuple[float | None, float | None]:
        if count == 0:
            return None, None
        mean = total / count
        if count == 1:
            return mean, None
        variance = max(
            (squared_total - count * mean * mean) / (count - 1),
            0.0,
        )
        return mean, math.sqrt(variance / count)

    real_mean, real_se = mean_and_se(
        values["real_sum"], values["real_sq_sum"]
    )
    imag_mean, imag_se = mean_and_se(
        values["imag_sum"], values["imag_sq_sum"]
    )
    return {
        "audit_count": count,
        "audit_error_real_mean": real_mean,
        "audit_error_real_se": real_se,
        "audit_error_imag_mean": imag_mean,
        "audit_error_imag_se": imag_se,
    }


def global_audit_gate_view(
    estimator: ControlVariateLocalEnergy,
    context: DistributedContext,
) -> GlobalAuditGateView:
    return GlobalAuditGateView(
        current_snapshot=global_audit_snapshot(estimator, context)
    )


def run_rank0_decision(
    context: DistributedContext,
    callback: Callable[[], _T],
    *,
    phase: str,
) -> _T:
    """Run a deterministic control decision once and broadcast its result."""

    decision: _T | None = None
    decision_error: Exception | None = None
    if context.is_primary:
        try:
            decision = callback()
        except Exception as error:
            decision_error = error
    _coordinated_raise_if_error(
        context, decision_error, phase=phase
    )
    decision = context.broadcast_object(decision, source_rank=0)
    if decision is None:
        raise DistributedContractError(
            f"rank-zero decision {phase!r} returned no payload"
        )
    return decision


__all__ = [
    "DISTRIBUTED_STAGE_CONTROL_PROTOCOL",
    "GlobalAuditGateView",
    "GlobalSamplerGateView",
    "audit_summary_between",
    "global_audit_gate_view",
    "global_audit_snapshot",
    "global_sampler_gate_view",
    "run_rank0_decision",
]

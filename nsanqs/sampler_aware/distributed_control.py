"""Fail-closed control plane for distributed sampler diagnostics.

The Markov chains remain rank-local.  Their fixed-target raw traces are
combined before any adaptive decision is made, then rank zero makes the one
authoritative controller update and broadcasts the resulting state.  This
prevents individually healthy ranks that occupy different modes from making
inconsistent stage-control decisions.

World-size one deliberately calls the legacy sampler methods directly so the
single-process report and controller semantics remain unchanged.
"""

from __future__ import annotations

from typing import Mapping

from .distributed import (
    DistributedContext,
    DistributedContractError,
    any_rank_failed,
)
from .distributed_diagnostics import globalize_diagnostic_probe
from .profiling import StepCostLedger
from .sampler import DelayedAcceptanceSampler


DISTRIBUTED_CONTROL_PROTOCOL = "NSA-NQS-DISTRIBUTED-CONTROL-v1"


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
        f"distributed control phase {phase!r} failed: {messages}"
    )


def _controller_contract(
    sampler: DelayedAcceptanceSampler,
) -> dict[str, object]:
    controller = sampler.sweep_controller
    return {
        "enabled": bool(controller.enabled),
        "min_sweeps": int(controller.min_sweeps),
        "max_sweeps": int(controller.max_sweeps),
        "target_ess_fraction": float(controller.target_ess_fraction),
        "target_rhat": float(controller.target_rhat),
        "decrease_patience": int(controller.decrease_patience),
        "drift_tolerance": float(controller.drift_tolerance),
        "reweighting_ess_threshold": float(
            controller.reweighting_ess_threshold
        ),
        "state": controller.state_dict(),
    }


def _validate_control_inputs(
    sampler: DelayedAcceptanceSampler,
    context: DistributedContext,
    *,
    global_chains: int,
    local_chain_start: int,
    num_sweeps: int,
    min_draws: int,
) -> None:
    if isinstance(global_chains, bool) or not isinstance(global_chains, int):
        raise TypeError("global_chains must be an integer")
    if isinstance(local_chain_start, bool) or not isinstance(
        local_chain_start, int
    ):
        raise TypeError("local_chain_start must be an integer")
    if isinstance(num_sweeps, bool) or not isinstance(num_sweeps, int):
        raise TypeError("num_sweeps must be an integer")
    if isinstance(min_draws, bool) or not isinstance(min_draws, int):
        raise TypeError("min_draws must be an integer")
    if global_chains <= 0:
        raise ValueError("global_chains must be positive")
    if local_chain_start < 0:
        raise ValueError("local_chain_start must be nonnegative")
    if num_sweeps <= 0:
        raise ValueError("num_sweeps must be positive")
    if min_draws < 8:
        raise ValueError("min_draws must be at least eight")
    local_chains = int(sampler.cfg.num_chains)
    if global_chains != local_chains * context.world_size:
        raise ValueError(
            "global_chains disagrees with the equal rank partition"
        )
    if local_chain_start != context.rank * local_chains:
        raise ValueError(
            "local_chain_start violates rank-contiguous chain identity"
        )


def run_global_diagnostic_control_step(
    sampler: DelayedAcceptanceSampler,
    context: DistributedContext,
    *,
    global_chains: int,
    local_chain_start: int,
    num_sweeps: int,
    min_draws: int = 32,
    cost_ledger: StepCostLedger | None = None,
) -> dict[str, object]:
    """Run one live fixed-target probe and one globally shared adaptation.

    The return value has the same public shape as the legacy training report:
    the diagnostic report plus its ``adaptation`` field.  Multi-rank reports
    additionally carry distributed evidence produced by
    :func:`globalize_diagnostic_probe`; temporary raw tensors never escape.
    """

    if not context.enabled:
        probe = sampler.run_diagnostic_probe(
            num_sweeps=num_sweeps,
            min_draws=min_draws,
            cost_ledger=cost_ledger,
        )
        probe["adaptation"] = sampler.adapt_from_probe(probe)
        return probe

    validation_error: Exception | None = None
    try:
        _validate_control_inputs(
            sampler,
            context,
            global_chains=global_chains,
            local_chain_start=local_chain_start,
            num_sweeps=num_sweeps,
            min_draws=min_draws,
        )
    except Exception as error:
        validation_error = error
    _coordinated_raise_if_error(
        context, validation_error, phase="input_validation"
    )

    request = {
        "protocol": DISTRIBUTED_CONTROL_PROTOCOL,
        "rank": context.rank,
        "world_size": context.world_size,
        "global_chains": global_chains,
        "local_chain_start": local_chain_start,
        "local_chains": int(sampler.cfg.num_chains),
        "num_sweeps": num_sweeps,
        "min_draws": min_draws,
    }
    requests = context.all_gather_object(request)
    local_chains = int(sampler.cfg.num_chains)
    expected_requests = [
        {
            **request,
            "rank": rank,
            "local_chain_start": rank * local_chains,
        }
        for rank in range(context.world_size)
    ]
    if requests != expected_requests:
        raise DistributedContractError(
            f"distributed diagnostic control request mismatch: {requests}"
        )

    controller_contracts = context.all_gather_object(
        _controller_contract(sampler)
    )
    if any(
        contract != controller_contracts[0]
        for contract in controller_contracts[1:]
    ):
        raise DistributedContractError(
            "adaptive sweep controller differs across ranks before the "
            f"global decision: {controller_contracts}"
        )

    local_probe: dict[str, object] | None = None
    probe_error: Exception | None = None
    try:
        local_probe = sampler.run_diagnostic_probe(
            num_sweeps=num_sweeps,
            min_draws=min_draws,
            cost_ledger=cost_ledger,
            return_raw_traces=True,
        )
    except Exception as error:
        probe_error = error
    _coordinated_raise_if_error(
        context, probe_error, phase="rank_local_live_probe"
    )
    if not isinstance(local_probe, dict):
        raise DistributedContractError(
            "rank-local diagnostic probe did not return a mapping"
        )

    global_probe = globalize_diagnostic_probe(
        local_probe,
        context,
        target_module=sampler.model,
        global_chains=global_chains,
        local_chain_start=local_chain_start,
        return_raw_traces=False,
    )

    decision: dict[str, object] | None = None
    decision_error: Exception | None = None
    if context.is_primary:
        try:
            adaptation = sampler.adapt_from_probe(global_probe)
            decision = {
                "protocol": DISTRIBUTED_CONTROL_PROTOCOL,
                "source_rank": 0,
                "adaptation": adaptation,
                "controller_state": sampler.sweep_controller.state_dict(),
            }
        except Exception as error:
            decision_error = error
    _coordinated_raise_if_error(
        context, decision_error, phase="rank0_controller_decision"
    )
    decision = context.broadcast_object(decision, source_rank=0)

    application_error: Exception | None = None
    try:
        if not isinstance(decision, Mapping):
            raise TypeError("broadcast controller decision must be a mapping")
        if decision.get("protocol") != DISTRIBUTED_CONTROL_PROTOCOL:
            raise ValueError("broadcast controller decision protocol mismatch")
        if decision.get("source_rank") != 0:
            raise ValueError("broadcast controller decision source mismatch")
        adaptation = decision.get("adaptation")
        controller_state = decision.get("controller_state")
        if not isinstance(adaptation, dict):
            raise TypeError("broadcast adaptation must be a dictionary")
        if not isinstance(controller_state, Mapping):
            raise TypeError(
                "broadcast controller state must be a mapping"
            )
        if not context.is_primary:
            sampler.sweep_controller.load_state_dict(controller_state)
        global_probe["adaptation"] = adaptation
    except Exception as error:
        application_error = error
    _coordinated_raise_if_error(
        context, application_error, phase="controller_state_application"
    )

    final_contracts = context.all_gather_object(
        _controller_contract(sampler)
    )
    if any(
        contract != final_contracts[0] for contract in final_contracts[1:]
    ):
        raise DistributedContractError(
            "adaptive sweep controller differs across ranks after the "
            f"global decision: {final_contracts}"
        )
    return global_probe


__all__ = [
    "DISTRIBUTED_CONTROL_PROTOCOL",
    "run_global_diagnostic_control_step",
]

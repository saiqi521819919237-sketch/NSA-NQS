"""Global fixed-target diagnostics for sampler-parallel VMC.

Rank-local ESS or R-hat values are not composable: two ranks may each mix
within a different mode and look healthy in isolation.  This module therefore
gathers the raw chain traces in rank order and runs the existing production
estimator exactly once on their union.

The helper is deliberately independent of the stagewise trainer.  It can be
verified against an explicit ``torch.cat`` oracle before any gate or recovery
control flow uses it.
"""

from __future__ import annotations

import math
from statistics import median
from typing import Mapping

import torch
from torch import nn

from .distributed import (
    DistributedContext,
    DistributedContractError,
    all_gather_equal_tensor,
    assert_module_state_consistent,
    any_rank_failed,
)
from .model import SamplerAwareNSANQS
from .sampler import diagnose_raw_chain_traces


_COUNT_KEYS = (
    "proposals",
    "self_loops",
    "stage1_pass",
    "stage2_accept",
    "full_nsa_evals",
)
_PRODUCTION_TRACE_KEYS = {
    "log_probability",
    "doublon_count",
    "staggered_spin",
}
DISTRIBUTED_DIAGNOSTIC_PROTOCOL = "NSA-NQS-GLOBAL-DIAGNOSTIC-v1"


def _require_exact_int(
    value: object,
    *,
    label: str,
    minimum: int = 0,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{label} must be at least {minimum}")
    return result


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
        f"distributed diagnostic phase {phase!r} failed: {messages}"
    )


def _validated_raw_counts(
    value: object,
    *,
    expected_chains: int,
) -> dict[str, list[int]]:
    if not isinstance(value, Mapping):
        raise TypeError("_raw_acceptance_counts must be a mapping")
    if set(value) != set(_COUNT_KEYS):
        raise ValueError(
            "raw acceptance count keys differ from the sampler contract"
        )
    result: dict[str, list[int]] = {}
    for key in _COUNT_KEYS:
        values = value[key]
        if not isinstance(values, (list, tuple)):
            raise TypeError(f"raw acceptance {key} must be a sequence")
        if len(values) != expected_chains:
            raise ValueError(
                f"raw acceptance {key} has the wrong chain count"
            )
        result[key] = [
            _require_exact_int(
                item,
                label=f"_raw_acceptance_counts.{key}[{index}]",
            )
            for index, item in enumerate(values)
        ]
    for chain_id in range(expected_chains):
        proposals = result["proposals"][chain_id]
        self_loops = result["self_loops"][chain_id]
        stage1_pass = result["stage1_pass"][chain_id]
        stage2_accept = result["stage2_accept"][chain_id]
        effective = proposals - self_loops
        if self_loops > proposals:
            raise ValueError("self-loop count exceeds proposal count")
        if stage1_pass > effective:
            raise ValueError("stage-1 accept count exceeds legal proposals")
        if stage2_accept > stage1_pass:
            raise ValueError("stage-2 accept count exceeds stage-1 accepts")
        if result["full_nsa_evals"][chain_id] != stage1_pass:
            raise ValueError(
                "full NSA request count differs from stage-1 accepts"
            )
    return result


def acceptance_from_raw_chain_counts(
    raw_counts: Mapping[str, object],
) -> dict[str, object]:
    """Rebuild the production interval acceptance report from exact counts."""

    first = raw_counts.get("proposals")
    if not isinstance(first, (list, tuple)) or not first:
        raise ValueError("raw acceptance counts require at least one chain")
    counts = _validated_raw_counts(
        raw_counts,
        expected_chains=len(first),
    )
    per_chain: list[dict[str, object]] = []
    overall_rates: list[float] = []
    chains_without_legal_proposals: list[int] = []
    chains_without_accepts: list[int] = []

    def rate(numerator: int, denominator: int) -> float | None:
        return numerator / denominator if denominator > 0 else None

    for chain_id in range(len(first)):
        proposals = counts["proposals"][chain_id]
        self_loops = counts["self_loops"][chain_id]
        stage1_pass = counts["stage1_pass"][chain_id]
        stage2_accept = counts["stage2_accept"][chain_id]
        effective = proposals - self_loops
        overall = rate(stage2_accept, effective)
        if effective == 0:
            chains_without_legal_proposals.append(chain_id)
        else:
            if overall is None:
                raise RuntimeError("legal proposals produced no acceptance rate")
            overall_rates.append(overall)
            if stage2_accept == 0:
                chains_without_accepts.append(chain_id)
        per_chain.append(
            {
                "chain_id": chain_id,
                "proposals": proposals,
                "self_loops": self_loops,
                "stage1_acceptance": rate(stage1_pass, effective),
                "stage2_given_stage1": rate(stage2_accept, stage1_pass),
                "overall_acceptance": overall,
                "full_nsa_requests": counts["full_nsa_evals"][chain_id],
            }
        )
    return {
        "per_chain": per_chain,
        "overall_acceptance_min": (
            min(overall_rates) if overall_rates else None
        ),
        "overall_acceptance_median": (
            median(overall_rates) if overall_rates else None
        ),
        "overall_acceptance_max": (
            max(overall_rates) if overall_rates else None
        ),
        "chains_without_legal_proposals": (
            chains_without_legal_proposals
        ),
        "chains_without_accepts": chains_without_accepts,
    }


def _validate_local_probe(
    local_probe: Mapping[str, object],
) -> tuple[
    dict[str, torch.Tensor],
    dict[str, list[int]],
    dict[str, object],
    dict[str, object],
]:
    target_identity = local_probe.get("_raw_target_identity")
    if not isinstance(target_identity, dict):
        raise TypeError(
            "distributed diagnostics require a _raw_target_identity mapping"
        )
    raw_traces = local_probe.get("_raw_chain_traces")
    if not isinstance(raw_traces, Mapping) or not raw_traces:
        raise ValueError(
            "distributed diagnostics require _raw_chain_traces"
        )
    if any(not isinstance(name, str) or not name for name in raw_traces):
        raise TypeError("raw trace names must be nonempty strings")
    if set(raw_traces) != _PRODUCTION_TRACE_KEYS:
        raise ValueError(
            "raw traces must contain the exact production observable set: "
            f"{sorted(_PRODUCTION_TRACE_KEYS)}"
        )
    traces: dict[str, torch.Tensor] = {}
    shape: tuple[int, int] | None = None
    for name in sorted(raw_traces):
        values = raw_traces[name]
        if not isinstance(values, torch.Tensor):
            raise TypeError(f"raw trace {name!r} must be a tensor")
        if values.layout != torch.strided or values.ndim != 2:
            raise ValueError(
                f"raw trace {name!r} must be strided [chains, draws]"
            )
        if not values.is_floating_point():
            raise TypeError(f"raw trace {name!r} must be floating point")
        candidate_shape = (int(values.shape[0]), int(values.shape[1]))
        if candidate_shape[0] <= 0 or candidate_shape[1] <= 0:
            raise ValueError("raw traces must contain chains and draws")
        if shape is None:
            shape = candidate_shape
        elif candidate_shape != shape:
            raise ValueError("local raw trace shapes are inconsistent")
        traces[name] = values.detach()
    if shape is None:
        raise RuntimeError("raw trace validation did not determine a shape")

    parameter_version = _require_exact_int(
        local_probe.get("parameter_version"),
        label="parameter_version",
    )
    sweeps = _require_exact_int(
        local_probe.get("sweeps"), label="sweeps", minimum=1
    )
    draws_per_chain = _require_exact_int(
        local_probe.get("draws_per_chain"),
        label="draws_per_chain",
        minimum=1,
    )
    minimum_draws = _require_exact_int(
        local_probe.get("minimum_draws_required"),
        label="minimum_draws_required",
        minimum=8,
    )
    if draws_per_chain != shape[1]:
        raise ValueError("draws_per_chain disagrees with raw traces")
    trace_unit = local_probe.get("trace_unit")
    if not isinstance(trace_unit, str) or not trace_unit:
        raise ValueError("trace_unit must be a nonempty string")
    rounds = local_probe.get("proposal_rounds_per_sweep")
    if (
        isinstance(rounds, bool)
        or not isinstance(rounds, (int, float))
        or not math.isfinite(float(rounds))
        or float(rounds) != draws_per_chain / sweeps
    ):
        raise ValueError("proposal_rounds_per_sweep is inconsistent")

    counts = _validated_raw_counts(
        local_probe.get("_raw_acceptance_counts"),
        expected_chains=shape[0],
    )
    local_acceptance = acceptance_from_raw_chain_counts(counts)
    if local_probe.get("acceptance") != local_acceptance:
        raise ValueError(
            "local acceptance report disagrees with its raw counts"
        )
    metadata = {
        "parameter_version": parameter_version,
        "sweeps": sweeps,
        "draws_per_chain": draws_per_chain,
        "proposal_rounds_per_sweep": float(rounds),
        "trace_unit": trace_unit,
        "minimum_draws_required": minimum_draws,
        "trace_keys": tuple(sorted(traces)),
        "local_trace_shape": shape,
        "trace_dtypes": tuple(
            (name, str(traces[name].dtype)) for name in sorted(traces)
        ),
    }
    return traces, counts, metadata, target_identity


def globalize_diagnostic_probe(
    local_probe: Mapping[str, object],
    context: DistributedContext,
    *,
    target_module: nn.Module | None,
    global_chains: int,
    local_chain_start: int,
    return_raw_traces: bool = False,
) -> dict[str, object]:
    """Return one probe computed from the union of all rank-local chains."""

    local_error: Exception | None = None
    try:
        if context.enabled and not isinstance(
            target_module, SamplerAwareNSANQS
        ):
            raise TypeError(
                "multi-rank diagnostics require SamplerAwareNSANQS as the "
                "target wavefunction module"
            )
        if isinstance(target_module, nn.Module):
            state_tensors = list(target_module.parameters()) + list(
                target_module.buffers()
            )
            for tensor in state_tensors:
                if tensor.layout != torch.strided:
                    raise ValueError(
                        "target wavefunction state must use strided tensors"
                    )
                if tensor.device != context.device:
                    raise ValueError(
                        "target wavefunction state is on the wrong rank-local "
                        f"device: tensor={tensor.device}, "
                        f"context={context.device}"
                    )
        (
            local_traces,
            local_counts,
            metadata,
            probe_target_identity,
        ) = _validate_local_probe(local_probe)
        if isinstance(target_module, SamplerAwareNSANQS):
            current_target_identity = (
                target_module.diagnostic_target_identity()
            )
            if probe_target_identity != current_target_identity:
                raise ValueError(
                    "diagnostic probe target identity differs from the "
                    "current wavefunction target"
                )
            if (
                metadata["parameter_version"]
                != current_target_identity["parameter_version"]
            ):
                raise ValueError(
                    "diagnostic probe parameter_version differs from the "
                    "current wavefunction target"
                )
        global_chains = _require_exact_int(
            global_chains, label="global_chains", minimum=1
        )
        local_chain_start = _require_exact_int(
            local_chain_start, label="local_chain_start"
        )
        local_chain_count = int(metadata["local_trace_shape"][0])
        if global_chains != local_chain_count * context.world_size:
            raise ValueError(
                "global_chains disagrees with the equal rank partition"
            )
        if local_chain_start != context.rank * local_chain_count:
            raise ValueError(
                "local_chain_start violates rank-contiguous chain identity"
            )
    except Exception as error:
        local_error = error
    _coordinated_raise_if_error(
        context, local_error, phase="local_probe_validation"
    )

    if isinstance(target_module, SamplerAwareNSANQS):
        target_consistency = assert_module_state_consistent(
            target_module,
            context,
            atol=0.0,
            rtol=0.0,
        )
        target_consistency_evidence = {
            "status": "exact_module_state_verified",
            "source_rank": target_consistency.source_rank,
            "tensor_count": target_consistency.tensor_count,
            "max_abs_difference": (
                target_consistency.max_abs_difference
            ),
        }
    else:
        target_consistency_evidence = {
            "status": "not_required_world_size_1",
            "source_rank": 0,
            "tensor_count": 0,
            "max_abs_difference": 0.0,
        }

    local_topology = {
        "rank": context.rank,
        "world_size": context.world_size,
        "global_chains": global_chains,
        "local_chain_start": local_chain_start,
        "local_chain_count": local_chain_count,
        "partition_policy": "equal_contiguous_rank_order_v1",
    }
    topologies = context.all_gather_object(local_topology)
    for expected_rank, topology in enumerate(topologies):
        expected_start = expected_rank * local_chain_count
        if topology != {
            "rank": expected_rank,
            "world_size": context.world_size,
            "global_chains": global_chains,
            "local_chain_start": expected_start,
            "local_chain_count": local_chain_count,
            "partition_policy": "equal_contiguous_rank_order_v1",
        }:
            raise DistributedContractError(
                f"diagnostic chain topology is malformed: {topologies}"
            )

    metadata_by_rank = context.all_gather_object(metadata)
    if any(value != metadata_by_rank[0] for value in metadata_by_rank[1:]):
        raise DistributedContractError(
            "diagnostic metadata differs across ranks: "
            f"{metadata_by_rank}"
        )
    target_identities = context.all_gather_object(probe_target_identity)
    if any(
        value != target_identities[0] for value in target_identities[1:]
    ):
        raise DistributedContractError(
            "diagnostic target identity differs across ranks: "
            f"{target_identities}"
        )

    global_traces: dict[str, torch.Tensor] = {}
    for name in metadata["trace_keys"]:
        preparation_error: Exception | None = None
        try:
            local_tensor = local_traces[name].to(context.device)
        except Exception as error:
            preparation_error = error
        _coordinated_raise_if_error(
            context,
            preparation_error,
            phase=f"trace_preparation:{name}",
        )
        gathered_tensor = all_gather_equal_tensor(
            local_tensor,
            context,
            concatenate_dimension=0,
        )
        transfer_error: Exception | None = None
        try:
            global_tensor = gathered_tensor.cpu()
        except Exception as error:
            transfer_error = error
        _coordinated_raise_if_error(
            context,
            transfer_error,
            phase=f"trace_cpu_transfer:{name}",
        )
        global_traces[name] = global_tensor

    counts_by_rank = context.all_gather_object(local_counts)
    global_counts = {
        key: [
            item
            for rank_counts in counts_by_rank
            for item in rank_counts[key]
        ]
        for key in _COUNT_KEYS
    }

    compute_error: Exception | None = None
    global_report: dict[str, object] | None = None
    if context.is_primary:
        try:
            global_report = {
                "parameter_version": metadata["parameter_version"],
                "sweeps": metadata["sweeps"],
                "draws_per_chain": metadata["draws_per_chain"],
                "proposal_rounds_per_sweep": (
                    metadata["proposal_rounds_per_sweep"]
                ),
                "trace_unit": metadata["trace_unit"],
                "minimum_draws_required": (
                    metadata["minimum_draws_required"]
                ),
                "observables": diagnose_raw_chain_traces(
                    global_traces,
                    min_draws=int(metadata["minimum_draws_required"]),
                ),
                "acceptance": acceptance_from_raw_chain_counts(
                    global_counts
                ),
                **(
                    {
                        "distributed_evidence": {
                            "protocol": (
                                DISTRIBUTED_DIAGNOSTIC_PROTOCOL
                            ),
                            "world_size": context.world_size,
                            "global_chains": global_chains,
                            "partition_policy": (
                                "equal_contiguous_rank_order_v1"
                            ),
                            "rank_chain_ranges": [
                                {
                                    "rank": rank,
                                    "start": rank * local_chain_count,
                                    "stop": (
                                        (rank + 1) * local_chain_count
                                    ),
                                }
                                for rank in range(context.world_size)
                            ],
                            "target_state_consistency": (
                                target_consistency_evidence
                            ),
                            "target_identity": probe_target_identity,
                        }
                    }
                    if context.enabled
                    else {}
                ),
            }
        except Exception as error:
            compute_error = error
    _coordinated_raise_if_error(
        context, compute_error, phase="global_probe_computation"
    )
    global_report = context.broadcast_object(
        global_report, source_rank=0
    )
    if not isinstance(global_report, dict):
        raise DistributedContractError(
            "broadcast global diagnostic report is malformed"
        )
    if return_raw_traces:
        global_report["_raw_target_identity"] = probe_target_identity
        global_report["_raw_chain_traces"] = global_traces
        global_report["_raw_acceptance_counts"] = global_counts
    return global_report


__all__ = [
    "DISTRIBUTED_DIAGNOSTIC_PROTOCOL",
    "acceptance_from_raw_chain_counts",
    "globalize_diagnostic_probe",
]

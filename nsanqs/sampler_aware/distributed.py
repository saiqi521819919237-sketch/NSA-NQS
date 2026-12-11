"""Small, explicit distributed primitives for sampler-parallel VMC.

The training code deliberately does not wrap :class:`SamplerAwareNSANQS` in
``DistributedDataParallel``.  VMC uses a sample covariance.  Centering the
energy independently on every rank and then averaging DDP gradients is not the
same estimator as centering the union of all samples.  This module therefore
keeps the mathematical contract visible:

1. compute the energy mean over the global sample union;
2. backpropagate an *unnormalized local sum* on every rank;
3. sum gradients and divide once by the global sample count.

All collectives are no-ops when ``world_size == 1``.  ``torch.distributed`` is
imported lazily so importing this module remains safe in PyTorch builds without
distributed support.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
import hashlib
import os
import struct
from typing import Any, Iterable

import torch
from torch import nn


class DistributedContractError(RuntimeError):
    """A fail-closed violation of the distributed training contract."""


def _distributed_api(*, required: bool) -> Any | None:
    """Import ``torch.distributed`` only when a collective is requested."""

    try:
        import torch.distributed as dist
    except (ImportError, RuntimeError) as exc:
        if required:
            raise DistributedContractError(
                "torch.distributed is required for world_size > 1"
            ) from exc
        return None
    if not dist.is_available():
        if required:
            raise DistributedContractError(
                "this PyTorch build has no distributed support"
            )
        return None
    return dist


def _parse_env_int(name: str, default: int | None = None) -> int:
    value = os.environ.get(name)
    if value is None:
        if default is None:
            raise DistributedContractError(
                f"torchrun environment variable {name} is required"
            )
        return int(default)
    try:
        return int(value)
    except ValueError as exc:
        raise DistributedContractError(
            f"torchrun environment variable {name} must be an integer"
        ) from exc


@dataclass
class DistributedContext:
    """Process-group identity and the device used by its collectives."""

    enabled: bool
    rank: int
    local_rank: int
    world_size: int
    backend: str | None
    device: torch.device
    _owns_process_group: bool = False

    @classmethod
    def from_torchrun_env(
        cls,
        device: torch.device | str | None = None,
        *,
        timeout_seconds: int = 1800,
    ) -> "DistributedContext":
        """Initialize from ``torchrun``'s standard environment variables.

        ``WORLD_SIZE`` defaults to one, which makes ordinary ``python -m``
        execution use the exact same API without initializing a process group.
        CPU processes use Gloo and CUDA processes use NCCL.
        """

        world_size = _parse_env_int("WORLD_SIZE", 1)
        if world_size < 1:
            raise DistributedContractError("WORLD_SIZE must be at least one")
        rank = _parse_env_int("RANK", 0 if world_size == 1 else None)
        local_rank = _parse_env_int(
            "LOCAL_RANK", 0 if world_size == 1 else None
        )
        if not 0 <= rank < world_size:
            raise DistributedContractError(
                f"RANK={rank} is outside [0, WORLD_SIZE={world_size})"
            )
        if local_rank < 0:
            raise DistributedContractError("LOCAL_RANK must be nonnegative")

        if device is None:
            selected = torch.device(
                f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
            )
        else:
            selected = torch.device(device)
            if selected.type == "cuda" and selected.index is None:
                selected = torch.device("cuda", local_rank)
        if selected.type not in {"cpu", "cuda"}:
            raise DistributedContractError(
                "distributed VMC supports only CPU and CUDA devices"
            )
        if (
            world_size > 1
            and selected.type == "cuda"
            and selected.index != local_rank
        ):
            raise DistributedContractError(
                "multi-process CUDA device must match LOCAL_RANK: "
                f"device={selected}, LOCAL_RANK={local_rank}"
            )

        if world_size == 1:
            if rank != 0:
                raise DistributedContractError(
                    "single-process execution requires RANK=0"
                )
            if selected.type == "cuda":
                if not torch.cuda.is_available():
                    raise DistributedContractError(
                        "a CUDA device was requested but CUDA is unavailable"
                    )
                torch.cuda.set_device(selected)
            return cls(
                enabled=False,
                rank=0,
                local_rank=local_rank,
                world_size=1,
                backend=None,
                device=selected,
                _owns_process_group=False,
            )

        dist = _distributed_api(required=True)
        backend = "nccl" if selected.type == "cuda" else "gloo"
        if selected.type == "cuda":
            if not torch.cuda.is_available():
                raise DistributedContractError(
                    "NCCL was selected but CUDA is unavailable"
                )
            if selected.index is None or selected.index >= torch.cuda.device_count():
                raise DistributedContractError(
                    f"LOCAL_RANK selects unavailable device {selected}"
                )
            torch.cuda.set_device(selected)

        owns_group = False
        if dist.is_initialized():
            actual_rank = int(dist.get_rank())
            actual_world_size = int(dist.get_world_size())
            actual_backend = str(dist.get_backend())
            if (
                actual_rank != rank
                or actual_world_size != world_size
                or actual_backend != backend
            ):
                raise DistributedContractError(
                    "existing process group does not match torchrun environment: "
                    f"actual=({actual_rank}, {actual_world_size}, {actual_backend}), "
                    f"expected=({rank}, {world_size}, {backend})"
                )
        else:
            if timeout_seconds <= 0:
                raise DistributedContractError("timeout_seconds must be positive")
            dist.init_process_group(
                backend=backend,
                init_method="env://",
                rank=rank,
                world_size=world_size,
                timeout=timedelta(seconds=int(timeout_seconds)),
            )
            owns_group = True
        return cls(
            enabled=True,
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
            backend=backend,
            device=selected,
            _owns_process_group=owns_group,
        )

    @property
    def is_primary(self) -> bool:
        return self.rank == 0

    def barrier(self) -> None:
        if self.enabled:
            dist = _distributed_api(required=True)
            if self.backend == "nccl":
                dist.barrier(device_ids=[int(self.device.index)])
            else:
                dist.barrier()

    def destroy(self) -> None:
        """Destroy only a process group initialized by this context."""

        if not self.enabled or not self._owns_process_group:
            return
        dist = _distributed_api(required=True)
        if dist.is_initialized():
            dist.destroy_process_group()
        self._owns_process_group = False

    def all_gather_object(self, value: Any) -> list[Any]:
        if not self.enabled:
            return [value]
        dist = _distributed_api(required=True)
        gathered: list[Any] = [None for _ in range(self.world_size)]
        dist.all_gather_object(gathered, value)
        return gathered

    def broadcast_object(self, value: Any, *, source_rank: int = 0) -> Any:
        _validate_source_rank(source_rank, self)
        if not self.enabled:
            return value
        dist = _distributed_api(required=True)
        payload = [value if self.rank == source_rank else None]
        dist.broadcast_object_list(payload, src=source_rank)
        return payload[0]


def derive_rank_seed(
    base_seed: int,
    *,
    rank: int,
    purpose: str,
    stream: int = 0,
) -> int:
    """Derive a stable, purpose-separated 63-bit seed.

    Python's randomized ``hash()`` is intentionally not used.  The binary
    encoding is versioned and length-prefixes the UTF-8 purpose, making the
    result stable across processes and Python invocations.
    """

    if not 0 <= int(base_seed) < 2**63:
        raise ValueError("base_seed must be in [0, 2**63)")
    if not 0 <= int(rank) < 2**32:
        raise ValueError("rank must be in [0, 2**32)")
    if not 0 <= int(stream) < 2**64:
        raise ValueError("stream must be in [0, 2**64)")
    if not isinstance(purpose, str) or not purpose:
        raise ValueError("purpose must be a nonempty string")
    encoded_purpose = purpose.encode("utf-8")
    payload = (
        b"NSA-NQS-DISTRIBUTED-SEED-v1\0"
        + struct.pack(
            ">QIQI",
            int(base_seed),
            int(rank),
            int(stream),
            len(encoded_purpose),
        )
        + encoded_purpose
    )
    value = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
    return value & ((1 << 63) - 1)


def _validate_context_tensor(tensor: torch.Tensor, context: DistributedContext) -> None:
    if not context.enabled:
        return
    if context.backend == "nccl" and tensor.device.type != "cuda":
        raise DistributedContractError(
            "NCCL collectives require CUDA tensors"
        )
    if context.backend == "nccl" and tensor.device != context.device:
        raise DistributedContractError(
            "NCCL tensor is on the wrong rank-local device: "
            f"tensor={tensor.device}, context={context.device}"
        )
    if context.backend == "gloo" and tensor.device.type != "cpu":
        raise DistributedContractError(
            "the CPU/Gloo contract requires CPU tensors"
        )


def _all_reduce_sum_(tensor: torch.Tensor, context: DistributedContext) -> None:
    if not context.enabled or tensor.numel() == 0:
        return
    _validate_context_tensor(tensor, context)
    dist = _distributed_api(required=True)
    payload = torch.view_as_real(tensor) if torch.is_complex(tensor) else tensor
    dist.all_reduce(payload, op=dist.ReduceOp.SUM)


@torch.no_grad()
def all_gather_equal_tensor(
    local_tensor: torch.Tensor,
    context: DistributedContext,
    *,
    concatenate_dimension: int = 0,
) -> torch.Tensor:
    """Gather equal-shape rank-local tensors and concatenate in rank order."""

    local_error: Exception | None = None
    try:
        if not isinstance(local_tensor, torch.Tensor):
            raise TypeError("local_tensor must be a torch.Tensor")
        if local_tensor.layout != torch.strided:
            raise DistributedContractError(
                "tensor all-gather requires a strided tensor"
            )
        if isinstance(concatenate_dimension, bool) or not isinstance(
            concatenate_dimension, int
        ):
            raise TypeError("concatenate_dimension must be an integer")
        if not 0 <= concatenate_dimension < local_tensor.ndim:
            raise ValueError(
                "concatenate_dimension is outside the tensor rank"
            )
        _validate_context_tensor(local_tensor, context)
    except Exception as error:
        local_error = error
    if any_rank_failed(local_error is not None, context):
        messages = context.all_gather_object(
            None
            if local_error is None
            else f"{type(local_error).__name__}: {local_error}"
        )
        raise DistributedContractError(
            f"tensor all-gather local validation failed: {messages}"
        )
    metadata = (
        tuple(local_tensor.shape),
        str(local_tensor.dtype),
        local_tensor.device.type,
        concatenate_dimension,
    )
    gathered_metadata = context.all_gather_object(metadata)
    if any(value != metadata for value in gathered_metadata):
        raise DistributedContractError(
            "tensor shapes, dtypes or device types differ across ranks: "
            f"{gathered_metadata}"
        )
    preparation_error: Exception | None = None
    try:
        contiguous = local_tensor.detach().contiguous()
    except Exception as error:
        preparation_error = error
    if any_rank_failed(preparation_error is not None, context):
        messages = context.all_gather_object(
            None
            if preparation_error is None
            else f"{type(preparation_error).__name__}: "
            f"{preparation_error}"
        )
        raise DistributedContractError(
            f"tensor all-gather preparation failed: {messages}"
        )
    if not context.enabled:
        return contiguous.clone()
    dist = _distributed_api(required=True)
    allocation_error: Exception | None = None
    try:
        gathered = [
            torch.empty_like(contiguous) for _ in range(context.world_size)
        ]
    except Exception as error:
        allocation_error = error
    if any_rank_failed(allocation_error is not None, context):
        messages = context.all_gather_object(
            None
            if allocation_error is None
            else f"{type(allocation_error).__name__}: {allocation_error}"
        )
        raise DistributedContractError(
            f"tensor all-gather allocation failed: {messages}"
        )
    dist.all_gather(gathered, contiguous)
    concatenation_error: Exception | None = None
    try:
        result = torch.cat(gathered, dim=concatenate_dimension)
    except Exception as error:
        concatenation_error = error
    if any_rank_failed(concatenation_error is not None, context):
        messages = context.all_gather_object(
            None
            if concatenation_error is None
            else f"{type(concatenation_error).__name__}: "
            f"{concatenation_error}"
        )
        raise DistributedContractError(
            f"tensor all-gather concatenation failed: {messages}"
        )
    return result


@torch.no_grad()
def global_complex_mean(
    local_values: torch.Tensor,
    context: DistributedContext,
) -> torch.Tensor:
    """Return the detached mean over the union of every rank's values."""

    if not isinstance(local_values, torch.Tensor):
        raise TypeError("local_values must be a torch.Tensor")
    if local_values.layout != torch.strided:
        raise DistributedContractError("global mean requires a strided tensor")
    _validate_context_tensor(local_values, context)
    local_sum = local_values.detach().sum()
    count = torch.tensor(
        local_values.numel(),
        dtype=torch.int64,
        device=local_values.device,
    )
    _all_reduce_sum_(local_sum, context)
    _all_reduce_sum_(count, context)
    global_count = int(count.item())
    if global_count <= 0:
        raise ValueError("the global value collection must be nonempty")
    return local_sum / global_count


def distributed_vmc_local_sum_loss(
    local_energy: torch.Tensor,
    log_psi: torch.Tensor,
    context: DistributedContext,
    *,
    global_energy_mean: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return this rank's unnormalized contribution to the global VMC loss.

    The caller must invoke :func:`synchronize_gradients` after ``backward``.
    Dividing this loss by a local batch size, or subsequently applying DDP
    gradient averaging, violates the estimator contract.
    """

    if local_energy.ndim != 1 or log_psi.ndim != 1:
        raise ValueError("local_energy and log_psi must be one-dimensional")
    if local_energy.shape != log_psi.shape or local_energy.numel() == 0:
        raise ValueError(
            "local_energy and log_psi must have the same nonempty shape"
        )
    if local_energy.device != log_psi.device:
        raise ValueError("local_energy and log_psi must be on the same device")
    detached_energy = local_energy.detach()
    energy_mean = (
        global_complex_mean(detached_energy, context)
        if global_energy_mean is None
        else global_energy_mean.detach()
    )
    if energy_mean.numel() != 1:
        raise ValueError("global_energy_mean must be scalar")
    energy_mean = energy_mean.to(
        device=detached_energy.device, dtype=detached_energy.dtype
    )
    centered_energy = detached_energy - energy_mean
    return 2.0 * torch.real(
        torch.sum(centered_energy * torch.conj(log_psi))
    )


@dataclass(frozen=True)
class GradientSyncReport:
    local_sample_count: int
    global_sample_count: int
    synchronized_parameter_count: int
    absent_parameter_count: int
    bucket_count: int
    bucket_elements: dict[str, int]


@torch.no_grad()
def synchronize_gradients(
    module: nn.Module,
    *,
    local_sample_count: int,
    context: DistributedContext,
) -> GradientSyncReport:
    """Sum local-sum gradients and normalize by the global sample count."""

    if int(local_sample_count) <= 0:
        raise ValueError("local_sample_count must be positive")
    named_parameters = list(module.named_parameters())
    count = torch.tensor(
        int(local_sample_count), dtype=torch.int64, device=context.device
    )
    _all_reduce_sum_(count, context)
    global_sample_count = int(count.item())
    if global_sample_count <= 0:
        raise DistributedContractError("global sample count must be positive")

    requires_grad = torch.tensor(
        [parameter.requires_grad for _, parameter in named_parameters],
        dtype=torch.int64,
        device=context.device,
    )
    _all_reduce_sum_(requires_grad, context)
    requires_grad_counts = requires_grad.cpu().tolist()
    divergent_requires_grad = [
        name
        for (name, _), required_count in zip(
            named_parameters, requires_grad_counts
        )
        if required_count not in (0, context.world_size)
    ]
    if divergent_requires_grad:
        preview = ", ".join(divergent_requires_grad[:8])
        suffix = "" if len(divergent_requires_grad) <= 8 else ", ..."
        raise DistributedContractError(
            "requires_grad differs across ranks for: "
            f"{preview}{suffix}"
        )

    gradient_presence = torch.tensor(
        [parameter.grad is not None for _, parameter in named_parameters],
        dtype=torch.int64,
        device=context.device,
    )
    _all_reduce_sum_(gradient_presence, context)
    presence_counts = gradient_presence.cpu().tolist()
    divergent = [
        name
        for (name, _), present_count in zip(named_parameters, presence_counts)
        if present_count not in (0, context.world_size)
    ]
    if divergent:
        preview = ", ".join(divergent[:8])
        suffix = "" if len(divergent) <= 8 else ", ..."
        raise DistributedContractError(
            "gradient presence differs across ranks for: "
            f"{preview}{suffix}"
        )

    buckets: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
    absent = 0
    for (_, parameter), required_count, present_count in zip(
        named_parameters, requires_grad_counts, presence_counts
    ):
        if required_count == 0:
            if present_count != 0:
                raise DistributedContractError(
                    "a frozen parameter unexpectedly has a gradient"
                )
            continue
        if present_count == 0:
            absent += 1
            continue
        gradient = parameter.grad
        if gradient is None:
            raise DistributedContractError(
                "gradient presence contract changed during synchronization"
            )
        if gradient.layout != torch.strided:
            raise DistributedContractError("sparse gradients are not supported")
        _validate_context_tensor(gradient, context)
        buckets.setdefault((gradient.device, gradient.dtype), []).append(gradient)

    bucket_elements: dict[str, int] = {}
    synchronized_parameters = 0
    for (device, dtype), gradients in buckets.items():
        flat = torch.cat(
            [gradient.detach().reshape(-1).contiguous() for gradient in gradients]
        )
        _all_reduce_sum_(flat, context)
        flat.div_(global_sample_count)
        offset = 0
        for gradient in gradients:
            elements = gradient.numel()
            gradient.copy_(flat[offset : offset + elements].reshape(gradient.shape))
            offset += elements
        synchronized_parameters += len(gradients)
        key = f"{device}:{dtype}"
        bucket_elements[key] = int(flat.numel())

    return GradientSyncReport(
        local_sample_count=int(local_sample_count),
        global_sample_count=global_sample_count,
        synchronized_parameter_count=synchronized_parameters,
        absent_parameter_count=absent,
        bucket_count=len(buckets),
        bucket_elements=bucket_elements,
    )


def _validate_source_rank(
    source_rank: int, context: DistributedContext
) -> None:
    if not 0 <= int(source_rank) < context.world_size:
        raise ValueError("source_rank is outside the process group")


def _module_state_tensors(
    module: nn.Module,
) -> list[tuple[str, str, torch.Tensor]]:
    state: list[tuple[str, str, torch.Tensor]] = []
    state.extend(
        ("parameter", name, parameter)
        for name, parameter in module.named_parameters()
    )
    state.extend(
        ("buffer", name, buffer)
        for name, buffer in module.named_buffers()
    )
    return state


def _state_schema(
    state: Iterable[tuple[str, str, torch.Tensor]],
) -> tuple[tuple[str, str, tuple[int, ...], str, str, bool | None], ...]:
    return tuple(
        (
            kind,
            name,
            tuple(tensor.shape),
            str(tensor.dtype),
            tensor.device.type,
            bool(tensor.requires_grad) if kind == "parameter" else None,
        )
        for kind, name, tensor in state
    )


def _validate_module_schema(
    state: list[tuple[str, str, torch.Tensor]],
    context: DistributedContext,
) -> None:
    if not context.enabled:
        return
    schemas = context.all_gather_object(_state_schema(state))
    if any(schema != schemas[0] for schema in schemas[1:]):
        raise DistributedContractError(
            "module parameter/buffer schemas differ across ranks"
        )


def _raise_if_any_rank_local_error(
    local_error: Exception | None,
    context: DistributedContext,
    *,
    phase: str,
) -> None:
    if not any_rank_failed(local_error is not None, context):
        return
    messages = context.all_gather_object(
        None
        if local_error is None
        else f"{type(local_error).__name__}: {local_error}"
    )
    raise DistributedContractError(
        f"distributed module phase {phase!r} failed: {messages}"
    )


def _broadcast_tensor_(
    tensor: torch.Tensor,
    context: DistributedContext,
    *,
    source_rank: int,
) -> None:
    if not context.enabled or tensor.numel() == 0:
        return
    preparation_error: Exception | None = None
    try:
        if tensor.layout != torch.strided:
            raise DistributedContractError(
                "only strided module state tensors can be broadcast"
            )
        _validate_context_tensor(tensor, context)
        flat = tensor.detach().reshape(-1).contiguous()
        payload = (
            torch.view_as_real(flat) if torch.is_complex(flat) else flat
        )
    except Exception as error:
        preparation_error = error
    _raise_if_any_rank_local_error(
        preparation_error,
        context,
        phase="broadcast_tensor_preparation",
    )
    dist = _distributed_api(required=True)
    dist.broadcast(payload, src=source_rank)
    commit_error: Exception | None = None
    try:
        tensor.copy_(flat.reshape(tensor.shape))
    except Exception as error:
        commit_error = error
    _raise_if_any_rank_local_error(
        commit_error,
        context,
        phase="broadcast_tensor_commit",
    )


@dataclass(frozen=True)
class ModuleBroadcastReport:
    source_rank: int
    parameter_count: int
    buffer_count: int
    tensor_elements: int


@torch.no_grad()
def broadcast_module_state(
    module: nn.Module,
    context: DistributedContext,
    *,
    source_rank: int = 0,
) -> ModuleBroadcastReport:
    """Broadcast every parameter and persistent/nonpersistent buffer."""

    _validate_source_rank(source_rank, context)
    state = _module_state_tensors(module)
    _validate_module_schema(state, context)
    for _, _, tensor in state:
        _broadcast_tensor_(tensor, context, source_rank=source_rank)
    return ModuleBroadcastReport(
        source_rank=int(source_rank),
        parameter_count=sum(kind == "parameter" for kind, _, _ in state),
        buffer_count=sum(kind == "buffer" for kind, _, _ in state),
        tensor_elements=sum(tensor.numel() for _, _, tensor in state),
    )


@dataclass(frozen=True)
class ModuleConsistencyReport:
    consistent: bool
    source_rank: int
    tensor_count: int
    max_abs_difference: float
    first_mismatch: str | None


@torch.no_grad()
def check_module_state_consistency(
    module: nn.Module,
    context: DistributedContext,
    *,
    source_rank: int = 0,
    atol: float = 0.0,
    rtol: float = 0.0,
) -> ModuleConsistencyReport:
    """Compare all ranks against ``source_rank`` without modifying the model."""

    _validate_source_rank(source_rank, context)
    if atol < 0 or rtol < 0:
        raise ValueError("atol and rtol must be nonnegative")
    state = _module_state_tensors(module)
    _validate_module_schema(state, context)
    first_mismatch: str | None = None
    max_abs_difference = 0.0
    for kind, name, tensor in state:
        reference_error: Exception | None = None
        try:
            _validate_context_tensor(tensor, context)
            reference = tensor.detach().clone()
        except Exception as error:
            reference_error = error
        _raise_if_any_rank_local_error(
            reference_error,
            context,
            phase=f"consistency_reference:{kind}:{name}",
        )
        _broadcast_tensor_(reference, context, source_rank=source_rank)
        difference_error: Exception | None = None
        try:
            if tensor.numel() == 0:
                difference = 0.0
                scale = 0.0
            elif tensor.is_floating_point() or torch.is_complex(tensor):
                local_value = tensor.detach()
                local_parts = (
                    torch.view_as_real(local_value)
                    if torch.is_complex(local_value)
                    else local_value
                )
                reference_parts = (
                    torch.view_as_real(reference)
                    if torch.is_complex(reference)
                    else reference
                )
                masks_match = bool(
                    torch.equal(
                        torch.isnan(local_parts),
                        torch.isnan(reference_parts),
                    )
                    and torch.equal(
                        torch.isposinf(local_parts),
                        torch.isposinf(reference_parts),
                    )
                    and torch.equal(
                        torch.isneginf(local_parts),
                        torch.isneginf(reference_parts),
                    )
                )
                finite_local_parts = torch.where(
                    torch.isfinite(local_parts),
                    local_parts,
                    torch.zeros_like(local_parts),
                )
                finite_reference_parts = torch.where(
                    torch.isfinite(reference_parts),
                    reference_parts,
                    torch.zeros_like(reference_parts),
                )
                if torch.is_complex(local_value):
                    finite_local = torch.view_as_complex(
                        finite_local_parts.contiguous()
                    )
                    finite_reference = torch.view_as_complex(
                        finite_reference_parts.contiguous()
                    )
                else:
                    finite_local = finite_local_parts
                    finite_reference = finite_reference_parts
                scale = float(torch.max(torch.abs(finite_reference)))
                if not masks_match:
                    difference = float("inf")
                else:
                    difference = float(
                        torch.max(
                            torch.abs(finite_local - finite_reference)
                        )
                    )
            else:
                difference = float(
                    torch.any(tensor.detach() != reference)
                )
                scale = 0.0
            global_difference = torch.tensor(
                difference,
                dtype=torch.float64,
                device=context.device,
            )
        except Exception as error:
            difference_error = error
        _raise_if_any_rank_local_error(
            difference_error,
            context,
            phase=f"consistency_difference:{kind}:{name}",
        )
        if context.enabled:
            dist = _distributed_api(required=True)
            dist.all_reduce(global_difference, op=dist.ReduceOp.MAX)
        difference = float(global_difference)
        max_abs_difference = max(max_abs_difference, difference)
        tolerance = float(atol + rtol * scale)
        if difference > tolerance and first_mismatch is None:
            first_mismatch = f"{kind}:{name}"
    return ModuleConsistencyReport(
        consistent=first_mismatch is None,
        source_rank=int(source_rank),
        tensor_count=len(state),
        max_abs_difference=max_abs_difference,
        first_mismatch=first_mismatch,
    )


def assert_module_state_consistent(
    module: nn.Module,
    context: DistributedContext,
    *,
    source_rank: int = 0,
    atol: float = 0.0,
    rtol: float = 0.0,
) -> ModuleConsistencyReport:
    report = check_module_state_consistency(
        module,
        context,
        source_rank=source_rank,
        atol=atol,
        rtol=rtol,
    )
    if not report.consistent:
        raise DistributedContractError(
            "module state differs across ranks: "
            f"first={report.first_mismatch}, "
            f"max_abs_difference={report.max_abs_difference:.6g}"
        )
    return report


@torch.no_grad()
def any_rank_failed(
    local_failed: bool,
    context: DistributedContext,
) -> bool:
    """Return true on every rank when any rank reports failure.

    This is a collective flag, not recovery from a process that has already
    exited.  Every live rank must call it at the same control-flow point.
    """

    flag = torch.tensor(
        int(bool(local_failed)), dtype=torch.int32, device=context.device
    )
    if context.enabled:
        dist = _distributed_api(required=True)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item())


global_failure_flag = any_rank_failed


__all__ = [
    "DistributedContext",
    "DistributedContractError",
    "GradientSyncReport",
    "ModuleBroadcastReport",
    "ModuleConsistencyReport",
    "all_gather_equal_tensor",
    "any_rank_failed",
    "assert_module_state_consistent",
    "broadcast_module_state",
    "check_module_state_consistency",
    "derive_rank_seed",
    "distributed_vmc_local_sum_loss",
    "global_complex_mean",
    "global_failure_flag",
    "synchronize_gradients",
]

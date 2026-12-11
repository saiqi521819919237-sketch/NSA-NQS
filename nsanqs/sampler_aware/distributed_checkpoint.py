"""Rank-complete checkpoint primitives for the experimental multi-GPU path.

This module is intentionally not wired into the production trainer yet.  It
defines and verifies the safety-critical persistence contract in isolation:

* one shared state owned by rank 0;
* one sampler/estimator/RNG payload per rank;
* an exact, equal contiguous chain partition;
* same-topology resume only;
* rank-0 atomic write followed by a synchronized success/failure decision.

The protocol has its own identifier and does not change the v7.3.1 production
checkpoint schema until the full trainer, Stage gates and qualification path
are integrated and tested.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import struct
from typing import Any, Mapping

import torch

from .checkpointing import load_strict_weights_only_checkpoint_with_sha256
from .distributed import (
    DistributedContext,
    DistributedContractError,
    any_rank_failed,
)


DISTRIBUTED_CHECKPOINT_PROTOCOL = "NSA-NQS-DISTRIBUTED-CHECKPOINT-v1"


@dataclass(frozen=True)
class DistributedCheckpointSaveReport:
    path: str
    sha256: str
    shared_state_identity_sha256: str
    save_reason: str
    world_size: int
    global_chains: int
    completed_steps: int
    model_parameter_version: int
    replaced_existing: bool


@dataclass(frozen=True)
class LoadedDistributedCheckpoint:
    path: str
    sha256: str
    shared_state_identity_sha256: str
    save_reason: str
    shared_state: dict[str | int, object]
    rank_state: dict[str | int, object]
    metadata: dict[str | int, object]
    world_size: int
    global_chains: int
    local_chain_start: int
    local_chain_count: int
    completed_steps: int
    model_parameter_version: int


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


def _require_sha256(value: object, *, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{label} must be a 64-character SHA-256")
    if any(character not in "0123456789abcdef" for character in value):
        raise ValueError(f"{label} must be lowercase hexadecimal")
    return value


def _raise_if_rank_failed(
    local_error: Exception | None,
    context: DistributedContext,
    *,
    phase: str,
) -> None:
    if not any_rank_failed(local_error is not None, context):
        return
    message = (
        None
        if local_error is None
        else f"{type(local_error).__name__}: {local_error}"
    )
    messages = context.all_gather_object(message)
    raise DistributedContractError(
        f"distributed checkpoint phase {phase!r} failed: {messages}"
    )


def _portable_snapshot(value: Any, *, location: str = "root") -> Any:
    """Clone a weights-only-compatible CPU tree and reject unsafe values."""

    if value is None or isinstance(value, (bool, int, str, bytes)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{location} contains a non-finite float")
        return value
    if isinstance(value, complex):
        if not math.isfinite(value.real) or not math.isfinite(value.imag):
            raise ValueError(f"{location} contains a non-finite complex value")
        return value
    if isinstance(value, torch.Tensor):
        if value.layout != torch.strided:
            raise ValueError(f"{location} contains a non-strided tensor")
        detached = value.detach()
        if (
            detached.is_floating_point() or torch.is_complex(detached)
        ) and not bool(torch.all(torch.isfinite(detached))):
            raise ValueError(f"{location} contains a non-finite tensor")
        return detached.cpu().clone()
    if isinstance(value, Mapping):
        result: dict[str | int, object] = {}
        for key, item in value.items():
            if isinstance(key, bool) or not isinstance(key, (str, int)):
                raise TypeError(
                    f"{location} has unsupported mapping key {key!r}"
                )
            result[key] = _portable_snapshot(
                item, location=f"{location}[{key!r}]"
            )
        return result
    if isinstance(value, (list, tuple)):
        items = [
            _portable_snapshot(
                item, location=f"{location}[{index}]"
            )
            for index, item in enumerate(value)
        ]
        return tuple(items) if isinstance(value, tuple) else items
    raise TypeError(
        f"{location} contains unsupported checkpoint value "
        f"{type(value).__name__}"
    )


def _hash_length_prefixed(
    digest: Any,
    payload: bytes,
) -> None:
    digest.update(struct.pack(">Q", len(payload)))
    digest.update(payload)


def _update_portable_digest(digest: Any, value: Any) -> None:
    if value is None:
        digest.update(b"N")
        return
    if isinstance(value, bool):
        digest.update(b"B1" if value else b"B0")
        return
    if isinstance(value, int):
        digest.update(b"I")
        _hash_length_prefixed(digest, str(value).encode("ascii"))
        return
    if isinstance(value, float):
        digest.update(b"F")
        digest.update(struct.pack(">d", value))
        return
    if isinstance(value, complex):
        digest.update(b"C")
        digest.update(struct.pack(">dd", value.real, value.imag))
        return
    if isinstance(value, str):
        digest.update(b"S")
        _hash_length_prefixed(digest, value.encode("utf-8"))
        return
    if isinstance(value, bytes):
        digest.update(b"Y")
        _hash_length_prefixed(digest, value)
        return
    if isinstance(value, torch.Tensor):
        digest.update(b"T")
        _hash_length_prefixed(digest, str(value.dtype).encode("ascii"))
        digest.update(struct.pack(">Q", value.ndim))
        for dimension in value.shape:
            digest.update(struct.pack(">q", int(dimension)))
        raw = (
            value.detach()
            .cpu()
            .contiguous()
            .reshape(-1)
            .view(torch.uint8)
            .numpy()
            .tobytes()
        )
        _hash_length_prefixed(digest, raw)
        return
    if isinstance(value, Mapping):
        digest.update(b"D")
        digest.update(struct.pack(">Q", len(value)))

        def key_order(key: object) -> tuple[int, object]:
            if isinstance(key, bool) or not isinstance(key, (str, int)):
                raise TypeError("portable mapping key is malformed")
            return (0, key) if isinstance(key, int) else (1, key)

        for key in sorted(value, key=key_order):
            _update_portable_digest(digest, key)
            _update_portable_digest(digest, value[key])
        return
    if isinstance(value, (list, tuple)):
        digest.update(b"L" if isinstance(value, list) else b"Q")
        digest.update(struct.pack(">Q", len(value)))
        for item in value:
            _update_portable_digest(digest, item)
        return
    raise TypeError(
        f"unsupported value in portable digest: {type(value).__name__}"
    )


def _portable_snapshot_sha256(snapshot: Any) -> str:
    digest = hashlib.sha256(b"NSA-NQS-PORTABLE-TREE-SHA256-v1\0")
    _update_portable_digest(digest, snapshot)
    return digest.hexdigest()


def portable_tree_sha256(value: Any) -> str:
    """Hash a portable checkpoint tree without pickle or archive metadata."""

    return _portable_snapshot_sha256(_portable_snapshot(value))


def _validate_partition(
    *,
    rank: int,
    world_size: int,
    global_chains: int,
    local_chain_start: int,
    local_chain_count: int,
) -> None:
    rank = _require_exact_int(rank, label="rank")
    world_size = _require_exact_int(
        world_size, label="world_size", minimum=1
    )
    global_chains = _require_exact_int(
        global_chains, label="global_chains", minimum=1
    )
    local_chain_start = _require_exact_int(
        local_chain_start, label="local_chain_start"
    )
    local_chain_count = _require_exact_int(
        local_chain_count, label="local_chain_count", minimum=1
    )
    if rank >= world_size:
        raise ValueError("rank is outside the distributed topology")
    if global_chains <= 0 or local_chain_count <= 0:
        raise ValueError("chain counts must be positive")
    if global_chains % world_size != 0:
        raise ValueError("global chains must be divisible by world size")
    expected_count = global_chains // world_size
    expected_start = rank * expected_count
    if local_chain_count != expected_count:
        raise ValueError(
            "local chain count violates equal contiguous partition: "
            f"expected={expected_count}, actual={local_chain_count}"
        )
    if local_chain_start != expected_start:
        raise ValueError(
            "local chain start violates rank-contiguous partition: "
            f"expected={expected_start}, actual={local_chain_start}"
        )


def _stable_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        before = os.fstat(handle.fileno())
        digest = hashlib.sha256()
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
        after = os.fstat(handle.fileno())
    before_identity = (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
        before.st_ctime_ns,
    )
    after_identity = (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    )
    if before_identity != after_identity:
        raise RuntimeError("checkpoint changed while hashing")
    return digest.hexdigest()


def _validate_shared_identity(
    gathered: list[dict[str | int, object]],
    *,
    world_size: int,
    global_chains: int,
    completed_steps: int,
    model_parameter_version: int,
    release_id: str,
    source_sha256: str,
    shared_state_identity_sha256: str,
    save_reason: str,
    target_path: str,
    allow_replace: bool,
) -> None:
    if len(gathered) != world_size:
        raise DistributedContractError("rank-state gather is incomplete")
    seen_ranks: set[int] = set()
    for expected_rank, envelope in enumerate(gathered):
        rank = int(envelope["rank"])
        if rank != expected_rank or rank in seen_ranks:
            raise DistributedContractError(
                "rank states are not ordered uniquely by rank"
            )
        seen_ranks.add(rank)
        checks = {
            "world_size": world_size,
            "global_chains": global_chains,
            "completed_steps": completed_steps,
            "model_parameter_version": model_parameter_version,
            "release_id": release_id,
            "source_sha256": source_sha256,
            "shared_state_identity_sha256": (
                shared_state_identity_sha256
            ),
            "save_reason": save_reason,
            "target_path": target_path,
            "allow_replace": allow_replace,
        }
        for key, expected in checks.items():
            if envelope.get(key) != expected:
                raise DistributedContractError(
                    f"rank {rank} disagrees on {key}: "
                    f"expected={expected!r}, actual={envelope.get(key)!r}"
                )
        _validate_partition(
            rank=rank,
            world_size=world_size,
            global_chains=global_chains,
            local_chain_start=int(envelope["local_chain_start"]),
            local_chain_count=int(envelope["local_chain_count"]),
        )


def save_rank_complete_checkpoint(
    path: str | Path,
    *,
    context: DistributedContext,
    shared_state: Mapping[object, object],
    rank_state: Mapping[object, object],
    global_chains: int,
    local_chain_start: int,
    local_chain_count: int,
    completed_steps: int,
    model_parameter_version: int,
    release_id: str,
    source_sha256: str,
    save_reason: str,
    metadata: Mapping[object, object] | None = None,
    allow_replace: bool = False,
) -> DistributedCheckpointSaveReport:
    """Atomically save one topology-bound bundle.

    Every rank must call this function at the same safe step boundary and pass
    its own real copy of ``shared_state``.  The primitive hashes every copy to
    detect model/optimizer/controller divergence; only rank 0 persists it.
    """

    local_error: Exception | None = None
    try:
        completed_steps = _require_exact_int(
            completed_steps, label="completed_steps"
        )
        model_parameter_version = _require_exact_int(
            model_parameter_version, label="model_parameter_version"
        )
        global_chains = _require_exact_int(
            global_chains, label="global_chains", minimum=1
        )
        local_chain_start = _require_exact_int(
            local_chain_start, label="local_chain_start"
        )
        local_chain_count = _require_exact_int(
            local_chain_count, label="local_chain_count", minimum=1
        )
        if not isinstance(release_id, str) or not release_id:
            raise ValueError("release identity must be a nonempty string")
        source_sha256 = _require_sha256(
            source_sha256, label="source_sha256"
        )
        if not isinstance(save_reason, str) or not save_reason.strip():
            raise ValueError("save_reason must be a nonempty string")
        if not isinstance(allow_replace, bool):
            raise TypeError("allow_replace must be a bool")
        target_path = str(Path(path).absolute())
        _validate_partition(
            rank=context.rank,
            world_size=context.world_size,
            global_chains=global_chains,
            local_chain_start=local_chain_start,
            local_chain_count=local_chain_count,
        )
        local_shared_snapshot = _portable_snapshot(
            shared_state,
            location=f"shared_state[{context.rank}]",
        )
        if not isinstance(local_shared_snapshot, dict):
            raise TypeError("shared_state snapshot must be a mapping")
        shared_state_identity_sha256 = _portable_snapshot_sha256(
            local_shared_snapshot
        )
        if context.is_primary:
            shared_snapshot = local_shared_snapshot
            metadata_snapshot = _portable_snapshot(
                {} if metadata is None else metadata,
                location="metadata",
            )
        else:
            if metadata is not None:
                raise ValueError("only rank 0 may provide metadata")
            shared_snapshot = None
            metadata_snapshot = None
        rank_snapshot = _portable_snapshot(
            rank_state, location=f"rank_state[{context.rank}]"
        )
        if not isinstance(rank_snapshot, dict):
            raise TypeError("rank_state snapshot must be a mapping")
        envelope: dict[str | int, object] = {
            "rank": context.rank,
            "world_size": context.world_size,
            "global_chains": global_chains,
            "local_chain_start": local_chain_start,
            "local_chain_count": local_chain_count,
            "completed_steps": completed_steps,
            "model_parameter_version": model_parameter_version,
            "release_id": release_id,
            "source_sha256": source_sha256,
            "shared_state_identity_sha256": (
                shared_state_identity_sha256
            ),
            "save_reason": save_reason,
            "target_path": target_path,
            "allow_replace": allow_replace,
            "payload": rank_snapshot,
        }
    except Exception as error:
        local_error = error
    _raise_if_rank_failed(local_error, context, phase="local_snapshot")

    gathered = context.all_gather_object(envelope)
    validation_error: Exception | None = None
    if context.is_primary:
        try:
            _validate_shared_identity(
                gathered,
                world_size=context.world_size,
                global_chains=int(global_chains),
                completed_steps=int(completed_steps),
                model_parameter_version=int(model_parameter_version),
                release_id=str(release_id),
                source_sha256=str(source_sha256),
                shared_state_identity_sha256=(
                    shared_state_identity_sha256
                ),
                save_reason=save_reason,
                target_path=target_path,
                allow_replace=allow_replace,
            )
        except Exception as error:
            validation_error = error
    _raise_if_rank_failed(
        validation_error, context, phase="rank_state_validation"
    )

    target = Path(target_path)
    write_error: Exception | None = None
    report_payload: dict[str, object] | None = None
    if context.is_primary:
        temporary: Path | None = None
        committed = False
        precommit_sha256: str | None = None
        try:
            if not target.parent.is_dir():
                raise FileNotFoundError(
                    f"checkpoint parent does not exist: {target.parent}"
                )
            existed = target.exists()
            temporary = target.with_name(
                f"{target.name}.tmp-rank0-{os.getpid()}"
            )
            if temporary.exists():
                raise FileExistsError(
                    f"stale checkpoint temporary exists: {temporary}"
                )
            persisted_rank_states = [
                {
                    key: value
                    for key, value in envelope.items()
                    if key not in {"target_path", "allow_replace"}
                }
                for envelope in gathered
            ]
            bundle = {
                "distributed_checkpoint_protocol": (
                    DISTRIBUTED_CHECKPOINT_PROTOCOL
                ),
                "release_id": str(release_id),
                "source_sha256": str(source_sha256),
                "shared_state_identity_sha256": (
                    shared_state_identity_sha256
                ),
                "save_reason": save_reason,
                "world_size": context.world_size,
                "global_chains": int(global_chains),
                "partition_policy": "equal_contiguous_rank_order_v1",
                "completed_steps": int(completed_steps),
                "model_parameter_version": int(model_parameter_version),
                "shared_state": shared_snapshot,
                "rank_states": persisted_rank_states,
                "metadata": metadata_snapshot,
            }
            with temporary.open("xb") as handle:
                torch.save(bundle, handle)
                handle.flush()
                os.fsync(handle.fileno())

            loaded_temporary, precommit_sha256 = (
                load_strict_weights_only_checkpoint_with_sha256(
                    temporary, map_location="cpu"
                )
            )
            portable_temporary = _portable_snapshot(
                loaded_temporary, location="serialized_bundle"
            )
            if not isinstance(portable_temporary, dict):
                raise TypeError("serialized checkpoint bundle is malformed")
            _validate_loaded_bundle(
                portable_temporary,
                context=context,
                expected_release_id=release_id,
                expected_source_sha256=source_sha256,
                expected_global_chains=global_chains,
                expected_local_chain_start=local_chain_start,
                expected_local_chain_count=local_chain_count,
            )

            if allow_replace:
                os.replace(temporary, target)
                committed = True
            else:
                # Same-directory hard-link publication is an atomic
                # create-if-absent operation.  Unlike exists()+replace(), it
                # cannot overwrite a file created by a concurrent writer.
                os.link(temporary, target)
                committed = True
                temporary.unlink()

            directory_fd = os.open(str(target.parent), os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
            sha256 = _stable_sha256(target)
            if sha256 != precommit_sha256:
                raise RuntimeError(
                    "published checkpoint bytes differ from the verified "
                    "temporary file"
                )
            report_payload = {
                "path": str(target),
                "sha256": sha256,
                "shared_state_identity_sha256": (
                    shared_state_identity_sha256
                ),
                "save_reason": save_reason,
                "world_size": context.world_size,
                "global_chains": int(global_chains),
                "completed_steps": int(completed_steps),
                "model_parameter_version": int(model_parameter_version),
                "replaced_existing": bool(existed),
            }
        except Exception as error:
            if temporary is not None and temporary.exists():
                try:
                    temporary.unlink()
                except OSError:
                    pass
            if committed:
                try:
                    committed_sha256 = _stable_sha256(target)
                except Exception as verification_error:
                    write_error = RuntimeError(
                        "checkpoint was published, but post-commit "
                        "verification also failed; do not retry blindly: "
                        f"publish_error={error}; "
                        f"verification_error={verification_error}"
                    )
                else:
                    state = (
                        "matches the precommit SHA-256"
                        if committed_sha256 == precommit_sha256
                        else "does not match the precommit SHA-256"
                    )
                    write_error = RuntimeError(
                        "checkpoint was published before a post-commit "
                        f"operation failed and {state}; do not retry blindly: "
                        f"path={target}, sha256={committed_sha256}, "
                        f"error={error}"
                    )
            else:
                write_error = error
    _raise_if_rank_failed(write_error, context, phase="atomic_rank0_write")
    report_payload = context.broadcast_object(report_payload, source_rank=0)
    if not isinstance(report_payload, dict):
        raise DistributedContractError("checkpoint save report is malformed")
    context.barrier()
    return DistributedCheckpointSaveReport(**report_payload)


def _validate_loaded_bundle(
    bundle: Mapping[str, object],
    *,
    context: DistributedContext,
    expected_release_id: str,
    expected_source_sha256: str,
    expected_global_chains: int,
    expected_local_chain_start: int,
    expected_local_chain_count: int,
) -> tuple[
    dict[str | int, object],
    dict[str | int, object],
    dict[str | int, object],
]:
    expected_global_chains = _require_exact_int(
        expected_global_chains,
        label="expected_global_chains",
        minimum=1,
    )
    expected_local_chain_start = _require_exact_int(
        expected_local_chain_start,
        label="expected_local_chain_start",
    )
    expected_local_chain_count = _require_exact_int(
        expected_local_chain_count,
        label="expected_local_chain_count",
        minimum=1,
    )
    if not isinstance(expected_release_id, str) or not expected_release_id:
        raise ValueError("expected_release_id must be nonempty")
    expected_source_sha256 = _require_sha256(
        expected_source_sha256, label="expected_source_sha256"
    )
    if (
        bundle.get("distributed_checkpoint_protocol")
        != DISTRIBUTED_CHECKPOINT_PROTOCOL
    ):
        raise ValueError("distributed checkpoint protocol mismatch")
    bundle_world_size = _require_exact_int(
        bundle.get("world_size"),
        label="checkpoint world_size",
        minimum=1,
    )
    bundle_global_chains = _require_exact_int(
        bundle.get("global_chains"),
        label="checkpoint global_chains",
        minimum=1,
    )
    completed_steps = _require_exact_int(
        bundle.get("completed_steps"),
        label="checkpoint completed_steps",
    )
    parameter_version = _require_exact_int(
        bundle.get("model_parameter_version"),
        label="checkpoint model_parameter_version",
    )
    shared_identity = _require_sha256(
        bundle.get("shared_state_identity_sha256"),
        label="checkpoint shared_state_identity_sha256",
    )
    save_reason = bundle.get("save_reason")
    if not isinstance(save_reason, str) or not save_reason.strip():
        raise ValueError("checkpoint save_reason is malformed")
    checks = {
        "release_id": expected_release_id,
        "source_sha256": expected_source_sha256,
        "world_size": context.world_size,
        "global_chains": expected_global_chains,
        "partition_policy": "equal_contiguous_rank_order_v1",
    }
    for key, expected in checks.items():
        if bundle.get(key) != expected:
            raise ValueError(
                f"distributed checkpoint {key} mismatch: "
                f"expected={expected!r}, actual={bundle.get(key)!r}"
            )
    _validate_partition(
        rank=context.rank,
        world_size=context.world_size,
        global_chains=expected_global_chains,
        local_chain_start=expected_local_chain_start,
        local_chain_count=expected_local_chain_count,
    )
    states = bundle.get("rank_states")
    if not isinstance(states, list) or len(states) != context.world_size:
        raise ValueError("distributed checkpoint rank state table is incomplete")
    for expected_rank, envelope in enumerate(states):
        if not isinstance(envelope, dict):
            raise TypeError("distributed checkpoint rank envelope is malformed")
        rank = _require_exact_int(
            envelope.get("rank"),
            label=f"rank_states[{expected_rank}].rank",
        )
        envelope_world_size = _require_exact_int(
            envelope.get("world_size"),
            label=f"rank_states[{expected_rank}].world_size",
            minimum=1,
        )
        envelope_global_chains = _require_exact_int(
            envelope.get("global_chains"),
            label=f"rank_states[{expected_rank}].global_chains",
            minimum=1,
        )
        envelope_steps = _require_exact_int(
            envelope.get("completed_steps"),
            label=f"rank_states[{expected_rank}].completed_steps",
        )
        envelope_version = _require_exact_int(
            envelope.get("model_parameter_version"),
            label=(
                f"rank_states[{expected_rank}].model_parameter_version"
            ),
        )
        envelope_start = _require_exact_int(
            envelope.get("local_chain_start"),
            label=f"rank_states[{expected_rank}].local_chain_start",
        )
        envelope_count = _require_exact_int(
            envelope.get("local_chain_count"),
            label=f"rank_states[{expected_rank}].local_chain_count",
            minimum=1,
        )
        if rank != expected_rank:
            raise ValueError("distributed checkpoint rank order is malformed")
        if (
            envelope_world_size != bundle_world_size
            or envelope_global_chains != bundle_global_chains
            or envelope_steps != completed_steps
            or envelope_version != parameter_version
            or envelope.get("release_id") != expected_release_id
            or envelope.get("source_sha256") != expected_source_sha256
            or envelope.get("shared_state_identity_sha256")
            != shared_identity
            or envelope.get("save_reason") != save_reason
        ):
            raise ValueError(
                f"distributed checkpoint rank {expected_rank} "
                "identity mismatch"
            )
        _validate_partition(
            rank=expected_rank,
            world_size=context.world_size,
            global_chains=expected_global_chains,
            local_chain_start=envelope_start,
            local_chain_count=envelope_count,
        )
        if not isinstance(envelope.get("payload"), dict):
            raise TypeError(
                f"distributed checkpoint rank {expected_rank} "
                "payload is malformed"
            )
    selected = states[context.rank]
    if (
        selected["local_chain_start"] != expected_local_chain_start
        or selected["local_chain_count"] != expected_local_chain_count
    ):
        raise ValueError("selected rank checkpoint partition mismatch")
    shared = bundle.get("shared_state")
    payload = selected.get("payload")
    metadata = bundle.get("metadata")
    if not isinstance(shared, dict):
        raise TypeError("distributed checkpoint shared_state is malformed")
    actual_shared_identity = portable_tree_sha256(shared)
    if actual_shared_identity != shared_identity:
        raise ValueError(
            "distributed checkpoint shared_state identity mismatch: "
            f"declared={shared_identity}, actual={actual_shared_identity}"
        )
    if not isinstance(payload, dict):
        raise TypeError("distributed checkpoint rank payload is malformed")
    if not isinstance(metadata, dict):
        raise TypeError("distributed checkpoint metadata is malformed")
    return shared, payload, metadata


def load_rank_complete_checkpoint(
    path: str | Path,
    *,
    context: DistributedContext,
    expected_release_id: str,
    expected_source_sha256: str,
    expected_global_chains: int,
    expected_local_chain_start: int,
    expected_local_chain_count: int,
    expected_sha256: str,
) -> LoadedDistributedCheckpoint:
    """Load this rank's state and reject every topology/identity mismatch."""

    local_error: Exception | None = None
    try:
        expected_sha256 = _require_sha256(
            expected_sha256, label="expected_sha256"
        )
        bundle, sha256 = load_strict_weights_only_checkpoint_with_sha256(
            path, map_location="cpu"
        )
        if sha256 != expected_sha256:
            raise ValueError(
                "distributed checkpoint SHA-256 mismatch: "
                f"expected={expected_sha256}, actual={sha256}"
            )
        portable_bundle = _portable_snapshot(
            bundle, location="loaded_distributed_checkpoint"
        )
        if not isinstance(portable_bundle, dict):
            raise TypeError("distributed checkpoint bundle is malformed")
        bundle = portable_bundle
        shared, rank_payload, metadata = _validate_loaded_bundle(
            bundle,
            context=context,
            expected_release_id=expected_release_id,
            expected_source_sha256=expected_source_sha256,
            expected_global_chains=expected_global_chains,
            expected_local_chain_start=expected_local_chain_start,
            expected_local_chain_count=expected_local_chain_count,
        )
        completed_steps = int(bundle["completed_steps"])
        parameter_version = int(bundle["model_parameter_version"])
        shared_identity = str(bundle["shared_state_identity_sha256"])
        save_reason = str(bundle["save_reason"])
    except Exception as error:
        local_error = error
    _raise_if_rank_failed(local_error, context, phase="load_and_validate")

    hashes = context.all_gather_object(sha256)
    if any(value != hashes[0] for value in hashes[1:]):
        raise DistributedContractError(
            "ranks loaded different distributed checkpoint bytes"
        )
    return LoadedDistributedCheckpoint(
        path=str(Path(path)),
        sha256=sha256,
        shared_state_identity_sha256=shared_identity,
        save_reason=save_reason,
        shared_state=shared,
        rank_state=rank_payload,
        metadata=metadata,
        world_size=context.world_size,
        global_chains=int(expected_global_chains),
        local_chain_start=int(expected_local_chain_start),
        local_chain_count=int(expected_local_chain_count),
        completed_steps=completed_steps,
        model_parameter_version=parameter_version,
    )


__all__ = [
    "DISTRIBUTED_CHECKPOINT_PROTOCOL",
    "DistributedCheckpointSaveReport",
    "LoadedDistributedCheckpoint",
    "load_rank_complete_checkpoint",
    "portable_tree_sha256",
    "save_rank_complete_checkpoint",
]

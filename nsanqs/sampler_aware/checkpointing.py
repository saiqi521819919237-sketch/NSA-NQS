from __future__ import annotations

import hashlib
import importlib
import io
import os
import pickle
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch


def encode_numpy_rng_state(state: tuple[object, ...]) -> dict[str, object]:
    """Encode NumPy's MT19937 state without pickled NumPy objects."""

    if len(state) != 5:
        raise ValueError("unexpected NumPy RNG state shape")
    algorithm, keys, position, has_gauss, cached_gaussian = state
    key_array = np.asarray(keys, dtype=np.uint32)
    if key_array.ndim != 1:
        raise ValueError("NumPy RNG key state must be one-dimensional")
    return {
        "algorithm": str(algorithm),
        "keys": [int(value) for value in key_array],
        "position": int(position),
        "has_gauss": int(has_gauss),
        "cached_gaussian": float(cached_gaussian),
    }


def decode_numpy_rng_state(state: Mapping[str, object]) -> tuple[object, ...]:
    keys = state.get("keys")
    if not isinstance(keys, list) or not keys:
        raise ValueError("portable NumPy RNG state lacks key data")
    return (
        str(state["algorithm"]),
        np.asarray(keys, dtype=np.uint32),
        int(state["position"]),
        int(state["has_gauss"]),
        float(state["cached_gaussian"]),
    )


def _read_stable_bytes(path: str | Path) -> bytes:
    """Read one file-descriptor snapshot and reject in-place modification.

    Atomic path replacement is safe: the open descriptor continues to refer to
    the original inode.  In-place modification is rejected so a checkpoint can
    never be loaded from bytes whose identity changed during the read.
    """

    with Path(path).open("rb") as handle:
        before = os.fstat(handle.fileno())
        payload = handle.read()
        after = os.fstat(handle.fileno())
    identity_before = (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
        before.st_ctime_ns,
    )
    identity_after = (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    )
    if identity_before != identity_after or len(payload) != before.st_size:
        raise RuntimeError("checkpoint changed while it was being read")
    return payload


def _load_sampler_checkpoint_bytes(
    payload: bytes,
    *,
    map_location: Any,
) -> dict[str, object]:
    """Deserialize an already captured checkpoint without unsafe pickle.

    Schema-9 checkpoints contain only weights-only-compatible primitives.
    Older checkpoints may contain NumPy's MT19937 array and TorchVersion; those
    exact types are narrowly allowlisted when the installed PyTorch exposes the
    safe-globals API.
    """

    try:
        value = torch.load(
            io.BytesIO(payload), map_location=map_location, weights_only=True
        )
    except pickle.UnpicklingError as first_error:
        safe_globals = getattr(torch.serialization, "safe_globals", None)
        if safe_globals is None:
            raise ValueError(
                "legacy checkpoint needs PyTorch safe-globals support; "
                "upgrade PyTorch and retry"
            ) from first_error
        from torch.torch_version import TorchVersion

        try:
            numpy_multiarray = importlib.import_module("numpy._core.multiarray")
        except ModuleNotFoundError:  # NumPy 1.x supported environment
            numpy_multiarray = importlib.import_module("numpy.core.multiarray")
        legacy_types = [
            TorchVersion,
            numpy_multiarray._reconstruct,
            np.ndarray,
            np.dtype,
            type(np.dtype(np.uint32)),
        ]
        with safe_globals(legacy_types):
            value = torch.load(
                io.BytesIO(payload), map_location=map_location, weights_only=True
            )
    if not isinstance(value, dict):
        raise ValueError("sampler-aware checkpoint must contain a mapping")
    return value


def load_sampler_checkpoint_with_sha256(
    path: str | Path,
    *,
    map_location: Any,
) -> tuple[dict[str, object], str]:
    """Load a checkpoint and bind its SHA-256 to the exact loaded bytes."""

    payload = _read_stable_bytes(path)
    checkpoint_sha256 = hashlib.sha256(payload).hexdigest()
    checkpoint = _load_sampler_checkpoint_bytes(
        payload, map_location=map_location
    )
    return checkpoint, checkpoint_sha256


def load_strict_weights_only_checkpoint_with_sha256(
    path: str | Path,
    *,
    map_location: Any,
) -> tuple[dict[str, object], str]:
    """Load a new-protocol checkpoint without any legacy safe globals.

    Historical sampler-aware checkpoints need a narrowly scoped compatibility
    path for NumPy RNG objects.  New distributed checkpoints deliberately do
    not: accepting legacy objects would weaken their portable-tree contract.
    """

    payload = _read_stable_bytes(path)
    checkpoint_sha256 = hashlib.sha256(payload).hexdigest()
    try:
        value = torch.load(
            io.BytesIO(payload),
            map_location=map_location,
            weights_only=True,
        )
    except pickle.UnpicklingError as error:
        raise ValueError(
            "strict weights-only checkpoint deserialization failed"
        ) from error
    if not isinstance(value, dict):
        raise ValueError("strict weights-only checkpoint must contain a mapping")
    return value, checkpoint_sha256


def load_sampler_checkpoint(
    path: str | Path,
    *,
    map_location: Any,
) -> dict[str, object]:
    """Load a tensor checkpoint while preserving the historical API."""

    checkpoint, _ = load_sampler_checkpoint_with_sha256(
        path, map_location=map_location
    )
    return checkpoint

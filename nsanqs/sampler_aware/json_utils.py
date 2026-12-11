from __future__ import annotations

import json
import math
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


def sanitize_json(value: Any) -> Any:
    """Convert diagnostics to strict, portable JSON values.

    Non-finite floating-point diagnostics are represented as ``null``.  They
    remain visible as unavailable values without emitting the non-standard
    ``NaN``/``Infinity`` tokens accepted by Python's permissive encoder.
    """

    if is_dataclass(value):
        return sanitize_json(asdict(value))
    if isinstance(value, dict):
        return {str(key): sanitize_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        if value.ndim == 0:
            return sanitize_json(value.item())
        return sanitize_json(value.detach().cpu().tolist())
    if isinstance(value, np.ndarray):
        return sanitize_json(value.tolist())
    if isinstance(value, np.generic):
        return sanitize_json(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, complex):
        return {
            "real": sanitize_json(float(value.real)),
            "imag": sanitize_json(float(value.imag)),
        }
    return value


def strict_json_dumps(value: Any, *, indent: int | None = None) -> str:
    return json.dumps(
        sanitize_json(value),
        ensure_ascii=False,
        indent=indent,
        allow_nan=False,
        sort_keys=False,
    )


def write_strict_json(path: str | Path, value: Any, *, indent: int = 2) -> None:
    destination = Path(path)
    destination.write_text(strict_json_dumps(value, indent=indent) + "\n", encoding="utf-8")

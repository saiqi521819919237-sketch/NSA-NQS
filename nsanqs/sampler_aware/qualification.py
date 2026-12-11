from __future__ import annotations

from collections import Counter
import math
from typing import Mapping, Sequence

import torch


def double_replica_variance(
    first: torch.Tensor,
    second: torch.Tensor,
) -> dict[str, float | int | bool | None]:
    """Separate wavefunction variance from unbiased inner-estimator noise.

    ``first`` and ``second`` must be conditionally independent stochastic local
    energy estimates evaluated on the same outer configurations.  The real
    part of their cross covariance estimates the physical complex variance.
    A finite-sample negative estimate is reported verbatim and is not silently
    clipped into a seemingly valid physical variance.
    """

    if first.ndim != 1 or second.ndim != 1 or first.shape != second.shape:
        raise ValueError("double replicas must be one-dimensional with equal shape")
    if first.numel() < 2:
        raise ValueError("double-replica variance requires at least two samples")
    finite = (
        torch.isfinite(first.real)
        & torch.isfinite(first.imag)
        & torch.isfinite(second.real)
        & torch.isfinite(second.imag)
    )
    if not bool(torch.all(finite)):
        return {
            "sample_count": int(first.numel()),
            "finite": False,
            "physical_variance_raw": None,
            "physical_variance_estimate": None,
            "physical_variance_available": False,
            "cross_covariance_imaginary": None,
            "inner_variance_estimate": None,
            "replica_mean_disagreement": None,
        }

    a = first.to(torch.complex128)
    b = second.to(torch.complex128)
    centered_a = a - a.mean()
    centered_b = b - b.mean()
    cross = torch.sum(torch.conj(centered_a) * centered_b) / (len(a) - 1)
    physical_raw = float(cross.real)
    inner = 0.5 * torch.mean(torch.abs(a - b) ** 2)
    mean_disagreement = torch.abs(a.mean() - b.mean())
    available = math.isfinite(physical_raw) and physical_raw >= 0.0
    return {
        "sample_count": int(len(a)),
        "finite": True,
        "physical_variance_raw": physical_raw,
        "physical_variance_estimate": physical_raw if available else None,
        "physical_variance_available": available,
        "cross_covariance_imaginary": float(cross.imag),
        "inner_variance_estimate": float(inner),
        "replica_mean_disagreement": float(mean_disagreement),
    }


def summarize_gradient_audit(
    exact_gradient: torch.Tensor,
    stochastic_replicates: torch.Tensor,
    *,
    min_cosine: float,
    max_relative_mean_error: float,
    max_relative_replica_noise: float,
    min_exact_norm: float = 1e-12,
) -> dict[str, object]:
    """Evaluate a stochastic local-energy gradient against an exact oracle."""

    if exact_gradient.ndim != 1:
        raise ValueError("exact gradient must be one-dimensional")
    if (
        stochastic_replicates.ndim != 2
        or stochastic_replicates.shape[1:] != exact_gradient.shape
        or stochastic_replicates.shape[0] < 2
    ):
        raise ValueError(
            "stochastic gradient audit requires at least two equal-length replicas"
        )
    if not 0.0 <= min_cosine <= 1.0:
        raise ValueError("minimum gradient cosine must lie in [0, 1]")
    if min(max_relative_mean_error, max_relative_replica_noise, min_exact_norm) < 0:
        raise ValueError("gradient audit tolerances must be nonnegative")

    exact = exact_gradient.to(torch.float64)
    replicas = stochastic_replicates.to(torch.float64)
    finite = bool(torch.all(torch.isfinite(exact))) and bool(
        torch.all(torch.isfinite(replicas))
    )
    blocking = []
    if not finite:
        blocking.append("nonfinite_gradient")
        return {
            "passed": False,
            "blocking_criteria": blocking,
            "replicate_count": int(replicas.shape[0]),
            "finite": False,
            "exact_gradient_norm": None,
            "mean_gradient_norm": None,
            "gradient_cosine": None,
            "relative_mean_error": None,
            "relative_replica_noise": None,
        }

    mean = replicas.mean(dim=0)
    exact_norm = torch.linalg.vector_norm(exact)
    mean_norm = torch.linalg.vector_norm(mean)
    exact_norm_value = float(exact_norm)
    if exact_norm_value <= min_exact_norm:
        blocking.append("exact_gradient_norm")
        cosine = None
        relative_error = None
        relative_noise = None
    else:
        denominator = exact_norm * mean_norm
        cosine = (
            float(torch.dot(exact, mean) / denominator)
            if float(denominator) > 0.0
            else -1.0
        )
        relative_error = float(torch.linalg.vector_norm(mean - exact) / exact_norm)
        deviations = replicas - mean
        relative_noise = float(
            torch.sqrt(torch.mean(torch.sum(deviations * deviations, dim=1)))
            / exact_norm
        )
        if cosine < min_cosine:
            blocking.append("gradient_cosine")
        if relative_error > max_relative_mean_error:
            blocking.append("relative_mean_error")
        if relative_noise > max_relative_replica_noise:
            blocking.append("relative_replica_noise")

    return {
        "passed": not blocking,
        "blocking_criteria": blocking,
        "replicate_count": int(replicas.shape[0]),
        "finite": True,
        "exact_gradient_norm": exact_norm_value,
        "mean_gradient_norm": float(mean_norm),
        "gradient_cosine": cosine,
        "relative_mean_error": relative_error,
        "relative_replica_noise": relative_noise,
        "thresholds": {
            "min_cosine": float(min_cosine),
            "max_relative_mean_error": float(max_relative_mean_error),
            "max_relative_replica_noise": float(max_relative_replica_noise),
            "min_exact_norm": float(min_exact_norm),
        },
    }


class StochasticGradientAuditController:
    """Fail-closed authorization for stochastic local-energy gradients."""

    def __init__(
        self,
        *,
        required: bool,
        interval_steps: int,
        max_age_steps: int,
    ):
        if interval_steps <= 0 or max_age_steps <= 0:
            raise ValueError("gradient audit interval and maximum age must be positive")
        if max_age_steps < interval_steps:
            raise ValueError("gradient audit maximum age cannot be shorter than interval")
        self.required = bool(required)
        self.interval_steps = int(interval_steps)
        self.max_age_steps = int(max_age_steps)
        self.last_audit_step: int | None = None
        self.last_report: dict[str, object] | None = None

    def should_audit(self, step: int) -> bool:
        if step <= 0:
            raise ValueError("training step must be positive")
        if not self.required:
            return False
        return (
            self.last_audit_step is None
            or step - self.last_audit_step >= self.interval_steps
        )

    def authorized(self, step: int) -> bool:
        if not self.required:
            return True
        if self.last_audit_step is None or self.last_report is None:
            return False
        age = step - self.last_audit_step
        return (
            0 <= age <= self.max_age_steps
            and bool(self.last_report.get("passed", False))
        )

    def observe(self, step: int, report: Mapping[str, object]) -> None:
        if step <= 0:
            raise ValueError("training step must be positive")
        if "passed" not in report:
            raise ValueError("gradient audit report lacks a pass/fail result")
        self.last_audit_step = int(step)
        self.last_report = dict(report)

    def state_dict(self) -> dict[str, object]:
        return {
            "required": self.required,
            "interval_steps": self.interval_steps,
            "max_age_steps": self.max_age_steps,
            "last_audit_step": self.last_audit_step,
            "last_report": self.last_report,
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        for name in ("required", "interval_steps", "max_age_steps"):
            if state.get(name) != getattr(self, name):
                raise ValueError(f"restored gradient audit controller {name} differs")
        raw_step = state.get("last_audit_step")
        self.last_audit_step = None if raw_step is None else int(raw_step)
        raw_report = state.get("last_report")
        self.last_report = None if raw_report is None else dict(raw_report)


def compute_time_to_target(
    history: Sequence[Mapping[str, object]],
    *,
    reference_energy: float | None,
    n_sites: int,
    energy_tolerance_per_site: float | None,
    max_physical_variance_per_site: float | None,
    sustained_steps: int,
) -> dict[str, object]:
    """Return the earliest sustained, fully qualified wall-clock target time."""

    if n_sites <= 0 or sustained_steps <= 0:
        raise ValueError("n_sites and sustained_steps must be positive")
    unavailable = []
    if reference_energy is None or not math.isfinite(float(reference_energy)):
        unavailable.append("missing_reference_energy")
    if energy_tolerance_per_site is None:
        unavailable.append("missing_energy_tolerance_per_site")
    elif energy_tolerance_per_site <= 0:
        raise ValueError("energy tolerance per site must be positive")
    if max_physical_variance_per_site is None:
        unavailable.append("missing_max_physical_variance_per_site")
    elif max_physical_variance_per_site <= 0:
        raise ValueError("maximum physical variance per site must be positive")
    if unavailable:
        return {
            "available": False,
            "reached": False,
            "unavailable_reasons": unavailable,
            "sustained_steps": int(sustained_steps),
        }

    assert reference_energy is not None
    assert energy_tolerance_per_site is not None
    assert max_physical_variance_per_site is not None
    decisions = []
    consecutive = 0
    start_index = None
    for index, row in enumerate(history):
        energy = row.get("energy")
        energy_standard_error = row.get("energy_standard_error")
        variance = row.get("physical_variance_estimate")
        variance_available = bool(row.get("physical_variance_available", False))
        sampler_health = row.get("sampler_health")
        sampler_ok = bool(
            isinstance(sampler_health, Mapping)
            and sampler_health.get("sampler_health_ok", False)
        )
        qualification_events = int(row.get("qualification_event_count", 0))
        energy_uncertainty_available = bool(
            isinstance(energy_standard_error, (float, int))
            and math.isfinite(float(energy_standard_error))
            and float(energy_standard_error) >= 0.0
        )
        confidence_adjusted_energy_error_per_site = (
            (
                abs(float(energy) - float(reference_energy))
                + 2.0 * float(energy_standard_error)
            ) / n_sites
            if (
                isinstance(energy, (float, int))
                and math.isfinite(float(energy))
                and energy_uncertainty_available
            )
            else None
        )
        energy_ok = bool(
            isinstance(energy, (float, int))
            and math.isfinite(float(energy))
            and confidence_adjusted_energy_error_per_site is not None
            and confidence_adjusted_energy_error_per_site
            <= energy_tolerance_per_site
        )
        variance_ok = bool(
            variance_available
            and isinstance(variance, (float, int))
            and math.isfinite(float(variance))
            and 0.0 <= float(variance) / n_sites
            <= max_physical_variance_per_site
        )
        passed = energy_ok and variance_ok and sampler_ok and qualification_events == 0
        decisions.append({
            "step": row.get("step"),
            "elapsed": row.get("elapsed"),
            "passed": passed,
            "energy_ok": energy_ok,
            "energy_uncertainty_available": energy_uncertainty_available,
            "confidence_adjusted_energy_error_per_site": (
                confidence_adjusted_energy_error_per_site
            ),
            "physical_variance_ok": variance_ok,
            "sampler_health_ok": sampler_ok,
            "qualification_event_count": qualification_events,
        })
        if passed:
            if consecutive == 0:
                start_index = index
            consecutive += 1
            if consecutive >= sustained_steps:
                assert start_index is not None
                start = history[start_index]
                confirmation = history[index]
                return {
                    "available": True,
                    "reached": True,
                    "unavailable_reasons": [],
                    "sustained_steps": int(sustained_steps),
                    "t_star_step": int(start["step"]),
                    "t_star_seconds": float(start["elapsed"]),
                    "confirmation_step": int(confirmation["step"]),
                    "confirmation_seconds": float(confirmation["elapsed"]),
                    "decisions": decisions,
                }
        else:
            consecutive = 0
            start_index = None
    return {
        "available": True,
        "reached": False,
        "unavailable_reasons": [],
        "sustained_steps": int(sustained_steps),
        "decisions": decisions,
    }


class NumericalEventLedger:
    """Bounded, explicit record of numerical fallbacks and qualification failures."""

    _SEVERITIES = {"info", "fallback", "qualification", "fatal"}

    def __init__(self, max_events: int = 256):
        if max_events <= 0:
            raise ValueError("numerical event capacity must be positive")
        self.max_events = int(max_events)
        self.total_events = 0
        self.counts: Counter[str] = Counter()
        self.recent_events: list[dict[str, object]] = []

    def record(
        self,
        event_type: str,
        *,
        step: int,
        severity: str,
        details: Mapping[str, object] | None = None,
    ) -> None:
        if not event_type or step < 0:
            raise ValueError("numerical event type must be nonempty and step nonnegative")
        if severity not in self._SEVERITIES:
            raise ValueError(f"unknown numerical event severity: {severity}")
        event = {
            "event_type": str(event_type),
            "step": int(step),
            "severity": severity,
            "details": dict(details or {}),
        }
        self.total_events += 1
        self.counts[str(event_type)] += 1
        self.recent_events.append(event)
        if len(self.recent_events) > self.max_events:
            del self.recent_events[:-self.max_events]

    def state_dict(self) -> dict[str, object]:
        return {
            "max_events": self.max_events,
            "total_events": self.total_events,
            "counts": dict(self.counts),
            "recent_events": list(self.recent_events),
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        if int(state.get("max_events", -1)) != self.max_events:
            raise ValueError("restored numerical event capacity differs")
        self.total_events = int(state.get("total_events", 0))
        self.counts = Counter(
            {str(key): int(value) for key, value in dict(state.get("counts", {})).items()}
        )
        self.recent_events = [
            dict(event) for event in list(state.get("recent_events", []))
        ][-self.max_events:]

    def as_dict(self) -> dict[str, object]:
        qualification_count = sum(
            1
            for event in self.recent_events
            if event.get("severity") in {"qualification", "fatal"}
        )
        return {
            "total_events": self.total_events,
            "counts": dict(sorted(self.counts.items())),
            "qualification_or_fatal_events_in_recent_window": qualification_count,
            "recent_events": list(self.recent_events),
        }

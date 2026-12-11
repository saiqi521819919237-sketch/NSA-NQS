from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Mapping

import numpy as np


@dataclass(frozen=True)
class ParameterDriftDiagnostics:
    """Shape change of log |psi|^2 on the live persistent configurations.

    A common offset in log |psi|^2 is physically only a normalization change.
    All reported magnitudes therefore use a median-centred log-density change.
    """

    sample_count: int
    median_log_density_shift: float | None
    centered_abs_p50: float | None
    centered_abs_p90: float | None
    centered_abs_max: float | None
    reweighting_ess_fraction: float | None
    finite: bool
    status: str

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def compute_parameter_drift(
    old_log_psi: np.ndarray, new_log_psi: np.ndarray
) -> ParameterDriftDiagnostics:
    """Compare old/new targets without confusing normalization with drift."""

    old = np.asarray(old_log_psi)
    new = np.asarray(new_log_psi)
    if old.shape != new.shape:
        raise ValueError("old and new log-wavefunctions must have identical shapes")
    if old.ndim != 1 or old.size == 0:
        raise ValueError("log-wavefunctions must be nonempty one-dimensional arrays")

    log_weight = 2.0 * (new.real.astype(np.float64) - old.real.astype(np.float64))
    if not np.all(np.isfinite(log_weight)):
        return ParameterDriftDiagnostics(
            sample_count=int(old.size),
            median_log_density_shift=None,
            centered_abs_p50=None,
            centered_abs_p90=None,
            centered_abs_max=None,
            reweighting_ess_fraction=None,
            finite=False,
            status="nonfinite_log_density_change",
        )

    median_shift = float(np.median(log_weight))
    centered = log_weight - median_shift
    absolute = np.abs(centered)
    # Subtracting max makes this stable even when the physical density changes
    # by hundreds of log units. The common scale cancels in the ESS ratio.
    stable = centered - float(np.max(centered))
    weights = np.exp(stable)
    denominator = float(old.size * np.sum(weights * weights))
    ess_fraction = float(np.sum(weights) ** 2 / denominator)
    return ParameterDriftDiagnostics(
        sample_count=int(old.size),
        median_log_density_shift=median_shift,
        centered_abs_p50=float(np.quantile(absolute, 0.50)),
        centered_abs_p90=float(np.quantile(absolute, 0.90)),
        centered_abs_max=float(np.max(absolute)),
        reweighting_ess_fraction=ess_fraction,
        finite=True,
        status="ok",
    )


class AdaptiveSweepController:
    """Conservative feedback controller for persistent-chain transition counts.

    It changes only how many already-correct Markov transitions are applied;
    it never alters either delayed-acceptance probability.
    """

    def __init__(
        self,
        *,
        enabled: bool,
        initial_sweeps: int,
        min_sweeps: int,
        max_sweeps: int,
        target_ess_fraction: float,
        target_rhat: float,
        decrease_patience: int,
        drift_tolerance: float,
        reweighting_ess_threshold: float,
    ):
        if not (1 <= min_sweeps <= initial_sweeps <= max_sweeps):
            raise ValueError("sweep bounds must satisfy 1 <= min <= initial <= max")
        if not (0.0 < target_ess_fraction <= 1.0):
            raise ValueError("target ESS fraction must lie in (0, 1]")
        if target_rhat < 1.0:
            raise ValueError("target R-hat must be at least 1")
        if decrease_patience <= 0:
            raise ValueError("decrease patience must be positive")
        if drift_tolerance <= 0.0:
            raise ValueError("drift tolerance must be positive")
        if not (0.0 < reweighting_ess_threshold <= 1.0):
            raise ValueError("reweighting ESS threshold must lie in (0, 1]")
        self.enabled = enabled
        self.current_sweeps = initial_sweeps
        self.min_sweeps = min_sweeps
        self.max_sweeps = max_sweeps
        self.target_ess_fraction = target_ess_fraction
        self.target_rhat = target_rhat
        self.decrease_patience = decrease_patience
        self.drift_tolerance = drift_tolerance
        self.reweighting_ess_threshold = reweighting_ess_threshold
        self._good_probe_streak = 0
        self._saturated_bad_probe_streak = 0

    def state_dict(self) -> dict[str, object]:
        return {
            "current_sweeps": self.current_sweeps,
            "good_probe_streak": self._good_probe_streak,
            "saturated_bad_probe_streak": self._saturated_bad_probe_streak,
        }

    def load_state_dict(self, state: Mapping[str, object]):
        current = int(state["current_sweeps"])
        if not self.min_sweeps <= current <= self.max_sweeps:
            raise ValueError("restored sweep count is outside controller bounds")
        self.current_sweeps = current
        self._good_probe_streak = int(state["good_probe_streak"])
        self._saturated_bad_probe_streak = int(
            state["saturated_bad_probe_streak"]
        )

    @staticmethod
    def _available_probe_metrics(
        probe: Mapping[str, object],
    ) -> tuple[list[float], list[float], list[str]]:
        observables = probe.get("observables")
        if not isinstance(observables, Mapping) or not observables:
            return [], [], ["missing_observables"]
        ess_fractions: list[float] = []
        rhats: list[float] = []
        unavailable: list[str] = []
        ess_scale_raw = probe.get(
            "ess_fraction_scale", probe.get("proposal_rounds_per_sweep", 1)
        )
        ess_scale = (
            float(ess_scale_raw)
            if isinstance(ess_scale_raw, (int, float))
            and math.isfinite(float(ess_scale_raw))
            and float(ess_scale_raw) > 0
            else 1.0
        )
        for name, raw in observables.items():
            if not isinstance(raw, Mapping) or not raw.get("estimate_available", False):
                status = raw.get("status", "malformed") if isinstance(raw, Mapping) else "malformed"
                unavailable.append(f"{name}:{status}")
                continue
            chains = raw.get("chains")
            draws = raw.get("draws_per_chain")
            ess = raw.get("ess")
            rhat = raw.get("split_rhat")
            if not all(isinstance(value, (int, float)) for value in (chains, draws, ess, rhat)):
                unavailable.append(f"{name}:malformed")
                continue
            total = float(chains) * float(draws)
            if total <= 0 or not all(math.isfinite(float(value)) for value in (ess, rhat)):
                unavailable.append(f"{name}:nonfinite")
                continue
            # The raw trace records every proposal round, whereas the control
            # variable counts whole sweeps. Convert the raw ESS fraction to a
            # sweep-scale estimate; otherwise an IACT shorter than one sweep
            # would spuriously force the controller to its maximum forever.
            ess_fractions.append(
                min(1.0, max(0.0, float(ess) * ess_scale / total))
            )
            rhats.append(float(rhat))
        return ess_fractions, rhats, unavailable

    def observe_probe(self, probe: Mapping[str, object]) -> dict[str, object]:
        """Update future collection sweeps from a fixed-target diagnostic probe."""

        old = self.current_sweeps
        ess_fractions, rhats, unavailable = self._available_probe_metrics(probe)
        worst_rhat = max(rhats) if rhats else None
        worst_ess_fraction = min(ess_fractions) if ess_fractions else None

        if not self.enabled:
            reason = "adaptive_sampling_disabled"
            self._good_probe_streak = 0
            self._saturated_bad_probe_streak = 0
        elif unavailable:
            self.current_sweeps = min(self.max_sweeps, self.current_sweeps + 1)
            self._good_probe_streak = 0
            reason = "diagnostic_unavailable_conservative_increase"
        else:
            assert worst_rhat is not None and worst_ess_fraction is not None
            severe = worst_rhat > max(1.2, self.target_rhat) or worst_ess_fraction < min(
                0.1, self.target_ess_fraction
            )
            bad = (
                worst_rhat > self.target_rhat
                or worst_ess_fraction < self.target_ess_fraction
            )
            if severe:
                self.current_sweeps = min(
                    self.max_sweeps, max(self.current_sweeps + 1, 2 * self.current_sweeps)
                )
                self._good_probe_streak = 0
                reason = "severe_mixing_failure"
            elif bad:
                self.current_sweeps = min(self.max_sweeps, self.current_sweeps + 1)
                self._good_probe_streak = 0
                reason = "mixing_target_not_met"
            else:
                self._good_probe_streak += 1
                if self._good_probe_streak >= self.decrease_patience:
                    self.current_sweeps = max(self.min_sweeps, self.current_sweeps - 1)
                    self._good_probe_streak = 0
                    reason = "sustained_good_mixing_decrease"
                else:
                    reason = "good_mixing_waiting_for_hysteresis"

        bad_or_unavailable = bool(unavailable) or (
            worst_rhat is not None
            and worst_ess_fraction is not None
            and (
                worst_rhat > self.target_rhat
                or worst_ess_fraction < self.target_ess_fraction
            )
        )
        saturated_bad = bool(
            self.enabled and self.current_sweeps == self.max_sweeps and bad_or_unavailable
        )
        self._saturated_bad_probe_streak = (
            self._saturated_bad_probe_streak + 1 if saturated_bad else 0
        )
        return {
            "enabled": self.enabled,
            "previous_sweeps_between": old,
            "next_sweeps_between": self.current_sweeps,
            "reason": reason,
            "worst_sweep_scale_ess_fraction": worst_ess_fraction,
            "worst_split_rhat": worst_rhat,
            "unavailable_observables": unavailable,
            "good_probe_streak": self._good_probe_streak,
            "saturated_bad_probe_streak": self._saturated_bad_probe_streak,
            "saturated_unresolved": self._saturated_bad_probe_streak >= 3,
        }

    def choose_rejuvenation_sweeps(
        self,
        drift: ParameterDriftDiagnostics,
        *,
        reset_chain_ids: list[int],
        mild_rethermalization_sweeps: int,
        max_rethermalization_sweeps: int,
    ) -> tuple[int, str]:
        """Choose post-update transitions independently of sample thinning.

        ``current_sweeps`` controls spacing between retained training samples.
        Re-equilibration after a parameter update is a different operation and
        is therefore bounded by its own configuration.  Coupling the two made
        a failed mixing probe force the full rethermalization cost on every
        optimizer step without providing a genuine fixed-target recovery.
        """

        if not 1 <= mild_rethermalization_sweeps <= max_rethermalization_sweeps:
            raise ValueError(
                "rethermalization bounds must satisfy 1 <= mild <= max"
            )
        mild = mild_rethermalization_sweeps
        full = max_rethermalization_sweeps
        if reset_chain_ids:
            return full, "support_reset_full_warmup"
        if not drift.finite:
            return full, "nonfinite_parameter_drift_full_warmup"
        assert drift.centered_abs_p90 is not None
        assert drift.reweighting_ess_fraction is not None
        if not self.enabled:
            return mild, "adaptive_sampling_disabled"
        if (
            drift.centered_abs_p90 <= self.drift_tolerance
            and drift.reweighting_ess_fraction >= self.reweighting_ess_threshold
        ):
            return mild, "mild_parameter_drift"
        if (
            drift.centered_abs_p90 <= 4.0 * self.drift_tolerance
            and drift.reweighting_ess_fraction
            >= 0.25 * self.reweighting_ess_threshold
        ):
            return min(full, max(2 * mild, mild + 1)), "moderate_parameter_drift"
        return full, "severe_parameter_drift_full_warmup"


class AdaptiveResidualController:
    """Audit-driven residual sample budget with conservative hysteresis."""

    def __init__(
        self,
        *,
        enabled: bool,
        initial_samples: int,
        min_samples: int,
        max_samples: int,
        allowed_noise_fraction: float,
        absolute_noise_tolerance: float,
        min_audits: int,
        audit_window: int,
        decrease_patience: int,
        exact_threshold_fraction: float,
    ):
        if not 1 <= min_samples <= initial_samples <= max_samples:
            raise ValueError(
                "residual sample bounds require 1 <= min <= initial <= max"
            )
        if not 0 < allowed_noise_fraction <= 1:
            raise ValueError("allowed residual noise fraction must lie in (0, 1]")
        if absolute_noise_tolerance < 0:
            raise ValueError("absolute residual noise tolerance must be nonnegative")
        if min_audits < 2 or audit_window < min_audits:
            raise ValueError("residual audit window must contain at least min_audits >= 2")
        if decrease_patience <= 0:
            raise ValueError("residual decrease patience must be positive")
        if not 0 < exact_threshold_fraction <= 1:
            raise ValueError("exact threshold fraction must lie in (0, 1]")
        self.enabled = bool(enabled)
        self.current_samples = int(initial_samples)
        self.min_samples = int(min_samples)
        self.max_samples = int(max_samples)
        self.allowed_noise_fraction = float(allowed_noise_fraction)
        self.absolute_noise_tolerance = float(absolute_noise_tolerance)
        self.min_audits = int(min_audits)
        self.audit_window = int(audit_window)
        self.decrease_patience = int(decrease_patience)
        self.exact_threshold_fraction = float(exact_threshold_fraction)
        self.good_window_streak = 0
        self.force_exact = False
        self.saturated_unresolved = False

    def state_dict(self) -> dict[str, object]:
        return {
            "enabled": self.enabled,
            "current_samples": self.current_samples,
            "min_samples": self.min_samples,
            "max_samples": self.max_samples,
            "allowed_noise_fraction": self.allowed_noise_fraction,
            "absolute_noise_tolerance": self.absolute_noise_tolerance,
            "min_audits": self.min_audits,
            "audit_window": self.audit_window,
            "decrease_patience": self.decrease_patience,
            "exact_threshold_fraction": self.exact_threshold_fraction,
            "good_window_streak": self.good_window_streak,
            "force_exact": self.force_exact,
            "saturated_unresolved": self.saturated_unresolved,
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        immutable = (
            "enabled", "min_samples", "max_samples", "allowed_noise_fraction",
            "absolute_noise_tolerance", "min_audits", "audit_window",
            "decrease_patience", "exact_threshold_fraction",
        )
        for name in immutable:
            current = getattr(self, name)
            restored = state[name]
            if isinstance(current, float):
                if not math.isclose(current, float(restored), rel_tol=0.0, abs_tol=1e-15):
                    raise ValueError(f"restored residual controller {name} differs")
            elif current != restored:
                raise ValueError(f"restored residual controller {name} differs")
        self.current_samples = int(state["current_samples"])
        self.good_window_streak = int(state["good_window_streak"])
        self.force_exact = bool(state["force_exact"])
        self.saturated_unresolved = bool(state["saturated_unresolved"])

    def observe(
        self,
        audit_report: Mapping[str, object],
        *,
        typical_connected_terms: float,
    ) -> dict[str, object]:
        previous = self.current_samples
        usable = int(audit_report.get("usable_stochastic_audits", 0))
        noise_constant = audit_report.get("noise_constant_estimate")
        exact_variance = audit_report.get("exact_energy_real_variance")
        base = {
            "enabled": self.enabled,
            "previous_residual_samples": previous,
            "next_residual_samples": self.current_samples,
            "force_exact_local_energy": self.force_exact,
            "usable_stochastic_audits": usable,
            "audit_window": self.audit_window,
            "typical_connected_terms": float(typical_connected_terms),
            "good_window_streak": self.good_window_streak,
            "saturated_unresolved": self.saturated_unresolved,
        }
        if not self.enabled:
            return {**base, "reason": "adaptive_residual_sampling_disabled"}
        if self.force_exact:
            return {**base, "reason": "exact_local_energy_already_selected"}
        if usable < self.min_audits or noise_constant is None or exact_variance is None:
            self.good_window_streak = 0
            return {
                **base,
                "reason": "insufficient_residual_audits",
                "good_window_streak": self.good_window_streak,
            }
        target_variance = max(
            self.allowed_noise_fraction * max(float(exact_variance), 0.0),
            self.absolute_noise_tolerance ** 2,
        )
        predicted_noise = float(noise_constant) / max(self.current_samples, 1)
        required_samples = max(
            self.min_samples, int(math.ceil(float(noise_constant) / target_variance))
        )
        exact_threshold = max(
            1, int(math.floor(self.exact_threshold_fraction * typical_connected_terms))
        )
        reason = "residual_noise_within_target"
        if typical_connected_terms > 0 and required_samples > exact_threshold:
            self.force_exact = True
            self.good_window_streak = 0
            reason = "required_k_exceeds_exact_cost_threshold"
        elif predicted_noise > 1.25 * target_variance:
            self.good_window_streak = 0
            self.current_samples = min(
                self.max_samples,
                max(self.current_samples * 2, required_samples),
            )
            self.saturated_unresolved = (
                self.current_samples == self.max_samples
                and required_samples > self.max_samples
            )
            reason = (
                "residual_k_saturated_unresolved"
                if self.saturated_unresolved else "residual_noise_high_increase_k"
            )
        elif predicted_noise < 0.25 * target_variance:
            self.good_window_streak += 1
            if self.good_window_streak >= self.decrease_patience:
                self.current_samples = max(
                    self.min_samples,
                    required_samples,
                    self.current_samples // 2,
                )
                self.good_window_streak = 0
                reason = "sustained_low_residual_noise_decrease_k"
            else:
                reason = "low_residual_noise_waiting_for_hysteresis"
        else:
            self.good_window_streak = 0
        return {
            **base,
            "next_residual_samples": self.current_samples,
            "force_exact_local_energy": self.force_exact,
            "target_residual_noise_variance": target_variance,
            "predicted_residual_noise_variance": predicted_noise,
            "required_residual_samples_prediction": required_samples,
            "exact_cost_threshold_samples": exact_threshold,
            "good_window_streak": self.good_window_streak,
            "saturated_unresolved": self.saturated_unresolved,
            "reason": reason,
        }

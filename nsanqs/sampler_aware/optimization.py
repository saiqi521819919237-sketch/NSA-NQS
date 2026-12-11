from __future__ import annotations

from collections import deque
import math

import torch


def vmc_surrogate_loss(
    local_energy: torch.Tensor, log_psi: torch.Tensor
) -> torch.Tensor:
    """Unbiased sample VMC surrogate with normalization-safe centering."""

    if local_energy.ndim != 1 or log_psi.ndim != 1:
        raise ValueError("local_energy and log_psi must be one-dimensional")
    if local_energy.shape != log_psi.shape or local_energy.numel() == 0:
        raise ValueError("local_energy and log_psi must have the same nonempty shape")
    centered_energy = (local_energy - local_energy.mean()).detach()
    centered_log_psi = log_psi - log_psi.mean()
    return 2.0 * torch.real(
        torch.mean(centered_energy * torch.conj(centered_log_psi))
    )


def vmc_gradient_vector(
    local_energy: torch.Tensor,
    log_psi: torch.Tensor,
    parameters,
    *,
    retain_graph: bool = False,
) -> torch.Tensor:
    """Return a realified VMC gradient without mutating ``parameter.grad``.

    Complex PyTorch parameters use Wirtinger gradients.  Concatenating real and
    imaginary components gives a real vector suitable for cosine/error audits
    without changing the production optimizer's gradient buffers.
    """

    trainable = tuple(parameter for parameter in parameters if parameter.requires_grad)
    if not trainable:
        raise ValueError("VMC gradient audit requires trainable parameters")
    loss = vmc_surrogate_loss(local_energy, log_psi)
    gradients = torch.autograd.grad(
        loss,
        trainable,
        retain_graph=retain_graph,
        create_graph=False,
        allow_unused=True,
    )
    pieces = []
    for parameter, gradient in zip(trainable, gradients):
        value = torch.zeros_like(parameter) if gradient is None else gradient
        if torch.is_complex(value):
            pieces.extend((value.real.reshape(-1), value.imag.reshape(-1)))
        else:
            pieces.append(value.reshape(-1))
    return torch.cat([piece.to(torch.float64) for piece in pieces])


@torch.no_grad()
def energy_batch_diagnostics(
    local_energy: torch.Tensor, chain_ids: torch.Tensor
) -> dict[str, object]:
    """Report sample spread and a chain-cluster standard error.

    The cluster error treats persistent chains as independent clusters. It is
    more honest than treating repeated draws from one chain as independent,
    but it is still a training diagnostic rather than a frozen-chain MC error.
    """

    if local_energy.ndim != 1 or chain_ids.ndim != 1:
        raise ValueError("local_energy and chain_ids must be one-dimensional")
    if local_energy.numel() != chain_ids.numel() or local_energy.numel() == 0:
        raise ValueError("local_energy and chain_ids must have equal nonzero length")
    finite = torch.isfinite(local_energy.real) & torch.isfinite(local_energy.imag)
    if not bool(torch.all(finite)):
        return {
            "batch_energy_finite": False,
            "nonfinite_local_energy_count": int(torch.count_nonzero(~finite)),
        }

    real = local_energy.real.double()
    imag = local_energy.imag.double()
    count = len(real)

    def standard_error(values: torch.Tensor) -> float | None:
        if len(values) < 2:
            return None
        return float(values.std(unbiased=True) / math.sqrt(len(values)))

    unique_chains = torch.unique(chain_ids, sorted=True)
    chain_real_means = torch.stack(
        [real[chain_ids == chain].mean() for chain in unique_chains]
    )
    chain_imag_means = torch.stack(
        [imag[chain_ids == chain].mean() for chain in unique_chains]
    )
    quantiles = torch.quantile(
        real,
        torch.tensor([0.05, 0.50, 0.95], device=real.device, dtype=real.dtype),
    )
    return {
        "batch_energy_finite": True,
        "nonfinite_local_energy_count": 0,
        "energy_standard_error_naive": standard_error(real),
        "imaginary_energy_standard_error_naive": standard_error(imag),
        "energy_chain_cluster_standard_error": standard_error(chain_real_means),
        "imaginary_energy_chain_cluster_standard_error": standard_error(
            chain_imag_means
        ),
        "energy_chain_clusters": int(len(unique_chains)),
        "energy_p05": float(quantiles[0]),
        "energy_median": float(quantiles[1]),
        "energy_p95": float(quantiles[2]),
        "energy_min": float(real.min()),
        "energy_max": float(real.max()),
        "energy_sample_count": count,
    }


@torch.no_grad()
def optimizer_gradient_group_diagnostics(optimizer) -> dict[str, object]:
    """Measure pre-clipping gradient norms for each named optimizer group.

    A single global norm cannot distinguish a noisy local/backflow force from
    an NSA or reference-determinant force.  The paired 64/128-chain experiment
    showed that this distinction is required before changing an optimizer or
    a sampling budget.  This function is diagnostic only and never mutates a
    gradient.
    """

    norms: dict[str, float] = {}
    elements: dict[str, int] = {}
    parameters_with_grad: dict[str, int] = {}
    for index, group in enumerate(optimizer.param_groups):
        name = str(group.get("name", f"group_{index}"))
        if name in norms:
            raise ValueError(f"duplicate optimizer parameter-group name: {name}")
        tensor_norms = []
        count = 0
        parameter_count = 0
        for parameter in group["params"]:
            gradient = parameter.grad
            if gradient is None:
                continue
            parameter_count += 1
            count += gradient.numel()
            tensor_norms.append(torch.linalg.vector_norm(gradient.detach()).double())
        total = (
            torch.linalg.vector_norm(torch.stack(tensor_norms))
            if tensor_norms else torch.zeros((), dtype=torch.float64)
        )
        norms[name] = float(total)
        elements[name] = int(count)
        parameters_with_grad[name] = int(parameter_count)
    return {
        "norms": norms,
        "gradient_elements": elements,
        "parameters_with_grad": parameters_with_grad,
    }


@torch.no_grad()
def snapshot_optimizer_parameter_groups(optimizer) -> dict[str, list[torch.Tensor]]:
    """Clone parameters that will actually receive an optimizer update."""

    snapshots: dict[str, list[torch.Tensor]] = {}
    for index, group in enumerate(optimizer.param_groups):
        name = str(group.get("name", f"group_{index}"))
        if name in snapshots:
            raise ValueError(f"duplicate optimizer parameter-group name: {name}")
        snapshots[name] = [
            parameter.detach().clone()
            for parameter in group["params"]
            if parameter.grad is not None
        ]
    return snapshots


@torch.no_grad()
def optimizer_parameter_update_diagnostics(
    optimizer,
    before: dict[str, list[torch.Tensor]],
) -> dict[str, object]:
    """Measure the applied update, not merely the pre-clipping gradient.

    Adam rescales coordinates, so a large raw gradient can still produce a
    small and physically benign update.  The relative group update separates
    this trust-region-like regime from a genuinely explosive optimizer step.
    """

    groups: dict[str, dict[str, object]] = {}
    total_parameter_squares = 0.0
    total_update_squares = 0.0
    all_finite = True
    for index, group in enumerate(optimizer.param_groups):
        name = str(group.get("name", f"group_{index}"))
        active_parameters = [
            parameter.detach()
            for parameter in group["params"]
            if parameter.grad is not None
        ]
        saved = before.get(name)
        if saved is None or len(saved) != len(active_parameters):
            raise ValueError(f"parameter snapshot mismatch for optimizer group {name}")
        parameter_squares = 0.0
        update_squares = 0.0
        max_tensor_relative = 0.0
        for old, new in zip(saved, active_parameters):
            if old.shape != new.shape or old.device != new.device:
                raise ValueError(f"parameter snapshot shape/device mismatch for {name}")
            old_norm = float(torch.linalg.vector_norm(old).double())
            update_norm = float(torch.linalg.vector_norm(new - old).double())
            finite = math.isfinite(old_norm) and math.isfinite(update_norm)
            all_finite = all_finite and finite
            if finite:
                parameter_squares += old_norm * old_norm
                update_squares += update_norm * update_norm
                max_tensor_relative = max(
                    max_tensor_relative,
                    update_norm / max(old_norm, 1e-30),
                )
        parameter_norm = math.sqrt(parameter_squares)
        update_norm = math.sqrt(update_squares)
        relative = update_norm / max(parameter_norm, 1e-30)
        groups[name] = {
            "active_parameter_tensors": len(active_parameters),
            "parameter_norm_before": parameter_norm,
            "applied_update_norm": update_norm,
            "relative_applied_update_norm": relative,
            "max_tensor_relative_applied_update_norm": max_tensor_relative,
        }
        total_parameter_squares += parameter_squares
        total_update_squares += update_squares
    total_parameter_norm = math.sqrt(total_parameter_squares)
    total_update_norm = math.sqrt(total_update_squares)
    return {
        "finite": all_finite,
        "parameter_norm_before": total_parameter_norm,
        "applied_update_norm": total_update_norm,
        "relative_applied_update_norm": (
            total_update_norm / max(total_parameter_norm, 1e-30)
        ),
        "groups": groups,
    }


def _median(values) -> float | None:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return None
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return 0.5 * (ordered[middle - 1] + ordered[middle])


def _pearson_log_correlation(pairs) -> float | None:
    if len(pairs) < 3:
        return None
    left = [float(pair[0]) for pair in pairs]
    right = [float(pair[1]) for pair in pairs]
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    covariance = sum(
        (x - left_mean) * (y - right_mean) for x, y in zip(left, right)
    )
    left_scale = math.sqrt(sum((x - left_mean) ** 2 for x in left))
    right_scale = math.sqrt(sum((y - right_mean) ** 2 for y in right))
    denominator = left_scale * right_scale
    if denominator == 0.0:
        return None
    return covariance / denominator


class OptimizerStabilityController:
    """Stage-local LR protection conditioned on actual parameter drift.

    A raw global gradient norm depends on the active parameter block and can be
    above a fixed clipping threshold throughout an otherwise stable VMC stage.
    Persistent clipping is therefore retained as a diagnostic, but it causes a
    learning-rate backoff only when the post-update target distribution also
    shows at least moderate drift.  Each training stage owns independent state,
    so Stage-1 evidence cannot silently suppress a previously frozen NSA block.
    """

    def __init__(
        self,
        *,
        backoff_factor: float,
        clipping_patience: int,
        max_backoffs: int,
        window: int,
    ):
        if not (0.0 < backoff_factor < 1.0):
            raise ValueError("backoff_factor must lie in (0, 1)")
        if clipping_patience <= 0 or max_backoffs < 0 or window <= 0:
            raise ValueError("patience/window must be positive and max_backoffs nonnegative")
        self.backoff_factor = backoff_factor
        self.clipping_patience = clipping_patience
        self.max_backoffs = max_backoffs
        self.window = window
        self.active_stage = 1
        self._stage_states: dict[int, dict[str, object]] = {
            1: self._new_stage_state()
        }

    def _new_stage_state(self) -> dict[str, object]:
        return {
            "lr_scale": 1.0,
            "total_backoffs": 0,
            "consecutive_clipped_steps": 0,
            "recent_clipping": deque(maxlen=self.window),
            "recent_gradient_norms": deque(maxlen=self.window),
            "recent_log_gradient_variance_pairs": deque(maxlen=self.window),
        }

    @property
    def _active(self) -> dict[str, object]:
        return self._stage_states[self.active_stage]

    @property
    def lr_scale(self) -> float:
        return float(self._active["lr_scale"])

    @property
    def total_backoffs(self) -> int:
        return int(self._active["total_backoffs"])

    @property
    def consecutive_clipped_steps(self) -> int:
        return int(self._active["consecutive_clipped_steps"])

    def activate_stage(self, stage: int) -> dict[str, object]:
        stage = int(stage)
        if stage <= 0:
            raise ValueError("optimizer stability stage must be positive")
        previous_stage = self.active_stage
        created = stage not in self._stage_states
        if created:
            self._stage_states[stage] = self._new_stage_state()
        self.active_stage = stage
        return {
            "previous_stage": previous_stage,
            "active_stage": stage,
            "new_stage_state": created,
            "lr_stability_scale": self.lr_scale,
            "total_lr_backoffs": self.total_backoffs,
        }

    def _stage_summary(self, stage: int) -> dict[str, object]:
        state = self._stage_states[stage]
        recent_clipping = state["recent_clipping"]
        recent_norms = state["recent_gradient_norms"]
        pairs = state["recent_log_gradient_variance_pairs"]
        clipping_fraction = (
            sum(recent_clipping) / len(recent_clipping)
            if recent_clipping else 0.0
        )
        return {
            "lr_scale": float(state["lr_scale"]),
            "total_backoffs": int(state["total_backoffs"]),
            "consecutive_clipped_steps": int(
                state["consecutive_clipped_steps"]
            ),
            "clipping_fraction_in_window": clipping_fraction,
            "clipping_window_length": len(recent_clipping),
            "gradient_norm_window_median": _median(recent_norms),
            "gradient_estimator_variance_log_correlation": (
                _pearson_log_correlation(pairs)
            ),
            "gradient_variance_pairs_in_window": len(pairs),
        }

    def state_dict(self) -> dict[str, object]:
        return {
            "state_schema_version": 2,
            "active_stage": self.active_stage,
            "stages": {
                str(stage): {
                    "lr_scale": float(state["lr_scale"]),
                    "total_backoffs": int(state["total_backoffs"]),
                    "consecutive_clipped_steps": int(
                        state["consecutive_clipped_steps"]
                    ),
                    "recent_clipping": list(state["recent_clipping"]),
                    "recent_gradient_norms": list(
                        state["recent_gradient_norms"]
                    ),
                    "recent_log_gradient_variance_pairs": list(
                        state["recent_log_gradient_variance_pairs"]
                    ),
                }
                for stage, state in sorted(self._stage_states.items())
            },
        }

    def load_state_dict(
        self, state: dict[str, object], *, legacy_stage: int = 1
    ) -> None:
        if int(state.get("state_schema_version", 1)) < 2:
            restored = self._new_stage_state()
            restored["lr_scale"] = float(state["lr_scale"])
            restored["total_backoffs"] = int(state["total_backoffs"])
            restored["consecutive_clipped_steps"] = int(
                state["consecutive_clipped_steps"]
            )
            restored["recent_clipping"].extend(
                bool(value) for value in state["recent_clipping"]
            )
            self.active_stage = int(legacy_stage)
            self._stage_states = {self.active_stage: restored}
            return

        restored_states: dict[int, dict[str, object]] = {}
        for stage_key, saved in state["stages"].items():
            stage = int(stage_key)
            restored = self._new_stage_state()
            restored["lr_scale"] = float(saved["lr_scale"])
            restored["total_backoffs"] = int(saved["total_backoffs"])
            restored["consecutive_clipped_steps"] = int(
                saved["consecutive_clipped_steps"]
            )
            restored["recent_clipping"].extend(
                bool(value) for value in saved["recent_clipping"]
            )
            restored["recent_gradient_norms"].extend(
                float(value) for value in saved["recent_gradient_norms"]
            )
            restored["recent_log_gradient_variance_pairs"].extend(
                (float(pair[0]), float(pair[1]))
                for pair in saved["recent_log_gradient_variance_pairs"]
            )
            restored_states[stage] = restored
        active_stage = int(state["active_stage"])
        if active_stage not in restored_states:
            raise ValueError("active optimizer-stability stage is missing")
        self.active_stage = active_stage
        self._stage_states = restored_states

    def observe(
        self,
        *,
        stage: int,
        gradient_was_clipped: bool,
        gradient_norm: float,
        estimator_variance: float | None,
        post_update_diagnostics: dict[str, object],
    ) -> dict[str, object]:
        activation = self.activate_stage(stage)
        state = self._active
        recent_clipping = state["recent_clipping"]
        recent_norms = state["recent_gradient_norms"]
        pairs = state["recent_log_gradient_variance_pairs"]
        prior_gradient_median = _median(recent_norms)
        recent_clipping.append(bool(gradient_was_clipped))
        state["consecutive_clipped_steps"] = (
            int(state["consecutive_clipped_steps"]) + 1
            if gradient_was_clipped else 0
        )
        finite_gradient_norm = float(gradient_norm)
        if math.isfinite(finite_gradient_norm) and finite_gradient_norm >= 0.0:
            recent_norms.append(finite_gradient_norm)
        if (
            estimator_variance is not None
            and math.isfinite(finite_gradient_norm)
            and finite_gradient_norm > 0.0
            and math.isfinite(float(estimator_variance))
            and float(estimator_variance) > 0.0
        ):
            pairs.append(
                (math.log(finite_gradient_norm), math.log(float(estimator_variance)))
            )
        rejuvenation_reason = str(post_update_diagnostics.get("reason", ""))
        severe_parameter_update = (
            rejuvenation_reason.startswith("severe_parameter_drift")
            or rejuvenation_reason.startswith("nonfinite_parameter_drift")
            or rejuvenation_reason.startswith("support_reset")
        )
        moderate_parameter_update = rejuvenation_reason.startswith(
            "moderate_parameter_drift"
        )
        clipping_fraction = (
            sum(recent_clipping) / len(recent_clipping)
            if recent_clipping else 0.0
        )
        persistent_clipping = bool(
            int(state["consecutive_clipped_steps"]) >= self.clipping_patience
            or (
                len(recent_clipping) == self.window
                and clipping_fraction > 0.8
            )
        )
        trigger = None
        if severe_parameter_update:
            trigger = "severe_parameter_update"
        elif moderate_parameter_update and persistent_clipping:
            trigger = "persistent_clipping_with_moderate_parameter_drift"

        previous_scale = self.lr_scale
        applied_backoff = False
        if trigger is not None and self.total_backoffs < self.max_backoffs:
            state["lr_scale"] = self.lr_scale * self.backoff_factor
            state["total_backoffs"] = self.total_backoffs + 1
            state["consecutive_clipped_steps"] = 0
            recent_clipping.clear()
            applied_backoff = True

        saturated = bool(
            self.total_backoffs >= self.max_backoffs
            and trigger is not None
            and not applied_backoff
        )
        spike_ratio = (
            None
            if prior_gradient_median is None or prior_gradient_median <= 0.0
            else finite_gradient_norm / prior_gradient_median
        )
        summaries = {
            str(stage_id): self._stage_summary(stage_id)
            for stage_id in sorted(self._stage_states)
        }
        return {
            "stage": self.active_stage,
            "stage_activation": activation,
            "gradient_was_clipped": bool(gradient_was_clipped),
            "consecutive_clipped_steps": self.consecutive_clipped_steps,
            "clipping_fraction_in_window": clipping_fraction,
            "clipping_window_length": len(recent_clipping),
            "persistent_gradient_clipping": persistent_clipping,
            "stable_clipping_only": bool(
                persistent_clipping
                and not moderate_parameter_update
                and not severe_parameter_update
            ),
            "gradient_norm_window_median_before_step": prior_gradient_median,
            "gradient_norm_ratio_to_prior_median": spike_ratio,
            "gradient_estimator_variance_log_correlation": (
                _pearson_log_correlation(pairs)
            ),
            "gradient_variance_pairs_in_window": len(pairs),
            "severe_parameter_update": bool(severe_parameter_update),
            "moderate_parameter_update": bool(moderate_parameter_update),
            "trigger": trigger,
            "backoff_applied": applied_backoff,
            "clipping_decision_window_reset": applied_backoff,
            "previous_lr_stability_scale": previous_scale,
            "lr_stability_scale": self.lr_scale,
            "total_lr_backoffs": self.total_backoffs,
            "max_lr_backoffs": self.max_backoffs,
            "optimizer_stability_saturated": saturated,
            "backoff_requires_parameter_drift": True,
            "stage_state_summaries": summaries,
        }

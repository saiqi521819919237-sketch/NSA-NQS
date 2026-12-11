from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class HamiltonianConfig:
    lx: int = 4
    ly: int = 4
    t: float = 1.0
    t_prime: float = 0.0
    U: float = 4.0
    periodic: bool = True
    twist_x: float = 0.0
    twist_y: float = 0.0
    n_up: int | None = None
    n_down: int | None = None

    def __post_init__(self):
        n = self.lx * self.ly
        object.__setattr__(self, "n_up", n // 2 if self.n_up is None else self.n_up)
        object.__setattr__(self, "n_down", n // 2 if self.n_down is None else self.n_down)
        if self.lx <= 0 or self.ly <= 0:
            raise ValueError("lattice dimensions must be positive")
        if not (0 <= self.n_up <= n and 0 <= self.n_down <= n):
            raise ValueError("n_up and n_down must lie in [0, n_sites]")

    @property
    def n_sites(self) -> int:
        return self.lx * self.ly


@dataclass(frozen=True)
class ModelConfig:
    embed_dim: int = 64
    local_layers: int = 1
    nsa_layers: int = 2
    num_heads: int = 4
    num_kv_heads: int = 1
    ffn_dim: int = 128
    rank: int = 8
    selected_blocks: int = 2
    target_blocks_per_axis: int = 4
    max_block_side: int = 4
    zero_init_residual: bool = True
    reference_seed: int = 42
    reference_degeneracy_tolerance: float = 1e-8

    def __post_init__(self):
        if self.embed_dim % self.num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        if self.num_heads % self.num_kv_heads:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        if self.rank <= 0:
            raise ValueError("rank must be positive")
        if self.reference_degeneracy_tolerance <= 0:
            raise ValueError("reference_degeneracy_tolerance must be positive")


@dataclass(frozen=True)
class SamplerConfig:
    num_chains: int = 64
    warmup_sweeps: int = 10
    proposals_per_sweep: int | None = None
    surrogate_floor_relative_log: float = -40.0
    seed: int = 42
    sweeps_between: int = 1
    max_sweeps_between: int = 8
    adaptive_sampling: bool = True
    target_probe_ess_fraction: float = 0.30
    target_probe_rhat: float = 1.05
    adaptation_decrease_patience: int = 2
    post_update_drift_tolerance: float = 0.5
    post_update_reweighting_ess_threshold: float = 0.8
    post_update_rethermalization_sweeps: int = 2
    max_post_update_rethermalization_sweeps: int = 10
    mixing_recovery_enabled: bool = True
    mixing_recovery_window_sweeps: int = 64
    mixing_recovery_max_sweeps: int = 128
    mixing_recovery_check_interval_sweeps: int = 16
    mixing_recovery_patience: int = 3
    parallel_tempering_recovery: bool = True
    parallel_tempering_betas: tuple[float, ...] = (1.0, 0.75, 0.5, 0.25)
    parallel_tempering_swap_interval_sweeps: int = 1
    connected_move_cache_size: int = 256
    deduplicate_proposals: bool = True
    proposal_hop_weight: float = 1.0
    proposal_spin_exchange_weight: float = 0.0
    proposal_pair_weight: float = 0.0
    proposal_translation_weight: float = 0.0
    diverse_initialization: bool = True

    def __post_init__(self):
        if self.num_chains <= 0:
            raise ValueError("num_chains must be positive")
        if self.warmup_sweeps < 0:
            raise ValueError("warmup_sweeps must be nonnegative")
        if self.proposals_per_sweep is not None and self.proposals_per_sweep <= 0:
            raise ValueError("proposals_per_sweep must be positive when provided")
        if not (1 <= self.sweeps_between <= self.max_sweeps_between):
            raise ValueError("sweeps_between must lie in [1, max_sweeps_between]")
        if not (0 < self.target_probe_ess_fraction <= 1):
            raise ValueError("target_probe_ess_fraction must lie in (0, 1]")
        if self.target_probe_rhat < 1:
            raise ValueError("target_probe_rhat must be at least 1")
        if self.adaptation_decrease_patience <= 0:
            raise ValueError("adaptation_decrease_patience must be positive")
        if self.post_update_drift_tolerance <= 0:
            raise ValueError("post_update_drift_tolerance must be positive")
        if not (0 < self.post_update_reweighting_ess_threshold <= 1):
            raise ValueError(
                "post_update_reweighting_ess_threshold must lie in (0, 1]"
            )
        if not (
            1
            <= self.post_update_rethermalization_sweeps
            <= self.max_post_update_rethermalization_sweeps
        ):
            raise ValueError(
                "post-update rethermalization sweeps must satisfy 1 <= initial <= max"
            )
        if self.mixing_recovery_window_sweeps < 8:
            raise ValueError("mixing recovery requires at least eight retained sweeps")
        if self.mixing_recovery_max_sweeps < self.mixing_recovery_window_sweeps:
            raise ValueError(
                "mixing recovery maximum must cover the retained diagnostic window"
            )
        if self.mixing_recovery_check_interval_sweeps <= 0:
            raise ValueError("mixing recovery check interval must be positive")
        if self.mixing_recovery_patience <= 0:
            raise ValueError("mixing recovery patience must be positive")
        betas = tuple(float(beta) for beta in self.parallel_tempering_betas)
        if len(betas) < 2:
            raise ValueError("parallel tempering requires at least two beta values")
        if betas[0] != 1.0 or any(
            not math.isfinite(beta) or not 0.0 < beta <= 1.0 for beta in betas
        ):
            raise ValueError(
                "parallel-tempering betas must start at 1 and lie in (0, 1]"
            )
        if any(left <= right for left, right in zip(betas, betas[1:])):
            raise ValueError("parallel-tempering betas must be strictly decreasing")
        if self.parallel_tempering_swap_interval_sweeps <= 0:
            raise ValueError("parallel-tempering swap interval must be positive")
        if self.connected_move_cache_size < 0:
            raise ValueError("connected_move_cache_size must be nonnegative")
        proposal_weights = (
            self.proposal_hop_weight,
            self.proposal_spin_exchange_weight,
            self.proposal_pair_weight,
            self.proposal_translation_weight,
        )
        if any(weight < 0 for weight in proposal_weights) or sum(proposal_weights) <= 0:
            raise ValueError(
                "proposal weights must be nonnegative with a positive total"
            )


@dataclass(frozen=True)
class TrainingConfig:
    steps: int = 200
    max_steps: int | None = None
    stage3_min_steps: int = 200
    batch_size: int = 64
    learning_rate_local: float = 2e-4
    learning_rate_nsa: float = 1e-4
    learning_rate_reference: float = 5e-5
    stage3_lr_scale: float = 0.25
    grad_clip: float = 1.0
    lr_backoff_factor: float = 0.5
    lr_backoff_patience: int = 10
    max_lr_backoffs: int = 4
    optimizer_stability_window: int = 20
    residual_samples: int = 32
    adaptive_residual_samples: bool = True
    residual_samples_min: int = 8
    residual_samples_max: int = 128
    residual_noise_fraction: float = 0.25
    residual_noise_absolute_tolerance: float = 2e-3
    residual_adaptation_min_audits: int = 10
    residual_adaptation_window: int = 32
    residual_adaptation_decrease_patience: int = 3
    residual_exact_threshold_fraction: float = 0.5
    exact_local_energy: bool = False
    audit_full_probability: float = 0.01
    require_stochastic_gradient_audit: bool = True
    gradient_audit_interval_steps: int = 20
    gradient_audit_max_age_steps: int = 20
    gradient_audit_replicas: int = 8
    gradient_audit_batch_size: int = 16
    gradient_audit_min_cosine: float = 0.95
    gradient_audit_max_relative_mean_error: float = 0.10
    gradient_audit_max_relative_replica_noise: float = 0.50
    gradient_audit_min_exact_norm: float = 1e-12
    physical_variance_audit_every: int = 10
    physical_variance_max_age_steps: int = 20
    stage_gate_window: int = 20
    stage_gate_sigma: float = 3.0
    min_stage_gate_audits: int = 10
    audit_absolute_tolerance: float = 2e-3
    stage1_stability_sigma: float = 2.0
    stage1_max_variance_per_site: float = 1.0
    stage2_no_regression_sigma: float = 2.0
    min_chain_acceptance: float = 0.05
    max_chain_acceptance: float = 0.95
    max_mcmc_diagnostic_age_steps: int = 20
    stage2_exact_steps: int = 10
    max_expensive_stage_call_rate: float = 0.7
    min_route_entropy: float = 0.05
    min_selected_block_coverage: float = 0.25
    require_stage3_gate: bool = True
    require_stage2_gate: bool = True
    mcmc_diagnostic_sweeps: int = 4
    mcmc_diagnostic_every: int = 20
    mcmc_diagnostic_min_draws: int = 32
    log_every: int = 10
    output_dir: str = "results_sampler_aware"
    deduplicate_training_configs: bool = True
    batch_local_energy_candidates: bool = True
    target_reference_energy: float | None = None
    t_star_energy_tolerance_per_site: float | None = None
    t_star_max_physical_variance_per_site: float | None = None
    t_star_sustained_steps: int = 20
    numerical_event_capacity: int = 256

    @property
    def resolved_max_steps(self) -> int:
        """Latest completed step at which Stage 2 may still pass its gate."""

        return self.steps if self.max_steps is None else self.max_steps

    @property
    def absolute_max_steps(self) -> int:
        """Finite loop ceiling including a complete late Stage-3 budget.

        ``max_steps`` remains the Stage-2 gate deadline.  If the gate passes on
        that final eligible step, the loop may continue only long enough to
        execute ``stage3_min_steps`` Stage-3 updates.  Runs that never reach
        Stage 3 still stop at ``resolved_max_steps``.
        """

        return self.resolved_max_steps + self.stage3_min_steps

    def __post_init__(self):
        if self.steps <= 0 or self.batch_size < 2:
            raise ValueError("steps must be positive and batch_size must be at least two")
        if self.resolved_max_steps < self.steps:
            raise ValueError("max_steps cannot be smaller than nominal steps")
        if self.stage3_min_steps <= 0:
            raise ValueError("stage3_min_steps must be positive")
        if self.residual_samples <= 0:
            raise ValueError("residual_samples must be positive")
        if not (
            1 <= self.residual_samples_min
            <= self.residual_samples
            <= self.residual_samples_max
        ):
            raise ValueError(
                "residual sample bounds require 1 <= min <= initial <= max"
            )
        if not 0 < self.residual_noise_fraction <= 1:
            raise ValueError("residual_noise_fraction must lie in (0, 1]")
        if self.residual_noise_absolute_tolerance < 0:
            raise ValueError("residual noise absolute tolerance must be nonnegative")
        if (
            self.residual_adaptation_min_audits < 2
            or self.residual_adaptation_window
            < self.residual_adaptation_min_audits
        ):
            raise ValueError(
                "residual adaptation window must contain at least two required audits"
            )
        if self.residual_adaptation_decrease_patience <= 0:
            raise ValueError("residual adaptation decrease patience must be positive")
        if not 0 < self.residual_exact_threshold_fraction <= 1:
            raise ValueError("residual exact threshold fraction must lie in (0, 1]")
        if not (0 <= self.audit_full_probability <= 1):
            raise ValueError("audit_full_probability must lie in [0, 1]")
        if self.gradient_audit_interval_steps <= 0:
            raise ValueError("gradient audit interval must be positive")
        if self.gradient_audit_max_age_steps < self.gradient_audit_interval_steps:
            raise ValueError(
                "gradient audit maximum age cannot be shorter than its interval"
            )
        if self.gradient_audit_replicas < 2 or self.gradient_audit_batch_size < 2:
            raise ValueError("gradient audit requires at least two replicas and samples")
        if not 0 <= self.gradient_audit_min_cosine <= 1:
            raise ValueError("gradient audit cosine must lie in [0, 1]")
        if min(
            self.gradient_audit_max_relative_mean_error,
            self.gradient_audit_max_relative_replica_noise,
            self.gradient_audit_min_exact_norm,
        ) < 0:
            raise ValueError("gradient audit error/noise tolerances must be nonnegative")
        if self.physical_variance_audit_every <= 0:
            raise ValueError("physical variance audit interval must be positive")
        if self.physical_variance_max_age_steps < self.physical_variance_audit_every:
            raise ValueError(
                "physical variance maximum age cannot be shorter than its interval"
            )
        if min(
            self.learning_rate_local,
            self.learning_rate_nsa,
            self.learning_rate_reference,
        ) <= 0:
            raise ValueError("all learning rates must be positive")
        if not (0 < self.stage3_lr_scale <= 1):
            raise ValueError("stage3_lr_scale must lie in (0, 1]")
        if self.grad_clip <= 0:
            raise ValueError("grad_clip must be positive")
        if not (0 < self.lr_backoff_factor < 1):
            raise ValueError("lr_backoff_factor must lie in (0, 1)")
        if self.lr_backoff_patience <= 0 or self.max_lr_backoffs < 0:
            raise ValueError("LR backoff patience must be positive and maximum nonnegative")
        if self.optimizer_stability_window <= 0:
            raise ValueError("optimizer_stability_window must be positive")
        if self.stage_gate_window < 4 or self.stage_gate_sigma <= 0:
            raise ValueError("stage gate window must be >= 4 and sigma must be positive")
        if self.min_stage_gate_audits < 2 or self.audit_absolute_tolerance < 0:
            raise ValueError("audit gate requires at least two audits and nonnegative tolerance")
        if self.stage1_stability_sigma <= 0:
            raise ValueError("stage1_stability_sigma must be positive")
        if self.stage1_max_variance_per_site <= 0:
            raise ValueError("stage1_max_variance_per_site must be positive")
        if self.stage2_no_regression_sigma <= 0:
            raise ValueError("stage2_no_regression_sigma must be positive")
        if not (0 <= self.min_chain_acceptance < self.max_chain_acceptance <= 1):
            raise ValueError("chain acceptance bounds must satisfy 0 <= min < max <= 1")
        if self.max_mcmc_diagnostic_age_steps <= 0:
            raise ValueError("max_mcmc_diagnostic_age_steps must be positive")
        if self.stage2_exact_steps <= 0:
            raise ValueError("stage2_exact_steps must be positive")
        if not (0 <= self.max_expensive_stage_call_rate <= 1):
            raise ValueError("max expensive-stage call rate must lie in [0, 1]")
        if not (0 <= self.min_route_entropy <= 1):
            raise ValueError("min route entropy must lie in [0, 1]")
        if not (0 <= self.min_selected_block_coverage <= 1):
            raise ValueError("minimum selected-block coverage must lie in [0, 1]")
        if self.mcmc_diagnostic_sweeps < 0:
            raise ValueError("MCMC diagnostic sweeps must be nonnegative")
        if self.mcmc_diagnostic_every <= 0:
            raise ValueError("MCMC diagnostic interval must be positive")
        if self.mcmc_diagnostic_min_draws < 8:
            raise ValueError("MCMC diagnostics require at least eight draws per chain")
        if self.target_reference_energy is not None:
            if not isinstance(self.target_reference_energy, (float, int)) or not math.isfinite(
                float(self.target_reference_energy)
            ):
                raise ValueError("target reference energy must be finite and numeric")
        for name in (
            "t_star_energy_tolerance_per_site",
            "t_star_max_physical_variance_per_site",
        ):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be positive when configured")
        if (
            self.t_star_energy_tolerance_per_site is None
        ) != (
            self.t_star_max_physical_variance_per_site is None
        ):
            raise ValueError(
                "T-star energy and physical-variance thresholds must be configured together"
            )
        if self.t_star_sustained_steps <= 0:
            raise ValueError("T-star sustained steps must be positive")
        if self.numerical_event_capacity <= 0:
            raise ValueError("numerical event capacity must be positive")

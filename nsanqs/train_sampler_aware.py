from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import random
import signal
import time

import numpy as np
import torch

from nsanqs.release import (
    CHECKPOINT_SCHEMA_VERSION,
    RELEASE_ID,
    release_contract,
)
from nsanqs.paired_evidence import (
    load_json_object_with_sha256,
    rebuild_paired_nsa_evidence,
    validate_stage2_evidence_for_resume,
)

from nsanqs.sampler_aware.adaptation import AdaptiveResidualController
from nsanqs.sampler_aware.checkpointing import (
    decode_numpy_rng_state,
    encode_numpy_rng_state,
    load_sampler_checkpoint_with_sha256,
)
from nsanqs.sampler_aware.config import (
    HamiltonianConfig, ModelConfig, SamplerConfig, TrainingConfig,
)
from nsanqs.sampler_aware.distributed import (
    DistributedContext,
    all_gather_equal_tensor,
    any_rank_failed,
    assert_module_state_consistent,
    broadcast_module_state,
    derive_rank_seed,
    distributed_vmc_local_sum_loss,
    global_complex_mean,
    synchronize_gradients,
)
from nsanqs.sampler_aware.distributed_checkpoint import (
    load_rank_complete_checkpoint,
    save_rank_complete_checkpoint,
)
from nsanqs.sampler_aware.distributed_control import (
    run_global_diagnostic_control_step,
)
from nsanqs.sampler_aware.distributed_recovery import (
    run_distributed_sampler_mixing_recovery,
)
from nsanqs.sampler_aware.distributed_stage_control import (
    global_audit_gate_view,
    global_audit_snapshot,
    global_sampler_gate_view,
    run_rank0_decision,
)
from nsanqs.sampler_aware.distributed_training_evidence import (
    global_post_update_diagnostics,
    global_recent_audit_report,
    global_sampler_diagnostics,
    global_sum_mapping,
    globalize_chain_batch,
    globalize_paired_values,
    run_coordinated_rank_local,
    run_rank0_action,
    run_rank0_stateful_controller,
    synchronized_termination_signal,
)
from nsanqs.sampler_aware.exact_diagonalization import (
    exact_ground_state_summary,
    model_variational_summary,
    sector_dimension,
    solve_sector_exact,
)
from nsanqs.sampler_aware.local_energy import ControlVariateLocalEnergy
from nsanqs.sampler_aware.json_utils import strict_json_dumps, write_strict_json
from nsanqs.sampler_aware.model import SamplerAwareNSANQS
from nsanqs.sampler_aware.optimization import (
    OptimizerStabilityController,
    energy_batch_diagnostics,
    optimizer_gradient_group_diagnostics,
    optimizer_parameter_update_diagnostics,
    snapshot_optimizer_parameter_groups,
    vmc_gradient_vector,
    vmc_surrogate_loss,
)
from nsanqs.sampler_aware.physics import random_sector_configs
from nsanqs.sampler_aware.provenance import (
    build_provenance, source_tree_hash, validate_preflight_report,
)
from nsanqs.sampler_aware.profiling import StepCostLedger
from nsanqs.sampler_aware.qualification import (
    NumericalEventLedger,
    StochasticGradientAuditController,
    compute_time_to_target,
    double_replica_variance,
    summarize_gradient_audit,
)
from nsanqs.sampler_aware.sampler import DelayedAcceptanceSampler


def parse_args():
    parser = argparse.ArgumentParser(description="Sampler-aware Geo-NSA NQS VMC")
    parser.add_argument("--lx", type=int, default=4)
    parser.add_argument("--ly", type=int, default=4)
    parser.add_argument("--U", type=float, default=4.0)
    parser.add_argument("--t", type=float, default=1.0)
    parser.add_argument("--t-prime", type=float, default=0.0)
    parser.add_argument("--open-boundary", action="store_true")
    parser.add_argument("--twist-x", type=float, default=0.0)
    parser.add_argument("--twist-y", type=float, default=0.0)
    parser.add_argument("--n-up", type=int, default=None)
    parser.add_argument("--n-down", type=int, default=None)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help=(
            "latest Stage-2 gate step; a gate passing at this deadline receives "
            "a separate complete stage3-min-steps budget"
        ),
    )
    parser.add_argument("--stage3-min-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--chains", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--sweeps-between", type=int, default=1)
    parser.add_argument("--max-sweeps-between", type=int, default=8)
    parser.add_argument("--disable-adaptive-sampling", action="store_true")
    parser.add_argument("--target-probe-ess-fraction", type=float, default=0.30)
    parser.add_argument("--target-probe-rhat", type=float, default=1.05)
    parser.add_argument("--adaptation-decrease-patience", type=int, default=2)
    parser.add_argument("--post-update-drift-tolerance", type=float, default=0.5)
    parser.add_argument(
        "--post-update-reweighting-ess-threshold", type=float, default=0.8
    )
    parser.add_argument("--post-update-rethermalization-sweeps", type=int, default=2)
    parser.add_argument(
        "--max-post-update-rethermalization-sweeps", type=int, default=10
    )
    parser.add_argument("--disable-mixing-recovery", action="store_true")
    parser.add_argument("--mixing-recovery-window-sweeps", type=int, default=64)
    parser.add_argument("--mixing-recovery-max-sweeps", type=int, default=128)
    parser.add_argument(
        "--mixing-recovery-check-interval-sweeps", type=int, default=16
    )
    parser.add_argument("--mixing-recovery-patience", type=int, default=3)
    parser.add_argument(
        "--disable-parallel-tempering-recovery", action="store_true"
    )
    parser.add_argument(
        "--parallel-tempering-betas", default="1.0,0.75,0.5,0.25"
    )
    parser.add_argument(
        "--parallel-tempering-swap-interval-sweeps", type=int, default=1
    )
    parser.add_argument("--connected-move-cache-size", type=int, default=256)
    parser.add_argument("--disable-proposal-deduplication", action="store_true")
    parser.add_argument("--proposal-hop-weight", type=float, default=0.75)
    parser.add_argument("--proposal-spin-exchange-weight", type=float, default=0.15)
    parser.add_argument("--proposal-pair-weight", type=float, default=0.05)
    parser.add_argument("--proposal-translation-weight", type=float, default=0.05)
    parser.add_argument("--disable-diverse-initialization", action="store_true")
    parser.add_argument(
        "--disable-training-config-deduplication", action="store_true"
    )
    parser.add_argument("--disable-batched-local-energy", action="store_true")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--embed-dim", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--nsa-layers", type=int, default=2)
    parser.add_argument("--selected-blocks", type=int, default=2)
    parser.add_argument("--reference-seed", type=int, default=None)
    parser.add_argument("--residual-samples", type=int, default=32)
    parser.add_argument("--disable-adaptive-residual-samples", action="store_true")
    parser.add_argument("--residual-samples-min", type=int, default=8)
    parser.add_argument("--residual-samples-max", type=int, default=128)
    parser.add_argument("--residual-noise-fraction", type=float, default=0.25)
    parser.add_argument("--residual-noise-absolute-tolerance", type=float, default=2e-3)
    parser.add_argument("--residual-adaptation-min-audits", type=int, default=10)
    parser.add_argument("--residual-adaptation-window", type=int, default=32)
    parser.add_argument("--residual-adaptation-decrease-patience", type=int, default=3)
    parser.add_argument("--residual-exact-threshold-fraction", type=float, default=0.5)
    parser.add_argument("--exact-local-energy", action="store_true")
    parser.add_argument("--audit-full-probability", type=float, default=0.01)
    parser.add_argument("--disable-stochastic-gradient-audit", action="store_true")
    parser.add_argument("--gradient-audit-interval-steps", type=int, default=20)
    parser.add_argument("--gradient-audit-max-age-steps", type=int, default=20)
    parser.add_argument("--gradient-audit-replicas", type=int, default=8)
    parser.add_argument("--gradient-audit-batch-size", type=int, default=16)
    parser.add_argument("--gradient-audit-min-cosine", type=float, default=0.95)
    parser.add_argument(
        "--gradient-audit-max-relative-mean-error", type=float, default=0.10
    )
    parser.add_argument(
        "--gradient-audit-max-relative-replica-noise", type=float, default=0.50
    )
    parser.add_argument("--gradient-audit-min-exact-norm", type=float, default=1e-12)
    parser.add_argument("--physical-variance-audit-every", type=int, default=10)
    parser.add_argument("--physical-variance-max-age-steps", type=int, default=20)
    parser.add_argument("--lr-local", type=float, default=2e-4)
    parser.add_argument("--lr-nsa", type=float, default=1e-4)
    parser.add_argument("--lr-reference", type=float, default=5e-5)
    parser.add_argument("--stage3-lr-scale", type=float, default=0.25)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--lr-backoff-factor", type=float, default=0.5)
    parser.add_argument("--lr-backoff-patience", type=int, default=10)
    parser.add_argument("--max-lr-backoffs", type=int, default=4)
    parser.add_argument("--optimizer-stability-window", type=int, default=20)
    parser.add_argument("--stage1-fraction", type=float, default=0.25)
    parser.add_argument("--stage-gate-window", type=int, default=20)
    parser.add_argument("--stage-gate-sigma", type=float, default=3.0)
    parser.add_argument("--min-stage-gate-audits", type=int, default=10)
    parser.add_argument("--stage1-stability-sigma", type=float, default=2.0)
    parser.add_argument("--stage1-max-variance-per-site", type=float, default=1.0)
    parser.add_argument("--stage2-no-regression-sigma", type=float, default=2.0)
    parser.add_argument("--min-chain-acceptance", type=float, default=0.05)
    parser.add_argument("--max-chain-acceptance", type=float, default=0.95)
    parser.add_argument("--max-mcmc-diagnostic-age-steps", type=int, default=20)
    parser.add_argument("--stage2-exact-steps", type=int, default=10)
    parser.add_argument("--max-expensive-stage-call-rate", type=float, default=0.7)
    parser.add_argument("--min-route-entropy", type=float, default=0.05)
    parser.add_argument("--min-selected-block-coverage", type=float, default=0.25)
    parser.add_argument("--mcmc-diagnostic-sweeps", type=int, default=4)
    parser.add_argument("--mcmc-diagnostic-every", type=int, default=20)
    parser.add_argument("--mcmc-diagnostic-min-draws", type=int, default=32)
    parser.add_argument("--allow-ungated-stage3", action="store_true")
    parser.add_argument("--allow-ungated-stage2", action="store_true")
    parser.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--output-dir", default="results_sampler_aware")
    parser.add_argument("--resume", default=None)
    parser.add_argument(
        "--resume-sha256",
        default=None,
        help=(
            "expected SHA-256 of --resume; mandatory for multi-rank resume "
            "and optional additional verification for one-process resume"
        ),
    )
    parser.add_argument(
        "--stage2-paired-evidence",
        default=None,
        help=(
            "resume-only fail-closed evidence certificate that may satisfy "
            "the sole Stage-2 improvement blocker for the exact checkpoint"
        ),
    )
    parser.add_argument(
        "--stage2-full-report",
        default=None,
        help=(
            "the immutable full-NSA frozen report used to recompute the "
            "Stage-2 evidence certificate"
        ),
    )
    parser.add_argument(
        "--stage2-ablated-report",
        default=None,
        help=(
            "the immutable NSA-residual-ablated frozen report used to "
            "recompute the Stage-2 evidence certificate"
        ),
    )
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--preflight-report", default=None)
    parser.add_argument("--allow-unverified-run", action="store_true")
    parser.add_argument("--allow-code-hash-mismatch", action="store_true")
    parser.add_argument("--target-reference-energy", type=float, default=None)
    parser.add_argument(
        "--t-star-energy-tolerance-per-site", type=float, default=None
    )
    parser.add_argument(
        "--t-star-max-physical-variance-per-site", type=float, default=None
    )
    parser.add_argument("--t-star-sustained-steps", type=int, default=20)
    parser.add_argument("--numerical-event-capacity", type=int, default=256)
    parser.add_argument(
        "--distributed-timeout-seconds",
        type=int,
        default=1800,
        help=(
            "torchrun process-group timeout; ignored by ordinary one-process "
            "execution"
        ),
    )
    parser.add_argument(
        "--local-rank",
        "--local_rank",
        dest="launcher_local_rank",
        type=int,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def prepare_output_directory(path: Path, resume_path: str | None) -> None:
    """Prevent accidental destruction of an existing run directory."""

    if path.exists() and any(path.iterdir()):
        same_resume_directory = (
            resume_path is not None
            and Path(resume_path).resolve().parent == path.resolve()
        )
        if not same_resume_directory:
            raise FileExistsError(
                f"output directory is not empty: {path.resolve()}; choose a new directory "
                "or resume its own checkpoint"
            )
    path.mkdir(parents=True, exist_ok=True)


def build_run_status(
    *,
    completed_steps: int,
    target_steps: int,
    current_stage: int,
    training_cfg: TrainingConfig,
    latest_stage1_gate: dict[str, object] | None,
    latest_stage2_gate: dict[str, object] | None,
    history: list[dict[str, object]],
    preflight_verified: bool,
    interrupted_signal: int | None = None,
    final_sampler_health: dict[str, object] | None = None,
    final_sampling_adaptation: dict[str, object] | None = None,
    gradient_audit_state: dict[str, object] | None = None,
    final_fixed_target_energy: dict[str, object] | None = None,
    final_physical_variance: dict[str, object] | None = None,
    time_to_target: dict[str, object] | None = None,
    numerical_event_summary: dict[str, object] | None = None,
) -> dict[str, object]:
    reasons = []
    if interrupted_signal is not None:
        reasons.append(f"interrupted_by_signal_{interrupted_signal}")
    if completed_steps < target_steps:
        reasons.append("target_steps_not_completed")
    if not preflight_verified:
        reasons.append("production_preflight_not_verified")
    if not training_cfg.require_stage2_gate or not training_cfg.require_stage3_gate:
        reasons.append("production_stage_gates_disabled")
    if current_stage < 3:
        reasons.append("stage3_not_reached")
    stage3_completed_steps = sum(
        1 for row in history if int(row.get("stage", -1)) == 3
    )
    if stage3_completed_steps < training_cfg.stage3_min_steps:
        reasons.append("stage3_min_steps_not_completed")
    if latest_stage1_gate is None or not bool(latest_stage1_gate.get("passed")):
        reasons.append("stage1_gate_not_passed")
    if latest_stage2_gate is None or not bool(latest_stage2_gate.get("passed")):
        reasons.append("stage2_gate_not_passed")
    if final_sampler_health is None:
        reasons.append("final_fixed_target_sampler_health_not_verified")
    elif not bool(final_sampler_health.get("sampler_health_ok", False)):
        reasons.append("final_fixed_target_sampler_health_failed")
    if final_sampling_adaptation is not None and bool(
        final_sampling_adaptation.get("saturated_unresolved", False)
    ):
        reasons.append("final_adaptive_sampling_saturated_unresolved")
    authorized_gradient_rows = [
        row
        for row in history
        if bool(row.get("stochastic_gradient_authorized", False))
    ]
    stochastic_gradients_used = bool(authorized_gradient_rows)
    invalid_gradient_evidence_steps = []
    for row in authorized_gradient_rows:
        controller_state = row.get("gradient_audit_controller")
        report = (
            controller_state.get("last_report")
            if isinstance(controller_state, dict) else None
        )
        audit_step = (
            controller_state.get("last_audit_step")
            if isinstance(controller_state, dict) else None
        )
        max_age = (
            controller_state.get("max_age_steps")
            if isinstance(controller_state, dict) else None
        )
        row_step = row.get("step")
        evidence_ok = bool(
            isinstance(controller_state, dict)
            and controller_state.get("required") is True
            and isinstance(report, dict)
            and report.get("passed") is True
            and report.get("stage") == row.get("stage")
            and report.get("residual_samples") == row.get("residual_samples")
            and isinstance(audit_step, int)
            and isinstance(max_age, int)
            and isinstance(row_step, int)
            and 0 <= row_step - audit_step <= max_age
        )
        if not evidence_ok:
            invalid_gradient_evidence_steps.append(row_step)
    stochastic_gradient_evidence = {
        "stochastic_gradient_steps": len(authorized_gradient_rows),
        "all_authorized_steps_audited": not invalid_gradient_evidence_steps,
        "invalid_evidence_steps": invalid_gradient_evidence_steps,
    }
    if stochastic_gradients_used:
        if not training_cfg.require_stochastic_gradient_audit:
            reasons.append("stochastic_gradient_audit_disabled")
        elif invalid_gradient_evidence_steps:
            reasons.append("stochastic_gradient_audit_failed_or_missing")
    if final_physical_variance is None:
        reasons.append("final_physical_variance_not_measured")
    elif not bool(
        final_physical_variance.get("physical_variance_available", False)
    ):
        reasons.append("final_physical_variance_unavailable")
    if final_fixed_target_energy is None:
        reasons.append("final_fixed_target_energy_not_measured")
    else:
        final_energy_value = final_fixed_target_energy.get("energy")
        final_energy_standard_error = final_fixed_target_energy.get(
            "energy_standard_error"
        )
        if not isinstance(final_energy_value, (float, int)) or not math.isfinite(
            float(final_energy_value)
        ):
            reasons.append("final_fixed_target_energy_nonfinite")
        if (
            not isinstance(final_energy_standard_error, (float, int))
            or not math.isfinite(float(final_energy_standard_error))
            or float(final_energy_standard_error) < 0.0
        ):
            reasons.append("final_fixed_target_energy_uncertainty_unavailable")
    t_star_requested = bool(
        training_cfg.t_star_energy_tolerance_per_site is not None
        or training_cfg.t_star_max_physical_variance_per_site is not None
    )
    if t_star_requested:
        if time_to_target is None or not bool(time_to_target.get("available", False)):
            reasons.append("time_to_target_evidence_unavailable")
        elif not bool(time_to_target.get("reached", False)):
            reasons.append("time_to_target_not_reached")
    if history:
        last = history[-1]
        optimizer = last.get("optimizer_stability", {})
        if bool(optimizer.get("optimizer_stability_saturated", False)):
            reasons.append("optimizer_stability_saturated")
        if not bool(last.get("batch_energy_finite", False)):
            reasons.append("nonfinite_final_energy_batch")
        residual_adaptation = last.get("residual_adaptation", {})
        if bool(residual_adaptation.get("saturated_unresolved", False)):
            reasons.append("residual_sampling_saturated_unresolved")
    else:
        reasons.append("empty_training_history")
    optimization_qualified = not reasons
    production_blocking_reasons = (
        ["formal_frozen_evaluation_pending"]
        if optimization_qualified
        else ["training_optimization_unqualified", *reasons]
    )
    return {
        "release": release_contract(),
        "status": (
            "completed_optimization_qualified" if optimization_qualified
            else "interrupted" if interrupted_signal is not None
            else "completed_unqualified"
        ),
        "optimization_qualified": optimization_qualified,
        "production_qualified": False,
        "formal_frozen_evaluation_required": True,
        "production_blocking_reasons": production_blocking_reasons,
        "completed_steps": int(completed_steps),
        "target_steps": int(target_steps),
        "max_steps": int(training_cfg.resolved_max_steps),
        "stage2_gate_deadline_steps": int(training_cfg.resolved_max_steps),
        "absolute_max_steps": int(training_cfg.absolute_max_steps),
        "final_stage": int(current_stage),
        "stage3_completed_steps": int(stage3_completed_steps),
        "stage3_min_steps": int(training_cfg.stage3_min_steps),
        "stochastic_gradients_used": bool(stochastic_gradients_used),
        "stochastic_gradient_evidence": stochastic_gradient_evidence,
        "blocking_reasons": reasons,
        "preflight_verified": bool(preflight_verified),
        "final_sampler_health": final_sampler_health,
        "final_sampling_adaptation": final_sampling_adaptation,
        "gradient_audit": gradient_audit_state,
        "final_fixed_target_energy": final_fixed_target_energy,
        "final_physical_variance": final_physical_variance,
        "time_to_target": time_to_target,
        "numerical_events": numerical_event_summary,
    }


def configure_runtime(args):
    threads = max(1, args.threads)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(min(4, threads))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if args.device == "auto":
        device = torch.device(
            f"cuda:{local_rank}"
            if torch.cuda.is_available() and world_size > 1
            else "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(args.device)
        if (
            world_size > 1
            and device.type == "cuda"
            and device.index is None
        ):
            device = torch.device("cuda", local_rank)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    return device


def runtime_devices_match(
    configured: torch.device,
    distributed: torch.device,
) -> bool:
    """Treat an unindexed one-process CUDA device as the selected CUDA rank."""

    if configured.type != distributed.type:
        return False
    if configured.type != "cuda":
        return configured == distributed
    return (
        configured.index is None
        or distributed.index is None
        or configured.index == distributed.index
    )


def set_stage(model, stage: int):
    local_trainable = stage != 2
    nsa_trainable = stage != 1
    for parameter in model.local.parameters():
        parameter.requires_grad_(local_trainable)
    for parameter in model.nsa.parameters():
        parameter.requires_grad_(nsa_trainable)
    model.v_up.requires_grad_(nsa_trainable)
    model.v_down.requires_grad_(nsa_trainable)


def set_learning_rates(
    optimizer,
    training_cfg: TrainingConfig,
    stage: int,
    stability_scale: float = 1.0,
):
    base_rates = {
        "local": training_cfg.learning_rate_local,
        "nsa": training_cfg.learning_rate_nsa,
        "reference": training_cfg.learning_rate_reference,
    }
    stage_scale = training_cfg.stage3_lr_scale if stage == 3 else 1.0
    for group in optimizer.param_groups:
        group["lr"] = base_rates[group["name"]] * stage_scale * stability_scale


def _make_audit_local_energy_estimator(
    model,
    sampler,
    training_cfg: TrainingConfig,
    *,
    residual_samples: int,
    exact: bool,
    seed: int,
):
    return ControlVariateLocalEnergy(
        model,
        residual_samples=residual_samples,
        exact=exact,
        seed=seed,
        audit_full_probability=0.0,
        move_cache=sampler.move_cache,
        batch_candidates=training_cfg.batch_local_energy_candidates,
    )


def audit_stochastic_local_energy_gradient(
    model,
    sampler,
    configs: torch.Tensor,
    training_cfg: TrainingConfig,
    *,
    residual_samples: int,
    seed: int,
    cost_ledger: StepCostLedger | None = None,
) -> dict[str, object]:
    """Compare exact and independent stochastic VMC gradients on one batch."""

    audit_count = min(training_cfg.gradient_audit_batch_size, len(configs))
    if audit_count < 2:
        raise ValueError("gradient audit requires at least two configurations")
    audit_configs = configs[:audit_count]
    exact_estimator = _make_audit_local_energy_estimator(
        model,
        sampler,
        training_cfg,
        residual_samples=residual_samples,
        exact=True,
        seed=seed,
    )
    stochastic_estimators = [
        _make_audit_local_energy_estimator(
            model,
            sampler,
            training_cfg,
            residual_samples=residual_samples,
            exact=False,
            seed=seed + 104729 * (replica + 1),
        )
        for replica in range(training_cfg.gradient_audit_replicas)
    ]
    context = (
        cost_ledger.measure("stochastic_gradient_audit")
        if cost_ledger is not None else nullcontext()
    )
    with context:
        exact_energy = exact_estimator.estimate(audit_configs)
        stochastic_energies = [
            estimator.estimate(audit_configs)
            for estimator in stochastic_estimators
        ]
        log_psi = model.log_psi_full(audit_configs)
        parameters = tuple(
            parameter for parameter in model.parameters() if parameter.requires_grad
        )
        energies = [exact_energy, *stochastic_energies]
        gradients = [
            vmc_gradient_vector(
                energy,
                log_psi,
                parameters,
                retain_graph=index + 1 < len(energies),
            )
            for index, energy in enumerate(energies)
        ]
    report = summarize_gradient_audit(
        gradients[0],
        torch.stack(gradients[1:]),
        min_cosine=training_cfg.gradient_audit_min_cosine,
        max_relative_mean_error=(
            training_cfg.gradient_audit_max_relative_mean_error
        ),
        max_relative_replica_noise=(
            training_cfg.gradient_audit_max_relative_replica_noise
        ),
        min_exact_norm=training_cfg.gradient_audit_min_exact_norm,
    )
    fallback_count = sum(
        estimator.num_exact_fallbacks for estimator in stochastic_estimators
    )
    report.update({
        "audit_configuration_count": audit_count,
        "residual_samples": int(residual_samples),
        "stochastic_exact_fallbacks": int(fallback_count),
        "stochastic_exact_fallback_fraction": (
            fallback_count
            / (audit_count * training_cfg.gradient_audit_replicas)
        ),
        "exact_connected_ratio_evals": exact_estimator.num_full_ratios,
        "stochastic_connected_ratio_evals": sum(
            estimator.num_full_ratios for estimator in stochastic_estimators
        ),
    })
    return report


def exact_physical_variance(local_energy: torch.Tensor) -> dict[str, object]:
    if local_energy.ndim != 1 or len(local_energy) < 2:
        raise ValueError("physical variance requires at least two local energies")
    finite = torch.isfinite(local_energy.real) & torch.isfinite(local_energy.imag)
    if not bool(torch.all(finite)):
        return {
            "sample_count": int(len(local_energy)),
            "finite": False,
            "physical_variance_raw": None,
            "physical_variance_estimate": None,
            "physical_variance_available": False,
            "inner_variance_estimate": None,
        }
    values = local_energy.to(torch.complex128)
    centered = values - values.mean()
    variance = float(torch.sum(torch.abs(centered) ** 2) / (len(values) - 1))
    return {
        "sample_count": int(len(values)),
        "finite": True,
        "physical_variance_raw": variance,
        "physical_variance_estimate": variance,
        "physical_variance_available": True,
        "inner_variance_estimate": 0.0,
    }


@torch.no_grad()
def stage2_initialization_diagnostics(model):
    output_heads = (model.nsa.u_up, model.nsa.u_down, model.nsa.corr)
    output_max_abs = max(
        float(tensor.abs().max())
        for head in output_heads
        for tensor in (head.weight, head.bias)
    )
    v_up_norm = float(torch.linalg.vector_norm(model.v_up))
    v_down_norm = float(torch.linalg.vector_norm(model.v_down))
    finite = all(
        bool(torch.all(torch.isfinite(tensor.real)))
        and bool(torch.all(torch.isfinite(tensor.imag)))
        if torch.is_complex(tensor)
        else bool(torch.all(torch.isfinite(tensor)))
        for tensor in [
            *(parameter for head in output_heads for parameter in head.parameters()),
            model.v_up,
            model.v_down,
        ]
    )
    zero_initialized_outputs = output_max_abs <= 1e-12
    low_rank_gradient_path_alive = v_up_norm > 0.0 and v_down_norm > 0.0
    safe = finite and zero_initialized_outputs and low_rank_gradient_path_alive
    return {
        "safe": bool(safe),
        "finite": bool(finite),
        "zero_initialized_output_heads": bool(zero_initialized_outputs),
        "output_head_max_abs": output_max_abs,
        "v_up_norm": v_up_norm,
        "v_down_norm": v_down_norm,
        "low_rank_gradient_path_alive": bool(low_rank_gradient_path_alive),
    }


def summarize_rows(rows):
    if len(rows) < 2:
        raise ValueError("stage summaries require at least two rows")

    def mean_and_se(values):
        values = np.asarray(values, dtype=np.float64)
        if len(values) < 2 or not bool(np.all(np.isfinite(values))):
            return None, None, None
        centered = values - values.mean()
        variance = float(centered.var(ddof=1))
        tau = 1.0
        if variance > 0:
            for lag in range(1, min(len(values) // 2, 50) + 1):
                autocorrelation = float(
                    np.mean(centered[:-lag] * centered[lag:]) / variance
                )
                if autocorrelation <= 0:
                    break
                tau += 2.0 * autocorrelation
        tau = min(tau, float(len(values)))
        standard_error = math.sqrt(variance * tau / len(values))
        return float(values.mean()), standard_error, tau

    energy_mean, energy_se, energy_iact = mean_and_se(
        [row["energy"] for row in rows]
    )
    variance_rows = [
        row
        for row in rows
        if bool(
            row.get(
                "physical_variance_available",
                row.get("variance") is not None,
            )
        )
        and row.get("variance") is not None
        and math.isfinite(float(row["variance"]))
    ]
    variance_mean, variance_se, variance_iact = mean_and_se(
        [row["variance"] for row in variance_rows]
    )
    route_entropy = float(np.mean([row["route_entropy"] for row in rows]))
    selected_block_coverage = float(
        np.mean([row["selected_block_coverage"] for row in rows])
    )
    return {
        "energy_mean": energy_mean,
        "energy_se": energy_se,
        "variance_mean": variance_mean,
        "variance_se": variance_se,
        "energy_window_iact": energy_iact,
        "variance_window_iact": variance_iact,
        "variance_available": variance_mean is not None,
        "variance_evidence_rows": len(variance_rows),
        "route_entropy": route_entropy,
        "selected_block_coverage": selected_block_coverage,
        "window": len(rows),
    }


def summarize_stage(history, stage: int, window: int):
    rows = [row for row in history if row["stage"] == stage]
    if len(rows) < window:
        return None
    return summarize_rows(rows[-window:])


def sampler_counter_snapshot(sampler):
    stats = sampler.stats
    return {
        "proposals": stats.proposals,
        "self_loops": stats.self_loops,
        "full_nsa_evals": stats.full_nsa_evals,
    }


def evaluate_sampler_health(
    probe,
    diagnostic_age_steps,
    expected_parameter_version,
    sampler_cfg: SamplerConfig,
    training_cfg: TrainingConfig,
):
    unavailable = []
    ess_fractions = []
    rhats = []
    if probe is None:
        unavailable.append("missing_probe")
    elif diagnostic_age_steps is None:
        unavailable.append("missing_probe_age")
    elif diagnostic_age_steps > training_cfg.max_mcmc_diagnostic_age_steps:
        unavailable.append("stale_probe")
    elif probe.get("parameter_version") != expected_parameter_version:
        unavailable.append("stale_parameter_version")
    else:
        observables = probe.get("observables", {})
        ess_fraction_scale = float(
            probe.get(
                "ess_fraction_scale",
                probe.get("proposal_rounds_per_sweep", 1.0),
            )
        )
        if not observables:
            unavailable.append("missing_observables")
        for name, row in observables.items():
            if not row.get("estimate_available", False):
                unavailable.append(f"{name}:{row.get('status', 'unavailable')}")
                continue
            total = float(row["chains"] * row["draws_per_chain"])
            ess = row.get("ess")
            rhat = row.get("split_rhat")
            if (
                total <= 0
                or ess is None
                or rhat is None
                or not math.isfinite(float(ess))
                or not math.isfinite(float(rhat))
            ):
                unavailable.append(f"{name}:malformed")
                continue
            ess_fractions.append(
                min(1.0, max(0.0, float(ess) * ess_fraction_scale / total))
            )
            rhats.append(float(rhat))

    per_chain = [] if probe is None else probe.get("acceptance", {}).get("per_chain", [])
    acceptance = [
        float(row["overall_acceptance"])
        for row in per_chain
        if row.get("overall_acceptance") is not None
        and math.isfinite(float(row["overall_acceptance"]))
    ]
    if len(acceptance) != sampler_cfg.num_chains:
        unavailable.append("incomplete_chain_acceptance")
    worst_ess = min(ess_fractions) if ess_fractions else None
    worst_rhat = max(rhats) if rhats else None
    acceptance_min = min(acceptance) if acceptance else None
    acceptance_max = max(acceptance) if acceptance else None
    ess_ok = worst_ess is not None and worst_ess >= sampler_cfg.target_probe_ess_fraction
    rhat_ok = worst_rhat is not None and worst_rhat <= sampler_cfg.target_probe_rhat
    acceptance_ok = (
        acceptance_min is not None
        and acceptance_max is not None
        and acceptance_min >= training_cfg.min_chain_acceptance
        and acceptance_max <= training_cfg.max_chain_acceptance
    )
    passed = not unavailable and ess_ok and rhat_ok and acceptance_ok
    return {
        "sampler_health_ok": bool(passed),
        "diagnostic_age_steps": diagnostic_age_steps,
        "diagnostic_parameter_version": (
            None if probe is None else probe.get("parameter_version")
        ),
        "expected_parameter_version": expected_parameter_version,
        "worst_sweep_scale_ess_fraction": worst_ess,
        "worst_split_rhat": worst_rhat,
        "chain_acceptance_min": acceptance_min,
        "chain_acceptance_max": acceptance_max,
        "sampler_ess_ok": bool(ess_ok),
        "sampler_rhat_ok": bool(rhat_ok),
        "sampler_acceptance_ok": bool(acceptance_ok),
        "unavailable_sampler_evidence": unavailable,
    }


def evaluate_stage1_gate(
    history,
    sampler,
    stage1_reset_start,
    latest_mcmc_diagnostics,
    diagnostic_age_steps,
    expected_parameter_version,
    n_sites,
    sampler_cfg: SamplerConfig,
    training_cfg: TrainingConfig,
):
    health = evaluate_sampler_health(
        latest_mcmc_diagnostics,
        diagnostic_age_steps,
        expected_parameter_version,
        sampler_cfg,
        training_cfg,
    )
    rows = [row for row in history if row["stage"] == 1]
    if len(rows) < training_cfg.stage_gate_window:
        return {
            "passed": False,
            "reason": "insufficient_stage1_window",
            "blocking_criteria": ["stage1_window"],
            "stage1_rows": len(rows),
            **health,
        }
    recent = rows[-training_cfg.stage_gate_window:]
    middle = len(recent) // 2
    early = summarize_rows(recent[:middle])
    late = summarize_rows(recent[middle:])
    variance_evidence_ok = bool(
        early["variance_available"] and late["variance_available"]
    )
    if not variance_evidence_ok:
        return {
            "passed": False,
            "reason": "physical_variance_evidence_unavailable",
            "blocking_criteria": ["physical_variance_evidence"],
            "stage1_rows": len(rows),
            "early_variance_evidence_rows": early["variance_evidence_rows"],
            "late_variance_evidence_rows": late["variance_evidence_rows"],
            **health,
        }
    energy_scale = max(math.hypot(early["energy_se"], late["energy_se"]), 1e-12)
    variance_scale = max(
        math.hypot(early["variance_se"], late["variance_se"]), 1e-12
    )
    energy_stability_z = abs(late["energy_mean"] - early["energy_mean"]) / energy_scale
    variance_regression_z = (
        late["variance_mean"] - early["variance_mean"]
    ) / variance_scale
    variance_per_site = late["variance_mean"] / n_sites
    finite = all(
        math.isfinite(value)
        for value in (
            energy_stability_z, variance_regression_z, variance_per_site,
            late["energy_mean"], late["variance_mean"],
        )
    )
    energy_stable = finite and energy_stability_z <= training_cfg.stage1_stability_sigma
    variance_stable = finite and variance_regression_z <= training_cfg.stage1_stability_sigma
    variance_ok = (
        finite
        and variance_per_site <= training_cfg.stage1_max_variance_per_site
    )
    resets = sampler.stats.chain_resets - stage1_reset_start
    support_ok = resets == 0
    checks = {
        "finite_stage_statistics": finite,
        "energy_stable": energy_stable,
        "variance_stable": variance_stable,
        "variance_level_ok": variance_ok,
        "sampler_health_ok": health["sampler_health_ok"],
        "support_ok": support_ok,
    }
    blocking = [name for name, passed in checks.items() if not passed]
    return {
        "passed": not blocking,
        "reason": "passed" if not blocking else "criteria_not_met",
        "blocking_criteria": blocking,
        "stage1_rows": len(rows),
        "energy_stability_z": energy_stability_z,
        "variance_regression_z": variance_regression_z,
        "late_variance_per_site": variance_per_site,
        "chain_resets_since_stage1_start": resets,
        **checks,
        **health,
    }


def evaluate_stage2_gate(stage1_reference, history, sampler, stage2_start,
                         estimator, stage2_audit_start,
                         latest_mcmc_diagnostics, diagnostic_age_steps,
                         expected_parameter_version,
                         stage2_reset_start, exact_window_completed,
                         sampler_cfg: SamplerConfig,
                         training_cfg: TrainingConfig):
    stage2 = summarize_stage(history, 2, training_cfg.stage_gate_window)
    audit = estimator.audit_summary_since(stage2_audit_start)
    health = evaluate_sampler_health(
        latest_mcmc_diagnostics,
        diagnostic_age_steps,
        expected_parameter_version,
        sampler_cfg,
        training_cfg,
    )
    if stage1_reference is None or stage2 is None or stage2_start is None:
        return {
            "passed": False,
            "reason": "insufficient_stage_window",
            "blocking_criteria": ["stage_reference_or_window"],
            **audit,
            **health,
        }
    variance_evidence_ok = bool(
        stage1_reference.get("variance_available", False)
        and stage2.get("variance_available", False)
    )
    if not variance_evidence_ok:
        return {
            "passed": False,
            "reason": "physical_variance_evidence_unavailable",
            "blocking_criteria": ["physical_variance_evidence"],
            "stage1_variance_evidence_rows": stage1_reference.get(
                "variance_evidence_rows", 0
            ),
            "stage2_variance_evidence_rows": stage2.get(
                "variance_evidence_rows", 0
            ),
            **audit,
            **health,
        }

    energy_scale = max(
        math.hypot(stage1_reference["energy_se"], stage2["energy_se"]), 1e-12
    )
    variance_scale = max(
        math.hypot(stage1_reference["variance_se"], stage2["variance_se"]), 1e-12
    )
    energy_z = (stage1_reference["energy_mean"] - stage2["energy_mean"]) / energy_scale
    variance_z = (
        stage1_reference["variance_mean"] - stage2["variance_mean"]
    ) / variance_scale
    route = {
        "route_entropy": stage2["route_entropy"],
        "selected_block_coverage": stage2["selected_block_coverage"],
    }

    stats = sampler.stats
    effective = max(
        (stats.proposals - stage2_start["proposals"])
        - (stats.self_loops - stage2_start["self_loops"]),
        1,
    )
    expensive_rate = (
        stats.full_nsa_evals - stage2_start["full_nsa_evals"]
    ) / effective
    improvement_ok = max(energy_z, variance_z) >= training_cfg.stage_gate_sigma
    no_regression_ok = min(energy_z, variance_z) >= -training_cfg.stage2_no_regression_sigma
    expensive_ok = expensive_rate <= training_cfg.max_expensive_stage_call_rate
    route_ok = (
        math.isfinite(route["route_entropy"])
        and route["route_entropy"] >= training_cfg.min_route_entropy
        and math.isfinite(route["selected_block_coverage"])
        and route["selected_block_coverage"] >= training_cfg.min_selected_block_coverage
    )
    audit_ok = training_cfg.exact_local_energy or (
        audit["audit_count"] >= training_cfg.min_stage_gate_audits
        and audit["audit_error_real_mean"] is not None
        and audit["audit_error_real_se"] is not None
        and audit["audit_error_imag_mean"] is not None
        and audit["audit_error_imag_se"] is not None
        and abs(audit["audit_error_real_mean"])
        <= training_cfg.stage_gate_sigma * audit["audit_error_real_se"]
        + training_cfg.audit_absolute_tolerance
        and abs(audit["audit_error_imag_mean"])
        <= training_cfg.stage_gate_sigma * audit["audit_error_imag_se"]
        + training_cfg.audit_absolute_tolerance
    )
    resets = sampler.stats.chain_resets - stage2_reset_start
    support_ok = resets == 0
    checks = {
        "improvement_ok": bool(improvement_ok),
        "no_significant_regression": bool(no_regression_ok),
        "expensive_rate_ok": bool(expensive_ok),
        "route_ok": bool(route_ok),
        "audit_ok": bool(audit_ok),
        "sampler_health_ok": health["sampler_health_ok"],
        "support_ok": support_ok,
        "exact_window_completed": bool(exact_window_completed),
    }
    blocking = [name for name, passed in checks.items() if not passed]
    return {
        "passed": not blocking,
        "reason": "passed" if not blocking else "criteria_not_met",
        "blocking_criteria": blocking,
        "energy_improvement_z": energy_z,
        "variance_improvement_z": variance_z,
        "stage2_expensive_call_rate": expensive_rate,
        "chain_resets_since_stage2_start": resets,
        **checks,
        **audit,
        **route,
        **health,
    }


def gate_requires_sampler_recovery(gate: dict[str, object]) -> bool:
    """Return true when a fully evaluated gate identifies unhealthy sampling."""

    blocking = gate.get("blocking_criteria")
    return bool(
        not gate.get("passed", False)
        and isinstance(blocking, list)
        and "sampler_health_ok" in blocking
    )


def apply_external_stage2_evidence_to_gate(
    online_gate: dict[str, object] | None,
    evidence_summary: dict[str, object],
) -> dict[str, object]:
    """Replace only the online improvement blocker with frozen evidence."""

    if not isinstance(online_gate, dict):
        raise ValueError(
            "paired Stage-2 evidence requires a completed online Stage-2 gate"
        )
    blocking = online_gate.get("blocking_criteria")
    if not isinstance(blocking, list) or set(blocking) != {"improvement_ok"}:
        raise ValueError(
            "paired Stage-2 evidence can replace only the sole improvement_ok "
            f"blocker; online blockers={blocking!r}"
        )
    if online_gate.get("evaluated_parameter_version") != evidence_summary.get(
        "parameter_version"
    ):
        raise ValueError(
            "the online Stage-2 gate was not evaluated at the frozen "
            "checkpoint parameter version"
        )
    if online_gate.get("evaluated_completed_steps") != evidence_summary.get(
        "completed_steps"
    ):
        raise ValueError(
            "the online Stage-2 gate was not evaluated at the frozen "
            "checkpoint step boundary"
        )
    original = dict(online_gate)
    promoted = dict(online_gate)
    promoted.update({
        "passed": True,
        "reason": "passed_with_external_frozen_ablation_evidence",
        "blocking_criteria": [],
        "improvement_ok": True,
        "online_improvement_ok": bool(original.get("improvement_ok", False)),
        "improvement_evidence_source": (
            "checkpoint_bound_frozen_full_vs_ablated"
        ),
        "online_gate_evidence": original,
        "external_paired_evidence": evidence_summary,
    })
    return promoted


def run_sampler_mixing_recovery(
    sampler: DelayedAcceptanceSampler,
    *,
    cost_ledger: StepCostLedger | None = None,
    context: DistributedContext | None = None,
    global_chains: int | None = None,
    local_chain_start: int | None = None,
) -> dict[str, object]:
    """Run bounded single-temperature recovery, then the configured PT fallback."""

    if not sampler.cfg.mixing_recovery_enabled:
        raise RuntimeError("mixing recovery is disabled")
    if context is not None and context.enabled:
        if global_chains is None or local_chain_start is None:
            raise ValueError(
                "distributed recovery requires global chain topology"
            )
        return run_distributed_sampler_mixing_recovery(
            sampler,
            context,
            global_chains=int(global_chains),
            local_chain_start=int(local_chain_start),
            cost_ledger=cost_ledger,
        )
    attempts = []
    single = sampler.run_fixed_target_convergence(cost_ledger=cost_ledger)
    attempts.append({
        "mode": "single_temperature",
        "converged": bool(single["recovery"]["converged"]),
        "completed_sweeps": single["recovery"]["completed_sweeps"],
        "final_quality": single["recovery"]["final_quality"],
    })
    final = single
    if (
        not bool(single["recovery"]["converged"])
        and sampler.cfg.parallel_tempering_recovery
    ):
        final = sampler.run_parallel_tempering_convergence(
            cost_ledger=cost_ledger
        )
        attempts.append({
            "mode": "parallel_tempering",
            "converged": bool(final["recovery"]["converged"]),
            "completed_sweeps": final["recovery"]["completed_sweeps"],
            "final_quality": final["recovery"]["final_quality"],
            "swap_pairs": final["recovery"].get("swap_pairs", []),
        })
    final["recovery"]["attempts"] = attempts
    final["adaptation"] = sampler.adapt_from_probe(final)
    return final


def configs_from_args(args):
    tempering_betas = tuple(
        float(item.strip())
        for item in args.parallel_tempering_betas.split(",")
        if item.strip()
    )
    hcfg = HamiltonianConfig(
        lx=args.lx, ly=args.ly, t=args.t, t_prime=args.t_prime, U=args.U,
        periodic=not args.open_boundary, twist_x=args.twist_x, twist_y=args.twist_y,
        n_up=args.n_up, n_down=args.n_down,
    )
    mcfg = ModelConfig(
        embed_dim=args.embed_dim, nsa_layers=args.nsa_layers, num_heads=args.heads,
        rank=args.rank, selected_blocks=args.selected_blocks,
        reference_seed=args.seed if args.reference_seed is None else args.reference_seed,
    )
    scfg = SamplerConfig(
        num_chains=args.chains,
        warmup_sweeps=args.warmup,
        seed=args.seed,
        sweeps_between=args.sweeps_between,
        max_sweeps_between=args.max_sweeps_between,
        adaptive_sampling=not args.disable_adaptive_sampling,
        target_probe_ess_fraction=args.target_probe_ess_fraction,
        target_probe_rhat=args.target_probe_rhat,
        adaptation_decrease_patience=args.adaptation_decrease_patience,
        post_update_drift_tolerance=args.post_update_drift_tolerance,
        post_update_reweighting_ess_threshold=(
            args.post_update_reweighting_ess_threshold
        ),
        post_update_rethermalization_sweeps=(
            args.post_update_rethermalization_sweeps
        ),
        max_post_update_rethermalization_sweeps=(
            args.max_post_update_rethermalization_sweeps
        ),
        mixing_recovery_enabled=not args.disable_mixing_recovery,
        mixing_recovery_window_sweeps=args.mixing_recovery_window_sweeps,
        mixing_recovery_max_sweeps=args.mixing_recovery_max_sweeps,
        mixing_recovery_check_interval_sweeps=(
            args.mixing_recovery_check_interval_sweeps
        ),
        mixing_recovery_patience=args.mixing_recovery_patience,
        parallel_tempering_recovery=(
            not args.disable_parallel_tempering_recovery
        ),
        parallel_tempering_betas=tempering_betas,
        parallel_tempering_swap_interval_sweeps=(
            args.parallel_tempering_swap_interval_sweeps
        ),
        connected_move_cache_size=args.connected_move_cache_size,
        deduplicate_proposals=not args.disable_proposal_deduplication,
        proposal_hop_weight=args.proposal_hop_weight,
        proposal_spin_exchange_weight=args.proposal_spin_exchange_weight,
        proposal_pair_weight=args.proposal_pair_weight,
        proposal_translation_weight=args.proposal_translation_weight,
        diverse_initialization=not args.disable_diverse_initialization,
    )
    tcfg = TrainingConfig(
        steps=args.steps,
        max_steps=(
            args.max_steps
            if args.max_steps is not None
            else args.steps + args.stage3_min_steps
        ),
        stage3_min_steps=args.stage3_min_steps,
        batch_size=args.batch_size,
        learning_rate_local=args.lr_local, learning_rate_nsa=args.lr_nsa,
        learning_rate_reference=args.lr_reference,
        stage3_lr_scale=args.stage3_lr_scale,
        grad_clip=args.grad_clip,
        lr_backoff_factor=args.lr_backoff_factor,
        lr_backoff_patience=args.lr_backoff_patience,
        max_lr_backoffs=args.max_lr_backoffs,
        optimizer_stability_window=args.optimizer_stability_window,
        residual_samples=args.residual_samples, exact_local_energy=args.exact_local_energy,
        adaptive_residual_samples=not args.disable_adaptive_residual_samples,
        residual_samples_min=args.residual_samples_min,
        residual_samples_max=args.residual_samples_max,
        residual_noise_fraction=args.residual_noise_fraction,
        residual_noise_absolute_tolerance=args.residual_noise_absolute_tolerance,
        residual_adaptation_min_audits=args.residual_adaptation_min_audits,
        residual_adaptation_window=args.residual_adaptation_window,
        residual_adaptation_decrease_patience=(
            args.residual_adaptation_decrease_patience
        ),
        residual_exact_threshold_fraction=args.residual_exact_threshold_fraction,
        audit_full_probability=args.audit_full_probability,
        require_stochastic_gradient_audit=(
            not args.disable_stochastic_gradient_audit
        ),
        gradient_audit_interval_steps=args.gradient_audit_interval_steps,
        gradient_audit_max_age_steps=args.gradient_audit_max_age_steps,
        gradient_audit_replicas=args.gradient_audit_replicas,
        gradient_audit_batch_size=args.gradient_audit_batch_size,
        gradient_audit_min_cosine=args.gradient_audit_min_cosine,
        gradient_audit_max_relative_mean_error=(
            args.gradient_audit_max_relative_mean_error
        ),
        gradient_audit_max_relative_replica_noise=(
            args.gradient_audit_max_relative_replica_noise
        ),
        gradient_audit_min_exact_norm=args.gradient_audit_min_exact_norm,
        physical_variance_audit_every=args.physical_variance_audit_every,
        physical_variance_max_age_steps=args.physical_variance_max_age_steps,
        stage_gate_window=args.stage_gate_window,
        stage_gate_sigma=args.stage_gate_sigma,
        min_stage_gate_audits=args.min_stage_gate_audits,
        stage1_stability_sigma=args.stage1_stability_sigma,
        stage1_max_variance_per_site=args.stage1_max_variance_per_site,
        stage2_no_regression_sigma=args.stage2_no_regression_sigma,
        min_chain_acceptance=args.min_chain_acceptance,
        max_chain_acceptance=args.max_chain_acceptance,
        max_mcmc_diagnostic_age_steps=args.max_mcmc_diagnostic_age_steps,
        stage2_exact_steps=args.stage2_exact_steps,
        max_expensive_stage_call_rate=args.max_expensive_stage_call_rate,
        min_route_entropy=args.min_route_entropy,
        min_selected_block_coverage=args.min_selected_block_coverage,
        require_stage3_gate=not (args.allow_ungated_stage3 or args.smoke),
        require_stage2_gate=not (args.allow_ungated_stage2 or args.smoke),
        mcmc_diagnostic_sweeps=args.mcmc_diagnostic_sweeps,
        mcmc_diagnostic_every=args.mcmc_diagnostic_every,
        mcmc_diagnostic_min_draws=args.mcmc_diagnostic_min_draws,
        log_every=args.log_every, output_dir=args.output_dir,
        deduplicate_training_configs=(
            not args.disable_training_config_deduplication
        ),
        batch_local_energy_candidates=not args.disable_batched_local_energy,
        target_reference_energy=args.target_reference_energy,
        t_star_energy_tolerance_per_site=args.t_star_energy_tolerance_per_site,
        t_star_max_physical_variance_per_site=(
            args.t_star_max_physical_variance_per_site
        ),
        t_star_sustained_steps=args.t_star_sustained_steps,
        numerical_event_capacity=args.numerical_event_capacity,
    )
    return hcfg, mcfg, scfg, tcfg


def main():
    args = parse_args()
    provisional_world_size = int(os.environ.get("WORLD_SIZE", "1"))
    provisional_local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    provisional_device = (
        torch.device(
            f"cuda:{provisional_local_rank}"
            if torch.cuda.is_available() and provisional_world_size > 1
            else "cuda" if torch.cuda.is_available() else "cpu"
        )
        if args.device == "auto"
        else torch.device(args.device)
    )
    if (
        provisional_world_size > 1
        and provisional_device.type == "cuda"
        and provisional_device.index is None
    ):
        provisional_device = torch.device(
            "cuda", provisional_local_rank
        )
    context = DistributedContext.from_torchrun_env(
        device=provisional_device,
        timeout_seconds=args.distributed_timeout_seconds,
    )
    launcher_error = None
    if (
        args.launcher_local_rank is not None
        and args.launcher_local_rank != context.local_rank
    ):
        launcher_error = ValueError(
            "launcher local rank disagrees with torchrun environment"
        )
    if any_rank_failed(launcher_error is not None, context):
        launcher_errors = context.all_gather_object(
            None
            if launcher_error is None
            else f"{type(launcher_error).__name__}: {launcher_error}"
        )
        raise RuntimeError(
            f"distributed launcher identity failed: {launcher_errors}"
        )
    paired_inputs = (
        args.stage2_paired_evidence,
        args.stage2_full_report,
        args.stage2_ablated_report,
    )
    if any(value is not None for value in paired_inputs) and not all(
        value is not None for value in paired_inputs
    ):
        raise ValueError(
            "formal Stage-2 promotion requires --stage2-paired-evidence, "
            "--stage2-full-report, and --stage2-ablated-report together"
        )
    resume_checkpoint = None
    resume_checkpoint_sha256 = None
    if args.resume is None and args.resume_sha256 is not None:
        raise ValueError("--resume-sha256 requires --resume")
    if args.resume is not None:
        if args.smoke:
            raise ValueError("--resume and --smoke cannot be combined")
        if context.enabled:
            if args.allow_code_hash_mismatch:
                raise ValueError(
                    "distributed resume does not allow a source-hash mismatch"
                )
            if args.resume_sha256 is None:
                raise ValueError(
                    "distributed resume requires --resume-sha256"
                )
            if args.chains % context.world_size:
                raise ValueError(
                    "resume global chains must be divisible by world size"
                )
            resume_local_chains = args.chains // context.world_size
            distributed_resume = load_rank_complete_checkpoint(
                args.resume,
                context=context,
                expected_release_id=RELEASE_ID,
                expected_source_sha256=source_tree_hash(),
                expected_global_chains=args.chains,
                expected_local_chain_start=(
                    context.rank * resume_local_chains
                ),
                expected_local_chain_count=resume_local_chains,
                expected_sha256=args.resume_sha256,
            )
            resume_checkpoint = dict(distributed_resume.shared_state)
            resume_checkpoint.update(distributed_resume.rank_state)
            resume_checkpoint_sha256 = distributed_resume.sha256
        else:
            resume_checkpoint, resume_checkpoint_sha256 = (
                load_sampler_checkpoint_with_sha256(
                    args.resume, map_location="cpu"
                )
            )
            if (
                args.resume_sha256 is not None
                and args.resume_sha256.lower()
                != resume_checkpoint_sha256.lower()
            ):
                raise ValueError(
                    "resume checkpoint SHA-256 mismatch: "
                    f"expected={args.resume_sha256.lower()}, "
                    f"actual={resume_checkpoint_sha256.lower()}"
                )
        resume_schema = int(
            resume_checkpoint.get("checkpoint_schema_version", 0)
        )
        if resume_schema < 2:
            raise ValueError("resume requires checkpoint schema version 2 or newer")
        if resume_schema == 2:
            if context.is_primary:
                print(
                "warning: schema-v2 lacks exact live-chain cache values; "
                "the target distribution is restored but bitwise continuation "
                "is not guaranteed"
                )
        completed = int(resume_checkpoint["completed_steps"])
        saved_training = resume_checkpoint["manifest"].get("training", {})
        saved_stage3_min_steps = int(
            saved_training.get("stage3_min_steps", 200)
        )
        if args.stage3_min_steps is None:
            args.stage3_min_steps = saved_stage3_min_steps
        elif args.stage3_min_steps < saved_stage3_min_steps:
            raise ValueError(
                "resume cannot weaken the saved Stage-3 minimum-step contract"
            )
        if args.max_steps is None:
            saved_max_steps = saved_training.get("max_steps")
            args.max_steps = max(
                args.steps + args.stage3_min_steps,
                int(saved_max_steps) if saved_max_steps is not None else 0,
            )
        requested_max_steps = args.max_steps
        requested_absolute_max_steps = (
            requested_max_steps + args.stage3_min_steps
        )
        if requested_absolute_max_steps <= completed:
            raise ValueError(
                "the Stage-2 deadline plus Stage-3 budget must exceed completed "
                f"steps {completed}"
            )
        args.seed = int(resume_checkpoint["manifest"]["seed"])
        args.stage1_fraction = float(
            resume_checkpoint["manifest"]["stage_schedule"]["stage1_fraction"]
        )
    elif any(value is not None for value in paired_inputs):
        raise ValueError("paired Stage-2 evidence requires --resume")
    if args.stage3_min_steps is None:
        args.stage3_min_steps = 200
    if args.max_steps is None:
        args.max_steps = args.steps + args.stage3_min_steps
    if not 0 < args.stage1_fraction < 1:
        raise ValueError("stage1-fraction must lie in (0, 1)")
    if args.smoke:
        args.steps, args.batch_size, args.chains, args.warmup = 2, 4, 4, 1
        args.max_steps, args.stage3_min_steps = 2, 1
        args.residual_samples, args.embed_dim, args.nsa_layers = 4, 16, 1
        args.residual_samples_min, args.residual_samples_max = 4, 8
        args.residual_adaptation_min_audits = 2
        args.residual_adaptation_window = 4
        args.mcmc_diagnostic_sweeps = 1
        args.mcmc_diagnostic_every = 1
        args.mcmc_diagnostic_min_draws = 8
        args.mixing_recovery_window_sweeps = 8
        args.mixing_recovery_max_sweeps = 8
        args.mixing_recovery_check_interval_sweeps = 1
        args.mixing_recovery_patience = 1
    device = configure_runtime(args)
    if not runtime_devices_match(device, context.device):
        raise RuntimeError(
            f"configured device {device} differs from distributed device "
            f"{context.device}"
        )
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(args.seed)
    if resume_checkpoint is None:
        hcfg, mcfg, scfg, tcfg = configs_from_args(args)
    else:
        saved_manifest = resume_checkpoint["manifest"]
        hcfg = HamiltonianConfig(**saved_manifest["hamiltonian"])
        mcfg = ModelConfig(**saved_manifest["model"])
        scfg = SamplerConfig(**saved_manifest["sampler"])
        resumed_training = dict(saved_manifest["training"])
        resumed_training.update(
            steps=args.steps,
            max_steps=(
                args.max_steps
                if args.max_steps is not None
                else args.steps + args.stage3_min_steps
            ),
            stage3_min_steps=args.stage3_min_steps,
            output_dir=args.output_dir,
            log_every=args.log_every,
        )
        tcfg = TrainingConfig(**resumed_training)
    if scfg.num_chains % context.world_size:
        raise ValueError(
            "global chain count must be divisible by distributed world size"
        )
    if tcfg.batch_size % context.world_size:
        raise ValueError(
            "global batch size must be divisible by distributed world size"
        )
    local_chain_count = scfg.num_chains // context.world_size
    local_chain_start = context.rank * local_chain_count
    local_batch_size = tcfg.batch_size // context.world_size
    if local_chain_count <= 0 or local_batch_size <= 0:
        raise ValueError(
            "every distributed rank needs at least one chain and sample"
        )
    local_scfg = (
        scfg
        if context.world_size == 1
        else SamplerConfig(
            **{
                **asdict(scfg),
                "num_chains": local_chain_count,
                "seed": derive_rank_seed(
                    args.seed,
                    rank=context.rank,
                    purpose="formal_training_sampler",
                ),
            }
        )
    )
    provenance_device = (
        torch.device("cuda:0")
        if context.enabled and device.type == "cuda"
        else device
    )
    current_provenance = build_provenance(
        hcfg, mcfg, scfg, tcfg,
        device=provenance_device,
        threads=torch.get_num_threads(),
    )
    current_provenance = context.broadcast_object(
        current_provenance if context.is_primary else None,
        source_rank=0,
    )
    external_stage2_evidence = None
    external_stage2_evidence_sha256 = None
    if resume_checkpoint is None:
        if args.preflight_report is not None:
            preflight_report = validate_preflight_report(
                args.preflight_report,
                current_provenance["code_sha256"],
                current_provenance["runtime"],
            )
            preflight_verified = True
        elif args.smoke or args.allow_unverified_run:
            preflight_report = None
            preflight_verified = False
        else:
            raise ValueError(
                "formal training requires --preflight-report; run "
                "python preflight_sampler_aware.py first, or use "
                "--allow-unverified-run only for diagnostics"
            )
    else:
        saved_provenance = resume_checkpoint["manifest"].get("provenance")
        saved_code_hash = (
            saved_provenance.get("code_sha256") if saved_provenance is not None else None
        )
        if (
            saved_code_hash is not None
            and saved_code_hash != current_provenance["code_sha256"]
            and not args.allow_code_hash_mismatch
        ):
            raise ValueError(
                "source code hash differs from the checkpoint; use the original source "
                "or --allow-code-hash-mismatch for an explicitly unqualified diagnostic resume"
            )
        if args.preflight_report is not None:
            preflight_report = validate_preflight_report(
                args.preflight_report,
                current_provenance["code_sha256"],
                current_provenance["runtime"],
            )
            preflight_verified = not args.allow_code_hash_mismatch
        elif args.allow_unverified_run or args.allow_code_hash_mismatch:
            preflight_report = None
            preflight_verified = False
        else:
            raise ValueError(
                "formal resume requires a fresh --preflight-report for the "
                "current runtime; use --allow-unverified-run only for diagnostics"
            )
        if args.stage2_paired_evidence is not None:
            if args.allow_code_hash_mismatch or args.allow_unverified_run:
                raise ValueError(
                    "paired Stage-2 evidence requires a verified source and runtime"
                )
            assert resume_checkpoint_sha256 is not None
            evidence_payload, evidence_payload_sha256 = (
                load_json_object_with_sha256(args.stage2_paired_evidence)
            )
            full_report, full_report_sha256 = (
                load_json_object_with_sha256(args.stage2_full_report)
            )
            ablated_report, ablated_report_sha256 = (
                load_json_object_with_sha256(args.stage2_ablated_report)
            )
            rebuild_paired_nsa_evidence(
                evidence_payload,
                full_report,
                ablated_report,
                full_report_sha256=full_report_sha256,
                ablated_report_sha256=ablated_report_sha256,
                comparison_source_sha256=current_provenance["code_sha256"],
            )
            external_stage2_evidence = validate_stage2_evidence_for_resume(
                evidence_payload,
                checkpoint_sha256=resume_checkpoint_sha256,
                current_source_sha256=current_provenance["code_sha256"],
                training_seed=int(resume_checkpoint["manifest"]["seed"]),
                parameter_version=int(
                    resume_checkpoint["model_parameter_version"]
                ),
                completed_steps=int(resume_checkpoint["completed_steps"]),
                required_sigma=tcfg.stage_gate_sigma,
                required_min_ess_fraction=scfg.target_probe_ess_fraction,
                required_max_split_rhat=scfg.target_probe_rhat,
                required_min_chain_acceptance=tcfg.min_chain_acceptance,
                required_max_chain_acceptance=tcfg.max_chain_acceptance,
            )
            external_stage2_evidence_sha256 = evidence_payload_sha256
    model = SamplerAwareNSANQS(hcfg, mcfg).to(device)
    broadcast_module_state(model, context)
    if context.world_size == 1:
        generator = torch.Generator(device=device.type).manual_seed(
            args.seed + 99
        )
        calibration = random_sector_configs(
            max(32, scfg.num_chains), hcfg, device, generator
        )
    else:
        generator = torch.Generator(device="cpu").manual_seed(
            derive_rank_seed(
                args.seed,
                rank=0,
                purpose="formal_training_shared_calibration",
            )
        )
        calibration = random_sector_configs(
            max(32, scfg.num_chains),
            hcfg,
            torch.device("cpu"),
            generator,
        ).to(device)
    sampler = DelayedAcceptanceSampler(
        model,
        local_scfg,
        device,
        shared_calibration_configs=(
            calibration if context.enabled else None
        ),
    )
    estimator = ControlVariateLocalEnergy(
        model, residual_samples=tcfg.residual_samples,
        exact=tcfg.exact_local_energy,
        seed=(
            args.seed + 7
            if context.world_size == 1
            else derive_rank_seed(
                args.seed,
                rank=context.rank,
                purpose="formal_training_local_energy",
            )
        ),
        audit_full_probability=tcfg.audit_full_probability,
        move_cache=sampler.move_cache,
        batch_candidates=tcfg.batch_local_energy_candidates,
    )
    residual_controller = AdaptiveResidualController(
        enabled=tcfg.adaptive_residual_samples and not tcfg.exact_local_energy,
        initial_samples=tcfg.residual_samples,
        min_samples=tcfg.residual_samples_min,
        max_samples=tcfg.residual_samples_max,
        allowed_noise_fraction=tcfg.residual_noise_fraction,
        absolute_noise_tolerance=tcfg.residual_noise_absolute_tolerance,
        min_audits=tcfg.residual_adaptation_min_audits,
        audit_window=tcfg.residual_adaptation_window,
        decrease_patience=tcfg.residual_adaptation_decrease_patience,
        exact_threshold_fraction=tcfg.residual_exact_threshold_fraction,
    )
    gradient_audit_controller = StochasticGradientAuditController(
        required=(
            tcfg.require_stochastic_gradient_audit
            and not tcfg.exact_local_energy
        ),
        interval_steps=tcfg.gradient_audit_interval_steps,
        max_age_steps=tcfg.gradient_audit_max_age_steps,
    )
    numerical_events = NumericalEventLedger(
        max_events=tcfg.numerical_event_capacity
    )
    reference_params = [model.local.reference_up, model.local.reference_down]
    reference_ids = {id(parameter) for parameter in reference_params}
    local_params = [
        parameter for parameter in model.local.parameters()
        if id(parameter) not in reference_ids
    ]
    nsa_params = list(model.nsa.parameters()) + [model.v_up, model.v_down]
    optimizer = torch.optim.Adam([
        {"name": "local", "params": local_params, "lr": tcfg.learning_rate_local},
        {"name": "nsa", "params": nsa_params, "lr": tcfg.learning_rate_nsa},
        {
            "name": "reference", "params": reference_params,
            "lr": tcfg.learning_rate_reference,
        },
    ])
    optimizer_stability = OptimizerStabilityController(
        backoff_factor=tcfg.lr_backoff_factor,
        clipping_patience=tcfg.lr_backoff_patience,
        max_backoffs=tcfg.max_lr_backoffs,
        window=tcfg.optimizer_stability_window,
    )

    if resume_checkpoint is not None:
        model.load_state_dict(resume_checkpoint["model"])
        model.parameter_version = int(resume_checkpoint["model_parameter_version"])
        sampler.load_state_dict(resume_checkpoint["sampler"])
        optimizer.load_state_dict(resume_checkpoint["optimizer"])
        legacy_optimizer_stage = int(
            resume_checkpoint.get("training_state", {}).get("current_stage", 1)
        )
        optimizer_stability.load_state_dict(
            resume_checkpoint["optimizer_stability"],
            legacy_stage=legacy_optimizer_stage,
        )
        estimator.load_state_dict(resume_checkpoint["local_energy_estimator"])
        restored_residual_controller = resume_checkpoint.get("residual_controller")
        if restored_residual_controller is not None:
            residual_controller.load_state_dict(restored_residual_controller)
        else:
            preflight_verified = False
            if context.is_primary:
                print(
                    "warning: checkpoint predates adaptive residual controller state; "
                    "resume remains correct but is not production-qualified"
                )
        restored_gradient_controller = resume_checkpoint.get(
            "gradient_audit_controller"
        )
        restored_numerical_events = resume_checkpoint.get("numerical_events")
        if (
            restored_gradient_controller is not None
            and restored_numerical_events is not None
        ):
            gradient_audit_controller.load_state_dict(
                restored_gradient_controller
            )
            numerical_events.load_state_dict(restored_numerical_events)
        else:
            preflight_verified = False
            if context.is_primary:
                print(
                    "warning: checkpoint predates stochastic-gradient qualification "
                    "state; resume is fail-closed and not production-qualified"
                )
        calibration = resume_checkpoint["fixed_calibration_configs"].to(device)

    if resume_checkpoint is None:
        stage1_min_steps = max(1, int(args.stage1_fraction * args.steps))
        nominal_stage3_start = max(
            stage1_min_steps + 1, (args.steps + stage1_min_steps) // 2
        )
        stage2_min_steps = max(
            tcfg.stage_gate_window, nominal_stage3_start - stage1_min_steps
        )
    else:
        saved_schedule = resume_checkpoint["manifest"]["stage_schedule"]
        stage1_min_steps = int(saved_schedule["stage1_min_steps"])
        stage2_min_steps = int(
            saved_schedule["stage2_min_steps_after_actual_transition"]
        )
    exact_reference = None
    initial_exact_sector_model = None
    if resume_checkpoint is None and hcfg.n_sites <= 4 and sector_dimension(hcfg) <= 4096:
        exact_solution = solve_sector_exact(hcfg)
        exact_reference = exact_ground_state_summary(hcfg, exact_solution)
        initial_exact_sector_model = model_variational_summary(model, exact_solution)

    out_dir = Path(tcfg.output_dir)
    run_rank0_action(
        context,
        lambda: prepare_output_directory(out_dir, args.resume),
        phase="prepare_output_directory",
    )

    def write_primary_json(
        path: Path,
        payload,
        *,
        phase: str,
    ) -> None:
        run_rank0_action(
            context,
            lambda: write_strict_json(path, payload),
            phase=phase,
        )

    if resume_checkpoint is None:
        manifest = {
            "release": release_contract(),
            "hamiltonian": asdict(hcfg), "model": asdict(mcfg), "sampler": asdict(scfg),
            "training": asdict(tcfg), "device": str(provenance_device),
            "torch": str(torch.__version__),
            "threads": torch.get_num_threads(), "seed": args.seed,
            "distributed_training": {
                "enabled": bool(context.enabled),
                "world_size": int(context.world_size),
                "backend": context.backend,
                "global_chains": int(scfg.num_chains),
                "local_chains_per_rank": int(local_chain_count),
                "global_batch_size": int(tcfg.batch_size),
                "local_batch_size_per_rank": int(local_batch_size),
                "partition_policy": "equal_contiguous_rank_order_v1",
                "seed_scheme": "NSA-NQS-DISTRIBUTED-SEED-v1",
            },
            "stage_schedule": {
                "stage1_fraction": args.stage1_fraction,
                "stage1_min_steps": stage1_min_steps,
                "stage2_min_steps_after_actual_transition": stage2_min_steps,
                "stage3_min_steps": tcfg.stage3_min_steps,
                "nominal_total_steps": tcfg.steps,
                "stage2_gate_deadline_steps": tcfg.resolved_max_steps,
                "absolute_max_steps": tcfg.absolute_max_steps,
                "fixed_steps_are_minima_not_automatic_transitions": True,
            },
            "exact_sector_reference": exact_reference,
            "initialized_model_exact_sector": initial_exact_sector_model,
            "provenance": current_provenance,
            "preflight": {
                "verified": preflight_verified,
                "report_path": (
                    str(Path(args.preflight_report).resolve())
                    if args.preflight_report is not None else None
                ),
                "report": preflight_report,
            },
            "resume_events": [],
        }
    else:
        manifest = dict(resume_checkpoint["manifest"])
        manifest["training"] = asdict(tcfg)
        manifest["device"] = str(provenance_device)
        manifest["torch"] = str(manifest.get("torch", torch.__version__))
        manifest["threads"] = torch.get_num_threads()
        saved_manifest_provenance = manifest.get("provenance")
        if isinstance(saved_manifest_provenance, dict):
            saved_manifest_provenance = dict(saved_manifest_provenance)
            saved_manifest_runtime = saved_manifest_provenance.get("runtime")
            if isinstance(saved_manifest_runtime, dict):
                saved_manifest_runtime = dict(saved_manifest_runtime)
                if "torch" in saved_manifest_runtime:
                    saved_manifest_runtime["torch"] = str(
                        saved_manifest_runtime["torch"]
                    )
                saved_manifest_provenance["runtime"] = saved_manifest_runtime
            manifest["provenance"] = saved_manifest_provenance
        manifest["current_runtime"] = current_provenance["runtime"]
        manifest["current_release"] = release_contract()
        manifest["resume_events"] = list(manifest.get("resume_events", [])) + [{
            "source_checkpoint": str(Path(args.resume).resolve()),
            "source_checkpoint_schema": int(
                resume_checkpoint["checkpoint_schema_version"]
            ),
            "resumed_from_completed_steps": int(resume_checkpoint["completed_steps"]),
            "new_total_target_steps": args.steps,
            "new_stage2_gate_deadline_steps": tcfg.resolved_max_steps,
            "new_absolute_max_steps": tcfg.absolute_max_steps,
            "bitwise_physical_resume_capable": bool(
                resume_checkpoint.get("checkpoint_schema_version", 0) >= 3
            ),
            "current_code_sha256": current_provenance["code_sha256"],
            "code_hash_match": (
                manifest.get("provenance", {}).get("code_sha256")
                == current_provenance["code_sha256"]
            ),
        }]
        if external_stage2_evidence is not None:
            manifest["stage2_external_evidence"] = {
                "certificate_sha256": external_stage2_evidence_sha256,
                "validated_summary": external_stage2_evidence,
                "application_policy": (
                    "sole_improvement_blocker_only_v1"
                ),
            }
        exact_reference = manifest.get("exact_sector_reference")
        initial_exact_sector_model = manifest.get("initialized_model_exact_sector")
    initialization_source_counts = {}
    for source in sampler.initialization_sources:
        initialization_source_counts[source] = (
            initialization_source_counts.get(source, 0) + 1
        )
    local_sampler_runtime = {
        "rank": int(context.rank),
        "proposal_mixture": sampler.proposal_mixture.as_dict(),
        "initialization_sources": sampler.initialization_sources.copy(),
        "initialization_source_counts": initialization_source_counts,
    }
    sampler_runtimes = context.all_gather_object(local_sampler_runtime)
    if context.world_size == 1:
        manifest["sampler_runtime_configuration"] = {
            key: value
            for key, value in local_sampler_runtime.items()
            if key != "rank"
        }
    else:
        manifest["sampler_runtime_configuration"] = {
            "proposal_mixture": sampler.proposal_mixture.as_dict(),
            "rank_partitions": sampler_runtimes,
        }
    run_rank0_action(
        context,
        lambda: write_strict_json(
            out_dir / "run_manifest.json", manifest
        ),
        phase="write_run_manifest",
    )

    if context.is_primary:
        print(strict_json_dumps(manifest))
    if resume_checkpoint is None:
        run_coordinated_rank_local(
            context,
            sampler.warmup,
            phase="initial_sampler_warmup",
        )
        history = []
        start_step = 0
        elapsed_offset = 0.0
    else:
        history = list(resume_checkpoint["history"])
        start_step = int(resume_checkpoint["completed_steps"])
        elapsed_offset = float(history[-1]["elapsed"]) if history else 0.0
    start = time.time()
    current_stage = 1
    previous_stage = None
    stage1_reference = None
    stage1_reset_start = global_sampler_gate_view(
        sampler, context
    ).stats.chain_resets
    stage2_start = None
    stage2_start_step = None
    stage2_reset_start = None
    stage2_audit_start = None
    latest_stage1_gate = None
    latest_stage2_gate = None
    latest_mcmc_diagnostics = None
    latest_mcmc_diagnostic_step = None
    last_physical_variance_audit = None
    if resume_checkpoint is not None:
        restored = resume_checkpoint["training_state"]
        current_stage = int(restored["current_stage"])
        previous_stage = int(restored.get("previous_stage", current_stage))
        stage1_reference = restored["stage1_reference"]
        stage1_reset_start = int(restored["stage1_reset_start"])
        stage2_start = restored["stage2_start"]
        stage2_start_step = restored["stage2_start_step"]
        stage2_reset_start = restored["stage2_reset_start"]
        stage2_audit_start = restored["stage2_audit_start"]
        latest_stage1_gate = restored["latest_stage1_gate"]
        latest_stage2_gate = restored["latest_stage2_gate"]
        latest_mcmc_diagnostics = restored["latest_mcmc_diagnostics"]
        latest_mcmc_diagnostic_step = restored["latest_mcmc_diagnostic_step"]
        last_physical_variance_audit = restored.get(
            "last_physical_variance_audit"
        )
        rng_state = resume_checkpoint["rng_state"]
        random.setstate(rng_state["python"])
        numpy_rng_state = rng_state["numpy"]
        if isinstance(numpy_rng_state, dict):
            numpy_rng_state = decode_numpy_rng_state(numpy_rng_state)
        np.random.set_state(numpy_rng_state)
        torch.set_rng_state(rng_state["torch_cpu"].cpu())
        if device.type == "cuda" and rng_state["torch_cuda"] is not None:
            if context.enabled:
                torch.cuda.set_rng_state(
                    rng_state["torch_cuda"].cpu(), device=device
                )
            else:
                torch.cuda.set_rng_state_all(
                    [state.cpu() for state in rng_state["torch_cuda"]]
                )

    termination_request: dict[str, int | None] = {"signal": None}

    def request_safe_checkpoint(signum, _frame):
        termination_request["signal"] = int(signum)

    for signal_name in ("SIGUSR1", "SIGTERM", "SIGINT"):
        if hasattr(signal, signal_name):
            signal.signal(getattr(signal, signal_name), request_safe_checkpoint)

    def write_training_checkpoint(
        completed_steps: int,
        run_status: dict[str, object] | None = None,
        *,
        filename: str = "checkpoint.pt",
    ):
        checkpoint = {
            "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
            "completed_steps": completed_steps,
            "model": model.state_dict(),
            "model_parameter_version": model.parameter_version,
            "optimizer": optimizer.state_dict(),
            "optimizer_stability": optimizer_stability.state_dict(),
            "sampler": sampler.state_dict(),
            "local_energy_estimator": estimator.state_dict(),
            "residual_controller": residual_controller.state_dict(),
            "gradient_audit_controller": gradient_audit_controller.state_dict(),
            "numerical_events": numerical_events.state_dict(),
            "fixed_calibration_configs": calibration.detach().cpu(),
            "training_state": {
                "current_stage": current_stage,
                "previous_stage": previous_stage,
                "stage1_reference": stage1_reference,
                "stage1_reset_start": stage1_reset_start,
                "stage2_start": stage2_start,
                "stage2_start_step": stage2_start_step,
                "stage2_reset_start": stage2_reset_start,
                "stage2_audit_start": stage2_audit_start,
                "latest_stage1_gate": latest_stage1_gate,
                "latest_stage2_gate": latest_stage2_gate,
                "latest_mcmc_diagnostics": latest_mcmc_diagnostics,
                "latest_mcmc_diagnostic_step": latest_mcmc_diagnostic_step,
                "last_physical_variance_audit": last_physical_variance_audit,
            },
            "rng_state": {
                "python": random.getstate(),
                "numpy": encode_numpy_rng_state(np.random.get_state()),
                "torch_cpu": torch.get_rng_state(),
                "torch_cuda": (
                    torch.cuda.get_rng_state(device).cpu()
                    if context.enabled and device.type == "cuda"
                    else torch.cuda.get_rng_state_all()
                    if torch.cuda.is_available()
                    else None
                ),
            },
            "manifest": manifest,
            "history": history,
            "run_status": run_status or {
                "status": "running",
                "production_qualified": False,
                "completed_steps": completed_steps,
                "target_steps": args.steps,
                "max_steps": tcfg.resolved_max_steps,
                "stage2_gate_deadline_steps": tcfg.resolved_max_steps,
                "absolute_max_steps": tcfg.absolute_max_steps,
                "blocking_reasons": ["training_in_progress"],
            },
        }
        checkpoint_path = out_dir / filename
        if context.enabled:
            rank_state = {
                "sampler": checkpoint.pop("sampler"),
                "local_energy_estimator": checkpoint.pop(
                    "local_energy_estimator"
                ),
                "rng_state": checkpoint.pop("rng_state"),
            }
            save_rank_complete_checkpoint(
                checkpoint_path,
                context=context,
                shared_state=checkpoint,
                rank_state=rank_state,
                global_chains=scfg.num_chains,
                local_chain_start=local_chain_start,
                local_chain_count=local_chain_count,
                completed_steps=completed_steps,
                model_parameter_version=model.parameter_version,
                release_id=RELEASE_ID,
                source_sha256=current_provenance["code_sha256"],
                save_reason=f"formal_training:{filename}",
                metadata=(
                    {
                        "checkpoint_filename": filename,
                        "output_directory": str(out_dir.resolve()),
                    }
                    if context.is_primary
                    else None
                ),
                allow_replace=True,
            )
        else:
            checkpoint_tmp = checkpoint_path.with_name(
                checkpoint_path.name + ".tmp"
            )
            torch.save(checkpoint, checkpoint_tmp)
            os.replace(checkpoint_tmp, checkpoint_path)

    def stop_for_failed_sampler_recovery(
        *,
        gate_name: str,
        gate_report: dict[str, object],
        recovery_report: dict[str, object],
    ) -> None:
        """Persist a resumable, fail-closed termination at a stage boundary."""

        numerical_events.record(
            "SAMPLER_MIXING_RECOVERY_FAILED",
            step=len(history),
            severity="qualification",
            details={
                "gate": gate_name,
                "gate_report": gate_report,
                "recovery": recovery_report.get("recovery"),
            },
        )
        blocked_health = evaluate_sampler_health(
            recovery_report,
            diagnostic_age_steps=0,
            expected_parameter_version=model.parameter_version,
            sampler_cfg=scfg,
            training_cfg=tcfg,
        )
        blocked_health["fixed_target_convergence_verified"] = False
        blocked_health["sampler_health_ok"] = False
        unavailable = list(
            blocked_health.get("unavailable_sampler_evidence", [])
        )
        unavailable.append("sustained_convergence_patience_not_met")
        blocked_health["unavailable_sampler_evidence"] = list(
            dict.fromkeys(unavailable)
        )
        blocked_probe = dict(recovery_report)
        blocked_probe["production_health"] = blocked_health
        blocked_probe["termination_context"] = {
            "status": "sampler_blocked",
            "gate": gate_name,
            "energy_measured": False,
            "physical_variance_measured": False,
            "reason": "sustained_fixed_target_convergence_not_verified",
        }
        write_primary_json(
            out_dir / "final_fixed_target_diagnostics.json",
            blocked_probe,
            phase="write_blocked_fixed_target_diagnostics",
        )
        blocked_status = build_run_status(
            completed_steps=len(history),
            target_steps=args.steps,
            current_stage=current_stage,
            training_cfg=tcfg,
            latest_stage1_gate=latest_stage1_gate,
            latest_stage2_gate=latest_stage2_gate,
            history=history,
            preflight_verified=preflight_verified,
            final_sampler_health=blocked_health,
            final_sampling_adaptation=recovery_report.get("adaptation"),
            gradient_audit_state=gradient_audit_controller.state_dict(),
            numerical_event_summary=numerical_events.as_dict(),
        )
        blocked_status["status"] = "sampler_blocked"
        blocked_status["production_qualified"] = False
        blocking_reasons = list(blocked_status["blocking_reasons"])
        if "sampler_mixing_recovery_failed" not in blocking_reasons:
            blocking_reasons.append("sampler_mixing_recovery_failed")
        blocked_status["blocking_reasons"] = blocking_reasons
        blocked_status["sampler_mixing_recovery"] = recovery_report[
            "recovery"
        ]
        write_training_checkpoint(len(history), blocked_status)
        write_primary_json(
            out_dir / "history.json",
            history,
            phase="write_blocked_history",
        )
        write_primary_json(
            out_dir / "numerical_events.json",
            numerical_events.as_dict(),
            phase="write_blocked_numerical_events",
        )
        write_primary_json(
            out_dir / "run_summary.json",
            blocked_status,
            phase="write_blocked_run_summary",
        )
        if context.is_primary:
            print(strict_json_dumps(blocked_status))

    pending_external_stage_transition = None
    if external_stage2_evidence is not None:
        if current_stage != 2:
            raise ValueError(
                "paired Stage-2 evidence requires a checkpoint currently in Stage 2"
            )
        latest_stage2_gate = apply_external_stage2_evidence_to_gate(
            latest_stage2_gate, external_stage2_evidence
        )
        current_stage = 3
        pending_external_stage_transition = {
            "from": 2,
            "to": 3,
            "gate_passed": True,
            "gate_required": tcfg.require_stage3_gate,
            "transition_source": "external_frozen_ablation_evidence",
            "external_paired_evidence": external_stage2_evidence,
        }
        write_primary_json(
            out_dir / "run_manifest.json",
            manifest,
            phase="write_external_evidence_manifest",
        )
        write_training_checkpoint(
            len(history), filename="checkpoint_stage2_complete.pt"
        )

    for step in range(start_step, tcfg.absolute_max_steps):
        # A scheduler signal can checkpoint immediately after the Stage-2
        # deadline row but before the normal end-of-iteration break.  Enforce
        # the deadline again at loop entry so requeue/resume cannot grant an
        # extra post-deadline gate attempt or optimizer update.
        if step >= tcfg.resolved_max_steps and current_stage < 3:
            break
        step_cost = StepCostLedger(device)
        step_event_start = numerical_events.total_events
        stage_transition = pending_external_stage_transition
        pending_external_stage_transition = None
        mcmc_diagnostics = None
        if tcfg.mcmc_diagnostic_sweeps > 0 and (
            (step + 1) % tcfg.mcmc_diagnostic_every == 0
            or step + 1 == tcfg.resolved_max_steps
        ):
            mcmc_diagnostics = run_global_diagnostic_control_step(
                sampler,
                context,
                global_chains=scfg.num_chains,
                local_chain_start=local_chain_start,
                num_sweeps=tcfg.mcmc_diagnostic_sweeps,
                min_draws=tcfg.mcmc_diagnostic_min_draws,
                cost_ledger=step_cost,
            )
            latest_mcmc_diagnostics = mcmc_diagnostics
            latest_mcmc_diagnostic_step = step + 1
        diagnostic_age_steps = (
            None if latest_mcmc_diagnostic_step is None
            else step + 1 - latest_mcmc_diagnostic_step
        )

        if current_stage == 1 and step >= stage1_min_steps:
            stage1_sampler_gate_view = global_sampler_gate_view(
                sampler, context
            )
            latest_stage1_gate = run_rank0_decision(
                context,
                lambda: evaluate_stage1_gate(
                    history,
                    stage1_sampler_gate_view,
                    stage1_reset_start,
                    latest_mcmc_diagnostics,
                    diagnostic_age_steps,
                    model.parameter_version,
                    hcfg.n_sites,
                    scfg,
                    tcfg,
                ),
                phase=f"step_{step + 1}_stage1_gate",
            )
            if (
                scfg.mixing_recovery_enabled
                and mcmc_diagnostics is not None
                and gate_requires_sampler_recovery(latest_stage1_gate)
            ):
                mcmc_diagnostics = run_sampler_mixing_recovery(
                    sampler,
                    cost_ledger=step_cost,
                    context=context,
                    global_chains=scfg.num_chains,
                    local_chain_start=local_chain_start,
                )
                latest_mcmc_diagnostics = mcmc_diagnostics
                latest_mcmc_diagnostic_step = step + 1
                diagnostic_age_steps = 0
                recovered_stage1_sampler_view = global_sampler_gate_view(
                    sampler, context
                )
                latest_stage1_gate = run_rank0_decision(
                    context,
                    lambda: evaluate_stage1_gate(
                        history,
                        recovered_stage1_sampler_view,
                        stage1_reset_start,
                        latest_mcmc_diagnostics,
                        diagnostic_age_steps,
                        model.parameter_version,
                        hcfg.n_sites,
                        scfg,
                        tcfg,
                    ),
                    phase=f"step_{step + 1}_stage1_gate_after_recovery",
                )
                latest_stage1_gate["sampler_mixing_recovery"] = (
                    mcmc_diagnostics["recovery"]
                )
                if (
                    not bool(
                        mcmc_diagnostics["recovery"]["converged"]
                    )
                    or not bool(
                        latest_stage1_gate.get("sampler_health_ok", False)
                    )
                ):
                    stop_for_failed_sampler_recovery(
                        gate_name="stage1_to_stage2",
                        gate_report=latest_stage1_gate,
                        recovery_report=mcmc_diagnostics,
                    )
                    return
            if latest_stage1_gate["passed"] or not tcfg.require_stage2_gate:
                stage2_initialization = run_coordinated_rank_local(
                    context,
                    lambda: stage2_initialization_diagnostics(model),
                    phase=f"step_{step + 1}_stage2_initialization",
                )
                if not stage2_initialization["safe"]:
                    raise RuntimeError(
                        "unsafe Stage 2 initialization: NSA outputs must be zero, "
                        "finite, and paired with nonzero V factors"
                    )
                stage1_reference = summarize_stage(
                    history, 1, tcfg.stage_gate_window
                )
                stage2_start = sampler_counter_snapshot(
                    global_sampler_gate_view(sampler, context)
                )
                stage2_audit_start = global_audit_snapshot(
                    estimator, context
                )
                estimator.clear_recent_audits()
                stage2_reset_start = global_sampler_gate_view(
                    sampler, context
                ).stats.chain_resets
                stage2_start_step = step
                current_stage = 2
                stage_transition = {
                    "from": 1,
                    "to": 2,
                    "gate_passed": latest_stage1_gate["passed"],
                    "gate_required": tcfg.require_stage2_gate,
                    "nsa_initialization": stage2_initialization,
                }
                # The boundary checkpoint is already in the next-stage control
                # state, but precedes its first optimizer update.  Resuming it
                # therefore cannot repeat the gate transition or reset the
                # reference snapshots a second time.
                write_training_checkpoint(
                    len(history), filename="checkpoint_stage1_complete.pt"
                )
        stage2_age_steps = (
            None if stage2_start_step is None else step - stage2_start_step
        )
        if (
            current_stage == 2
            and stage2_age_steps is not None
            and stage2_age_steps >= stage2_min_steps
        ):
            assert stage2_reset_start is not None and stage2_audit_start is not None
            stage2_sampler_gate_view = global_sampler_gate_view(
                sampler, context
            )
            stage2_estimator_gate_view = global_audit_gate_view(
                estimator, context
            )
            latest_stage2_gate = run_rank0_decision(
                context,
                lambda: evaluate_stage2_gate(
                    stage1_reference,
                    history,
                    stage2_sampler_gate_view,
                    stage2_start,
                    stage2_estimator_gate_view,
                    stage2_audit_start,
                    latest_mcmc_diagnostics,
                    diagnostic_age_steps,
                    model.parameter_version,
                    stage2_reset_start,
                    stage2_age_steps >= tcfg.stage2_exact_steps,
                    scfg,
                    tcfg,
                ),
                phase=f"step_{step + 1}_stage2_gate",
            )
            if (
                scfg.mixing_recovery_enabled
                and mcmc_diagnostics is not None
                and gate_requires_sampler_recovery(latest_stage2_gate)
            ):
                mcmc_diagnostics = run_sampler_mixing_recovery(
                    sampler,
                    cost_ledger=step_cost,
                    context=context,
                    global_chains=scfg.num_chains,
                    local_chain_start=local_chain_start,
                )
                latest_mcmc_diagnostics = mcmc_diagnostics
                latest_mcmc_diagnostic_step = step + 1
                diagnostic_age_steps = 0
                recovered_stage2_sampler_view = global_sampler_gate_view(
                    sampler, context
                )
                recovered_stage2_estimator_view = global_audit_gate_view(
                    estimator, context
                )
                latest_stage2_gate = run_rank0_decision(
                    context,
                    lambda: evaluate_stage2_gate(
                        stage1_reference,
                        history,
                        recovered_stage2_sampler_view,
                        stage2_start,
                        recovered_stage2_estimator_view,
                        stage2_audit_start,
                        latest_mcmc_diagnostics,
                        diagnostic_age_steps,
                        model.parameter_version,
                        stage2_reset_start,
                        stage2_age_steps >= tcfg.stage2_exact_steps,
                        scfg,
                        tcfg,
                    ),
                    phase=f"step_{step + 1}_stage2_gate_after_recovery",
                )
                latest_stage2_gate["sampler_mixing_recovery"] = (
                    mcmc_diagnostics["recovery"]
                )
                if (
                    not bool(
                        mcmc_diagnostics["recovery"]["converged"]
                    )
                    or not bool(
                        latest_stage2_gate.get("sampler_health_ok", False)
                    )
                ):
                    stop_for_failed_sampler_recovery(
                        gate_name="stage2_to_stage3",
                        gate_report=latest_stage2_gate,
                        recovery_report=mcmc_diagnostics,
                    )
                    return
            latest_stage2_gate["evaluated_parameter_version"] = int(
                model.parameter_version
            )
            latest_stage2_gate["evaluated_completed_steps"] = len(history)
            if (
                latest_stage2_gate.get("blocking_criteria")
                == ["improvement_ok"]
            ):
                # Preserve the exact pre-update state whose non-improvement
                # gate checks just passed.  A post-update deadline checkpoint
                # must never reuse this gate because its route/sampler/audit
                # state belongs to a different parameter version.
                write_training_checkpoint(
                    len(history),
                    filename="checkpoint_stage2_evidence_candidate.pt",
                )
            if latest_stage2_gate["passed"] or not tcfg.require_stage3_gate:
                current_stage = 3
                stage_transition = {
                    "from": 2,
                    "to": 3,
                    "gate_passed": latest_stage2_gate["passed"],
                    "gate_required": tcfg.require_stage3_gate,
                }
                write_training_checkpoint(
                    len(history), filename="checkpoint_stage2_complete.pt"
                )
        stage = current_stage
        stage2_age_steps = (
            None if stage2_start_step is None else step - stage2_start_step
        )
        stage2_exact_window_active = bool(
            stage == 2
            and stage2_age_steps is not None
            and stage2_age_steps < tcfg.stage2_exact_steps
        )
        current_residual_samples = residual_controller.current_samples
        estimator.residual_samples = current_residual_samples
        stochastic_residual_requested = bool(
            stage >= 2
            and not tcfg.exact_local_energy
            and not stage2_exact_window_active
            and not residual_controller.force_exact
        )
        set_stage(model, stage)
        if stage != previous_stage:
            optimizer_stage_activation = optimizer_stability.activate_stage(stage)
            set_learning_rates(
                optimizer, tcfg, stage, optimizer_stability.lr_scale
            )
            if stage_transition is not None:
                stage_transition["optimizer_stability_activation"] = (
                    optimizer_stage_activation
                )
            previous_stage = stage
        applied_learning_rates = {
            group["name"]: group["lr"] for group in optimizer.param_groups
        }
        sample_parameter_version = model.parameter_version
        sampling_sweeps_between = sampler.sweep_controller.current_sweeps
        sample_batch = run_coordinated_rank_local(
            context,
            lambda: sampler.collect_with_chain_ids(
                local_batch_size, cost_ledger=step_cost
            ),
            phase=f"step_{step + 1}_sample_collection",
        )
        configs = sample_batch.configs
        global_configs = (
            configs
            if context.world_size == 1
            else all_gather_equal_tensor(configs, context)
        )
        gradient_audit_report = None
        previous_gradient_audit = gradient_audit_controller.last_report
        gradient_audit_contract_matches = bool(
            not gradient_audit_controller.required
            or (
                isinstance(previous_gradient_audit, dict)
                and previous_gradient_audit.get("stage") == stage
                and previous_gradient_audit.get("residual_samples")
                == current_residual_samples
            )
        )
        if (
            stochastic_residual_requested
            and (
                gradient_audit_controller.should_audit(step + 1)
                or not gradient_audit_contract_matches
            )
        ):
            def perform_gradient_audit():
                try:
                    return audit_stochastic_local_energy_gradient(
                        model,
                        sampler,
                        global_configs,
                        tcfg,
                        residual_samples=current_residual_samples,
                        seed=args.seed + 10_000_019 * (step + 1),
                        cost_ledger=step_cost,
                    )
                except Exception as error:
                    return {
                        "passed": False,
                        "blocking_criteria": [
                            "gradient_audit_exception"
                        ],
                        "exception_type": type(error).__name__,
                        "exception_message": str(error),
                    }

            gradient_audit_report = run_rank0_decision(
                context,
                perform_gradient_audit,
                phase=f"step_{step + 1}_gradient_audit",
            )
            gradient_audit_report.update({
                "stage": stage,
                "residual_samples": current_residual_samples,
                "parameter_version": sample_parameter_version,
            })
            gradient_audit_controller.observe(step + 1, gradient_audit_report)
            if not bool(gradient_audit_report.get("passed", False)):
                numerical_events.record(
                    "GRADIENT_AUDIT_FAILURE",
                    step=step + 1,
                    severity="fallback",
                    details=gradient_audit_report,
                )
                write_primary_json(
                    out_dir / "numerical_events.json",
                    numerical_events.as_dict(),
                    phase=f"write_gradient_audit_event_{step + 1}",
                )
        current_gradient_audit = gradient_audit_controller.last_report
        gradient_audit_contract_matches = bool(
            not gradient_audit_controller.required
            or (
                isinstance(current_gradient_audit, dict)
                and current_gradient_audit.get("stage") == stage
                and current_gradient_audit.get("residual_samples")
                == current_residual_samples
            )
        )
        stochastic_gradient_authorized = bool(
            stochastic_residual_requested
            and gradient_audit_controller.authorized(step + 1)
            and gradient_audit_contract_matches
        )
        estimator.exact = bool(
            stage != 1 and not stochastic_gradient_authorized
        )
        local_energy_mode = (
            "configured_exact"
            if tcfg.exact_local_energy
            else "stage1_zero_residual_exact_equivalent"
            if stage == 1
            else "stage2_exact_correctness_window"
            if stage2_exact_window_active
            else "adaptive_exact_cost_fallback"
            if residual_controller.force_exact
            else "stochastic_residual_gradient_qualified"
            if stochastic_gradient_authorized
            else "gradient_audit_exact_fallback"
        )
        estimator_counter_start = estimator.counter_snapshot()
        local_energy = run_coordinated_rank_local(
            context,
            lambda: estimator.estimate(
                configs, cost_ledger=step_cost
            ).detach(),
            phase=f"step_{step + 1}_local_energy",
        )
        global_energy_batch = globalize_chain_batch(
            local_energy,
            sample_batch.chain_ids,
            context,
            global_chains=scfg.num_chains,
            local_chain_start=local_chain_start,
            local_chain_count=local_chain_count,
        )
        global_local_energy = global_energy_batch.values
        global_chain_ids = global_energy_batch.chain_ids
        batch_chain_counts = torch.bincount(
            global_chain_ids, minlength=scfg.num_chains
        )
        energy_diagnostics = energy_batch_diagnostics(
            global_local_energy, global_chain_ids
        )
        if not energy_diagnostics["batch_energy_finite"]:
            numerical_events.record(
                "LOCAL_ENERGY_NONFINITE",
                step=step + 1,
                severity="fatal",
                details=energy_diagnostics,
            )
            write_primary_json(
                out_dir / "numerical_events.json",
                numerical_events.as_dict(),
                phase=f"write_nonfinite_energy_event_{step + 1}",
            )
            raise FloatingPointError(
                f"non-finite local energy at step {step}: "
                f"{energy_diagnostics['nonfinite_local_energy_count']} samples"
            )
        local_estimator_interval = estimator.interval_diagnostics(
            estimator_counter_start, len(configs)
        )
        interval_totals = global_sum_mapping(
            {
                key: value
                for key, value in local_estimator_interval.items()
                if key
                not in {
                    "step_exact_fallback_fraction",
                    "local_reference_degraded",
                }
            },
            context,
        )
        estimator_interval = {
            key: int(value)
            for key, value in interval_totals.items()
        }
        estimator_interval["step_exact_fallback_fraction"] = (
            estimator_interval[
                "step_exact_local_energy_fallbacks"
            ]
            / global_energy_batch.global_sample_count
        )
        estimator_interval["local_reference_degraded"] = bool(
            estimator_interval["step_exact_fallback_fraction"] > 0.25
        )
        reported_local_energy = global_local_energy
        energy_evidence_mode = local_energy_mode
        if estimator_interval["step_exact_local_energy_fallbacks"] > 0:
            numerical_events.record(
                "LOCAL_ENERGY_EXACT_FALLBACK",
                step=step + 1,
                severity="fallback",
                details={
                    "count": estimator_interval[
                        "step_exact_local_energy_fallbacks"
                    ],
                    "fraction": estimator_interval[
                        "step_exact_fallback_fraction"
                    ],
                },
            )
        raw_estimator_variance = exact_physical_variance(
            global_local_energy
        )
        raw_estimator_variance_value = raw_estimator_variance.get(
            "physical_variance_estimate"
        )
        physical_variance_source = "unavailable"
        physical_variance_report: dict[str, object]
        if estimator.exact or stage == 1:
            physical_variance_report = dict(raw_estimator_variance)
            physical_variance_source = (
                "stage1_zero_residual_exact_equivalent"
                if stage == 1 else "exact_local_energy"
            )
        else:
            physical_variance_audit_due = bool(
                tcfg.t_star_energy_tolerance_per_site is not None
                or last_physical_variance_audit is None
                or step + 1
                - int(last_physical_variance_audit.get("step", 0))
                >= tcfg.physical_variance_audit_every
            )
            if physical_variance_audit_due:
                replica_estimator = _make_audit_local_energy_estimator(
                    model,
                    sampler,
                    tcfg,
                    residual_samples=current_residual_samples,
                    exact=False,
                    seed=args.seed + 20_000_033 * (step + 1),
                )
                def estimate_variance_replica():
                    with step_cost.measure("physical_variance_replica"):
                        return replica_estimator.estimate(configs)

                replica_energy = run_coordinated_rank_local(
                    context,
                    estimate_variance_replica,
                    phase=f"step_{step + 1}_variance_replica",
                )
                (
                    global_replica_first,
                    global_replica_second,
                ) = globalize_paired_values(
                    local_energy, replica_energy, context
                )
                physical_variance_report = double_replica_variance(
                    global_replica_first, global_replica_second
                )
                if bool(physical_variance_report.get("finite", False)):
                    reported_local_energy = 0.5 * (
                        global_replica_first + global_replica_second
                    )
                    energy_evidence_mode = "independent_double_replica_mean"
                physical_variance_report.update({
                    "step": step + 1,
                    "parameter_version": sample_parameter_version,
                    "replica_exact_fallbacks": (
                        replica_estimator.num_exact_fallbacks
                    ),
                })
                physical_variance_source = "independent_double_replica"
                if not bool(
                    physical_variance_report.get(
                        "physical_variance_available", False
                    )
                ):
                    failed_replica_report = dict(physical_variance_report)
                    exact_variance_estimator = (
                        _make_audit_local_energy_estimator(
                            model,
                            sampler,
                            tcfg,
                            residual_samples=current_residual_samples,
                            exact=True,
                            seed=args.seed + 25_000_039 * (step + 1),
                        )
                    )
                    def estimate_exact_variance_fallback():
                        with step_cost.measure(
                            "physical_variance_exact_fallback"
                        ):
                            return exact_variance_estimator.estimate(
                                configs
                            )

                    exact_variance_energy = run_coordinated_rank_local(
                        context,
                        estimate_exact_variance_fallback,
                        phase=(
                            f"step_{step + 1}_variance_exact_fallback"
                        ),
                    )
                    exact_variance_energy = globalize_chain_batch(
                        exact_variance_energy,
                        sample_batch.chain_ids,
                        context,
                        global_chains=scfg.num_chains,
                        local_chain_start=local_chain_start,
                        local_chain_count=local_chain_count,
                    ).values
                    physical_variance_report = exact_physical_variance(
                        exact_variance_energy
                    )
                    physical_variance_report.update({
                        "step": step + 1,
                        "parameter_version": sample_parameter_version,
                        "double_replica_audit": failed_replica_report,
                    })
                    reported_local_energy = exact_variance_energy
                    energy_evidence_mode = (
                        "double_replica_unavailable_exact_fallback"
                    )
                    physical_variance_source = (
                        "double_replica_unavailable_exact_fallback"
                    )
                    numerical_events.record(
                        "PHYSICAL_VARIANCE_EXACT_FALLBACK",
                        step=step + 1,
                        severity="fallback",
                        details=failed_replica_report,
                    )
                    write_primary_json(
                        out_dir / "numerical_events.json",
                        numerical_events.as_dict(),
                        phase=(
                            f"write_variance_fallback_event_{step + 1}"
                        ),
                    )
                last_physical_variance_audit = dict(
                    physical_variance_report
                )
            else:
                last_step = int(last_physical_variance_audit["step"])
                physical_variance_report = {
                    "sample_count": int(len(configs)),
                    "finite": True,
                    "physical_variance_raw": None,
                    "physical_variance_estimate": None,
                    "physical_variance_available": False,
                    "inner_variance_estimate": None,
                    "last_audit_step": last_step,
                    "audit_age_steps": step + 1 - last_step,
                    "reason": "not_scheduled_for_current_parameter_version",
                }
                physical_variance_source = "not_measured_this_step"
        reported_energy_diagnostics = energy_batch_diagnostics(
            reported_local_energy, global_chain_ids
        )
        reported_energy_standard_error = reported_energy_diagnostics[
            "energy_chain_cluster_standard_error"
        ]
        recent_residual_audits = global_recent_audit_report(
            estimator,
            context,
            max_records=residual_controller.audit_window,
        )
        if stage >= 2 and not estimator.exact:
            residual_adaptation = run_rank0_stateful_controller(
                residual_controller,
                context,
                lambda: residual_controller.observe(
                    recent_residual_audits,
                    typical_connected_terms=(
                        estimator_interval["step_connected_terms"]
                        / global_energy_batch.global_sample_count
                    ),
                ),
                phase=f"step_{step + 1}_residual_controller",
            )
        else:
            residual_adaptation = {
                "enabled": residual_controller.enabled,
                "previous_residual_samples": current_residual_samples,
                "next_residual_samples": residual_controller.current_samples,
                "force_exact_local_energy": residual_controller.force_exact,
                "usable_stochastic_audits": recent_residual_audits[
                    "usable_stochastic_audits"
                ],
                "reason": (
                    "configured_exact_local_energy"
                    if tcfg.exact_local_energy
                    else "stage2_exact_correctness_window"
                    if stage2_exact_window_active
                    else "stage1_residual_adaptation_inactive"
                ),
                "saturated_unresolved": residual_controller.saturated_unresolved,
            }
        estimator.residual_samples = residual_controller.current_samples
        def compute_training_logpsi():
            with step_cost.measure("training_logpsi"):
                if (
                    tcfg.deduplicate_training_configs
                    and len(configs) > 1
                ):
                    (
                        unique_training_configs,
                        training_inverse,
                    ) = torch.unique(
                        configs,
                        dim=0,
                        sorted=True,
                        return_inverse=True,
                    )
                    unique_log_psi = model.log_psi_full(
                        unique_training_configs
                    )
                    log_psi = unique_log_psi.index_select(
                        0, training_inverse
                    )
                    unique_count = len(unique_training_configs)
                else:
                    log_psi = model.log_psi_full(configs)
                    unique_count = len(configs)
                return log_psi, unique_count

        log_psi, logpsi_unique_configs = run_coordinated_rank_local(
            context,
            compute_training_logpsi,
            phase=f"step_{step + 1}_training_logpsi",
        )
        if context.world_size == 1:
            loss = vmc_surrogate_loss(local_energy, log_psi)
        else:
            global_energy_mean = global_complex_mean(
                local_energy, context
            )
            loss = run_coordinated_rank_local(
                context,
                lambda: distributed_vmc_local_sum_loss(
                    local_energy,
                    log_psi,
                    context,
                    global_energy_mean=global_energy_mean,
                ),
                phase=f"step_{step + 1}_training_loss",
            )
        loss_finite = bool(torch.isfinite(loss))
        if any_rank_failed(not loss_finite, context):
            numerical_events.record(
                "VMC_LOSS_NONFINITE",
                step=step + 1,
                severity="fatal",
                details={"loss": float(loss.detach())},
            )
            write_primary_json(
                out_dir / "numerical_events.json",
                numerical_events.as_dict(),
                phase=f"write_nonfinite_loss_event_{step + 1}",
            )
            raise FloatingPointError(f"non-finite VMC loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        backward_error = None
        with step_cost.measure("backward"):
            try:
                loss.backward()
            except Exception as error:
                backward_error = error
        if any_rank_failed(backward_error is not None, context):
            backward_errors = context.all_gather_object(
                None
                if backward_error is None
                else f"{type(backward_error).__name__}: {backward_error}"
            )
            raise RuntimeError(
                f"distributed backward failed: {backward_errors}"
            )
        gradient_sync = (
            synchronize_gradients(
                model,
                local_sample_count=len(configs),
                context=context,
            )
            if context.enabled
            else None
        )
        gradient_group_diagnostics = optimizer_gradient_group_diagnostics(
            optimizer
        )
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
        if not torch.isfinite(grad_norm):
            numerical_events.record(
                "GRADIENT_NONFINITE",
                step=step + 1,
                severity="fatal",
                details={"gradient_norm": float(grad_norm.detach())},
            )
            write_primary_json(
                out_dir / "numerical_events.json",
                numerical_events.as_dict(),
                phase=f"write_nonfinite_gradient_event_{step + 1}",
            )
            raise FloatingPointError(f"non-finite gradient at step {step}")
        if context.world_size == 1:
            loss_value = float(loss.detach())
        else:
            if gradient_sync is None:
                raise RuntimeError(
                    "multi-rank loss requires synchronized gradients"
                )
            loss_total = global_sum_mapping(
                {"loss_sum": float(loss.detach())}, context
            )["loss_sum"]
            loss_value = loss_total / gradient_sync.global_sample_count
        parameter_group_snapshot = snapshot_optimizer_parameter_groups(
            optimizer
        )
        def apply_optimizer_step():
            with step_cost.measure("optimizer"):
                optimizer.step()

        run_coordinated_rank_local(
            context,
            apply_optimizer_step,
            phase=f"step_{step + 1}_optimizer_step",
        )
        parameter_update_diagnostics = optimizer_parameter_update_diagnostics(
            optimizer, parameter_group_snapshot
        )
        if not parameter_update_diagnostics["finite"]:
            numerical_events.record(
                "PARAMETER_UPDATE_NONFINITE",
                step=step + 1,
                severity="fatal",
                details=parameter_update_diagnostics,
            )
            write_primary_json(
                out_dir / "numerical_events.json",
                numerical_events.as_dict(),
                phase=f"write_nonfinite_update_event_{step + 1}",
            )
            raise FloatingPointError(
                f"non-finite optimizer parameter update at step {step}"
            )
        model.increment_parameter_version()
        def rebuild_sampler_cache():
            with step_cost.measure("cache_rebuild_and_rejuvenation"):
                return sampler.rebuild_after_parameter_update(calibration)

        local_post_update_diagnostics = run_coordinated_rank_local(
            context,
            rebuild_sampler_cache,
            phase=f"step_{step + 1}_cache_rebuild",
        )
        post_update_diagnostics = global_post_update_diagnostics(
            local_post_update_diagnostics,
            context,
            local_chain_start=local_chain_start,
        )
        optimizer_stability_diagnostics = run_rank0_stateful_controller(
            optimizer_stability,
            context,
            lambda: optimizer_stability.observe(
                stage=stage,
                gradient_was_clipped=bool(
                    grad_norm > tcfg.grad_clip
                ),
                gradient_norm=float(grad_norm.detach()),
                estimator_variance=(
                    None
                    if raw_estimator_variance_value is None
                    else float(raw_estimator_variance_value)
                ),
                post_update_diagnostics=post_update_diagnostics,
            ),
            phase=f"step_{step + 1}_optimizer_stability",
        )
        model_consistency = assert_module_state_consistent(
            model, context, atol=0.0, rtol=0.0
        )
        if optimizer_stability_diagnostics["backoff_applied"]:
            set_learning_rates(
                optimizer, tcfg, stage, optimizer_stability.lr_scale
            )
        if optimizer_stability_diagnostics["optimizer_stability_saturated"]:
            numerical_events.record(
                "OPTIMIZER_STABILITY_SATURATED",
                step=step + 1,
                severity="qualification",
                details=optimizer_stability_diagnostics,
            )
        if residual_adaptation.get("saturated_unresolved", False):
            numerical_events.record(
                "RESIDUAL_SAMPLING_SATURATED",
                step=step + 1,
                severity="qualification",
                details=residual_adaptation,
            )
        if post_update_diagnostics.get("reason") == "support_reset_full_warmup":
            numerical_events.record(
                "SUPPORT_RESET",
                step=step + 1,
                severity="qualification",
                details=post_update_diagnostics,
            )
        next_learning_rates = {
            group["name"]: group["lr"] for group in optimizer.param_groups
        }

        energy = float(reported_local_energy.real.mean())
        variance_value = physical_variance_report.get(
            "physical_variance_estimate"
        )
        variance = None if variance_value is None else float(variance_value)
        imaginary_energy = float(reported_local_energy.imag.mean())
        imaginary_variance = float(
            reported_local_energy.imag.var(unbiased=False)
        )
        grad_norm_value = float(grad_norm.detach())
        grad_scale = min(1.0, tcfg.grad_clip / max(grad_norm_value, 1e-30))
        route_diagnostics = model.route_diagnostics()
        audit_diagnostics = global_audit_gate_view(
            estimator, context
        ).audit_summary_since()
        step_cost_diagnostics = step_cost.as_dict()
        distributed_step_costs = context.all_gather_object(
            step_cost_diagnostics
        )
        sampler_diagnostics = global_sampler_diagnostics(
            sampler, context
        )
        estimator_counters = global_sum_mapping(
            estimator.counter_snapshot(), context
        )
        distributed_move_cache = context.all_gather_object(
            sampler.move_cache.diagnostics()
        )
        global_logpsi_unique_configs = int(
            len(torch.unique(global_configs, dim=0, sorted=True))
        )
        sampler_health = evaluate_sampler_health(
            latest_mcmc_diagnostics,
            diagnostic_age_steps,
            sample_parameter_version,
            scfg,
            tcfg,
        )
        step_events = [
            event
            for event in numerical_events.recent_events
            if int(event.get("step", -1)) == step + 1
        ]
        qualification_event_count = sum(
            1
            for event in step_events
            if event.get("severity") in {"qualification", "fatal"}
        )
        row = {
            "step": step + 1, "stage": stage, "energy": energy,
            "sample_parameter_version": sample_parameter_version,
            "model_parameter_version_after_update": model.parameter_version,
            "energy_per_site": energy / hcfg.n_sites,
            "variance": variance,
            "raw_estimator_variance": raw_estimator_variance_value,
            "physical_variance_source": physical_variance_source,
            "energy_evidence_mode": energy_evidence_mode,
            "energy_standard_error": reported_energy_standard_error,
            "energy_standard_error_per_site": (
                None
                if reported_energy_standard_error is None
                else reported_energy_standard_error / hcfg.n_sites
            ),
            "energy_evidence_diagnostics": reported_energy_diagnostics,
            **physical_variance_report,
            "sample_energy_above_exact_reference": (
                None if exact_reference is None
                else energy - exact_reference["ground_energy"]
            ),
            "imaginary_energy": imaginary_energy,
            "imaginary_variance": imaginary_variance,
            "loss": loss_value, "grad_norm": grad_norm_value,
            "gradient_was_clipped": grad_norm_value > tcfg.grad_clip,
            "applied_gradient_scale": grad_scale,
            "gradient_groups": gradient_group_diagnostics,
            "parameter_update": parameter_update_diagnostics,
            "lr_local": applied_learning_rates["local"],
            "lr_nsa": applied_learning_rates["nsa"],
            "lr_reference": applied_learning_rates["reference"],
            "next_lr_local": next_learning_rates["local"],
            "next_lr_nsa": next_learning_rates["nsa"],
            "next_lr_reference": next_learning_rates["reference"],
            "logpsi_batch_configs": global_energy_batch.global_sample_count,
            "logpsi_unique_configs": global_logpsi_unique_configs,
            "logpsi_unique_fraction": (
                global_logpsi_unique_configs
                / global_energy_batch.global_sample_count
            ),
            "local_energy_mode": local_energy_mode,
            "stochastic_residual_requested": stochastic_residual_requested,
            "stochastic_gradient_authorized": stochastic_gradient_authorized,
            "gradient_audit": gradient_audit_report,
            "gradient_audit_controller": gradient_audit_controller.state_dict(),
            "residual_samples": current_residual_samples,
            "next_residual_samples": residual_controller.current_samples,
            "residual_audit_window": recent_residual_audits,
            "residual_adaptation": residual_adaptation,
            "cost_ledger": (
                step_cost_diagnostics
                if context.world_size == 1
                else {
                    "rank0": distributed_step_costs[0],
                    "rank_reports": distributed_step_costs,
                }
            ),
            "stage_transition": stage_transition,
            "stage1_min_steps": stage1_min_steps,
            "stage2_min_steps": stage2_min_steps,
            "stage2_age_steps": stage2_age_steps,
            **sampler_diagnostics,
            **(
                sampler.move_cache.diagnostics()
                if context.world_size == 1
                else {
                    "distributed_move_cache": (
                        distributed_move_cache
                    )
                }
            ),
            "elapsed": elapsed_offset + time.time() - start,
            "connected_terms": int(
                estimator_counters["connected_terms"]
            ),
            "local_ratio_evals": int(
                estimator_counters["local_ratio_evals"]
            ),
            "full_ratio_evals": int(
                estimator_counters["full_ratio_evals"]
            ),
            "exact_local_energy_fallbacks": int(
                estimator_counters["exact_fallbacks"]
            ),
            "audit_full_ratio_evals": int(
                estimator_counters["audit_full_ratio_evals"]
            ),
            **estimator_interval,
            **energy_diagnostics,
            "optimizer_stability": optimizer_stability_diagnostics,
            **audit_diagnostics,
            **route_diagnostics,
            "batch_chain_sample_counts": batch_chain_counts.tolist(),
            "batch_unique_chains": int(torch.count_nonzero(batch_chain_counts)),
            "batch_samples_per_chain_min": int(batch_chain_counts.min()),
            "batch_samples_per_chain_max": int(batch_chain_counts.max()),
            "sampling_sweeps_between": sampling_sweeps_between,
            "next_sampling_sweeps_between": sampler.sweep_controller.current_sweeps,
            "post_update_rejuvenation": post_update_diagnostics,
            "mcmc_diagnostics": mcmc_diagnostics,
            "mcmc_diagnostic_age_steps": diagnostic_age_steps,
            "sampler_health": sampler_health,
            "numerical_event_count": (
                numerical_events.total_events - step_event_start
            ),
            "qualification_event_count": qualification_event_count,
            "numerical_events_this_step": step_events,
            "stage2_gate_passed": (
                latest_stage1_gate["passed"]
                if latest_stage1_gate is not None else None
            ),
            "stage3_gate_passed": (
                latest_stage2_gate["passed"] if latest_stage2_gate is not None else None
            ),
            "distributed_training": {
                "enabled": bool(context.enabled),
                "world_size": int(context.world_size),
                "global_chains": int(scfg.num_chains),
                "global_batch_size": int(
                    global_energy_batch.global_sample_count
                ),
                "model_max_abs_difference": float(
                    model_consistency.max_abs_difference
                ),
            },
        }
        if latest_stage1_gate is not None:
            row["stage1_gate"] = latest_stage1_gate
        if latest_stage2_gate is not None:
            row["stage2_gate"] = latest_stage2_gate
        row = context.broadcast_object(
            row if context.is_primary else None,
            source_rank=0,
        )
        history.append(row)
        if numerical_events.total_events > step_event_start:
            write_primary_json(
                out_dir / "numerical_events.json",
                numerical_events.as_dict(),
                phase=f"write_step_events_{step + 1}",
            )
        if args.checkpoint_every > 0 and (step + 1) % args.checkpoint_every == 0:
            write_training_checkpoint(step + 1)
        stage3_completed_steps = sum(
            1 for history_row in history
            if int(history_row.get("stage", -1)) == 3
        )
        training_objective_completed = bool(
            step + 1 >= tcfg.steps
            and stage3_completed_steps >= tcfg.stage3_min_steps
        )
        if (
            step == 0
            or (step + 1) % tcfg.log_every == 0
            or training_objective_completed
            or step + 1 == tcfg.resolved_max_steps
        ):
            if context.is_primary:
                print(strict_json_dumps(row))
        requested_signal = synchronized_termination_signal(
            termination_request["signal"], context
        )
        if requested_signal is not None:
            interrupted_status = build_run_status(
                completed_steps=len(history),
                target_steps=args.steps,
                current_stage=current_stage,
                training_cfg=tcfg,
                latest_stage1_gate=latest_stage1_gate,
                latest_stage2_gate=latest_stage2_gate,
                history=history,
                preflight_verified=preflight_verified,
                interrupted_signal=requested_signal,
            )
            write_training_checkpoint(len(history), interrupted_status)
            write_primary_json(
                out_dir / "history.json",
                history,
                phase="write_interrupted_history",
            )
            write_primary_json(
                out_dir / "run_summary.json",
                interrupted_status,
                phase="write_interrupted_summary",
            )
            if context.is_primary:
                print(strict_json_dumps(interrupted_status))
            raise SystemExit(99)
        if training_objective_completed:
            break
        if step + 1 >= tcfg.resolved_max_steps and current_stage < 3:
            break

    final_probe = None
    final_sampler_health = None
    final_sampling_adaptation = None
    final_physical_variance = None
    final_fixed_target_energy = None
    final_cost = StepCostLedger(device)
    if tcfg.mcmc_diagnostic_sweeps > 0:
        if scfg.mixing_recovery_enabled:
            final_probe = run_sampler_mixing_recovery(
                sampler,
                cost_ledger=final_cost,
                context=context,
                global_chains=scfg.num_chains,
                local_chain_start=local_chain_start,
            )
            final_sampling_adaptation = final_probe["adaptation"]
        else:
            final_probe = run_global_diagnostic_control_step(
                sampler,
                context,
                global_chains=scfg.num_chains,
                local_chain_start=local_chain_start,
                num_sweeps=tcfg.mcmc_diagnostic_sweeps,
                min_draws=tcfg.mcmc_diagnostic_min_draws,
                cost_ledger=final_cost,
            )
            final_sampling_adaptation = final_probe["adaptation"]
        final_probe["cost_ledger"] = (
            final_cost.as_dict()
            if context.world_size == 1
            else {
                "rank_reports": context.all_gather_object(
                    final_cost.as_dict()
                )
            }
        )
        final_sampler_health = evaluate_sampler_health(
            final_probe,
            diagnostic_age_steps=0,
            expected_parameter_version=model.parameter_version,
            sampler_cfg=scfg,
            training_cfg=tcfg,
        )
        recovery = final_probe.get("recovery")
        convergence_verified = bool(
            not isinstance(recovery, dict)
            or recovery.get("converged", False)
        )
        final_sampler_health["fixed_target_convergence_verified"] = (
            convergence_verified
        )
        if not convergence_verified:
            final_sampler_health["sampler_health_ok"] = False
            unavailable = list(
                final_sampler_health.get("unavailable_sampler_evidence", [])
            )
            unavailable.append("sustained_convergence_patience_not_met")
            final_sampler_health["unavailable_sampler_evidence"] = list(
                dict.fromkeys(unavailable)
            )
        final_probe["production_health"] = final_sampler_health
    else:
        final_probe = {
            "parameter_version": model.parameter_version,
            "production_health": None,
        }

    final_batch = run_coordinated_rank_local(
        context,
        lambda: sampler.collect_with_chain_ids(
            local_batch_size, cost_ledger=final_cost
        ),
        phase="final_sample_collection",
    )
    final_global_chain_ids = (
        final_batch.chain_ids + local_chain_start
        if context.world_size == 1
        else all_gather_equal_tensor(
            final_batch.chain_ids + local_chain_start, context
        )
    )
    stochastic_training_used = any(
        bool(row.get("stochastic_gradient_authorized", False))
        for row in history
    )
    final_stochastic_authorized = bool(
        stochastic_training_used
        and gradient_audit_controller.last_report is not None
        and gradient_audit_controller.last_report.get("passed", False)
    )
    if final_stochastic_authorized:
        final_estimator_a = _make_audit_local_energy_estimator(
            model,
            sampler,
            tcfg,
            residual_samples=residual_controller.current_samples,
            exact=False,
            seed=args.seed + 30_000_017,
        )
        final_estimator_b = _make_audit_local_energy_estimator(
            model,
            sampler,
            tcfg,
            residual_samples=residual_controller.current_samples,
            exact=False,
            seed=args.seed + 40_000_037,
        )
        def estimate_final_double_replica():
            with final_cost.measure("final_double_replica_local_energy"):
                return (
                    final_estimator_a.estimate(final_batch.configs),
                    final_estimator_b.estimate(final_batch.configs),
                )

        final_energy_a, final_energy_b = run_coordinated_rank_local(
            context,
            estimate_final_double_replica,
            phase="final_double_replica_local_energy",
        )
        final_energy_a, final_energy_b = globalize_paired_values(
            final_energy_a, final_energy_b, context
        )
        final_physical_variance = double_replica_variance(
            final_energy_a, final_energy_b
        )
        final_energy_values = 0.5 * (final_energy_a + final_energy_b)
        final_evidence_mode = "independent_double_replica"
        if not bool(
            final_physical_variance.get(
                "physical_variance_available", False
            )
        ):
            failed_final_replica_report = dict(final_physical_variance)
            final_exact_estimator = _make_audit_local_energy_estimator(
                model,
                sampler,
                tcfg,
                residual_samples=residual_controller.current_samples,
                exact=True,
                seed=args.seed + 45_000_043,
            )
            def estimate_final_exact_fallback():
                with final_cost.measure(
                    "final_physical_variance_exact_fallback"
                ):
                    return final_exact_estimator.estimate(
                        final_batch.configs
                    )

            final_energy_values = run_coordinated_rank_local(
                context,
                estimate_final_exact_fallback,
                phase="final_physical_variance_exact_fallback",
            )
            final_energy_values = globalize_chain_batch(
                final_energy_values,
                final_batch.chain_ids,
                context,
                global_chains=scfg.num_chains,
                local_chain_start=local_chain_start,
                local_chain_count=local_chain_count,
            ).values
            final_physical_variance = exact_physical_variance(
                final_energy_values
            )
            final_physical_variance["double_replica_audit"] = (
                failed_final_replica_report
            )
            final_evidence_mode = (
                "double_replica_unavailable_exact_fallback"
            )
            numerical_events.record(
                "FINAL_PHYSICAL_VARIANCE_EXACT_FALLBACK",
                step=len(history),
                severity="fallback",
                details=failed_final_replica_report,
            )
    else:
        final_estimator = _make_audit_local_energy_estimator(
            model,
            sampler,
            tcfg,
            residual_samples=residual_controller.current_samples,
            exact=True,
            seed=args.seed + 50_000_041,
        )
        def estimate_final_exact_energy():
            with final_cost.measure("final_exact_local_energy"):
                return final_estimator.estimate(final_batch.configs)

        final_energy_values = run_coordinated_rank_local(
            context,
            estimate_final_exact_energy,
            phase="final_exact_local_energy",
        )
        final_energy_values = globalize_chain_batch(
            final_energy_values,
            final_batch.chain_ids,
            context,
            global_chains=scfg.num_chains,
            local_chain_start=local_chain_start,
            local_chain_count=local_chain_count,
        ).values
        final_physical_variance = exact_physical_variance(final_energy_values)
        final_evidence_mode = "exact_local_energy"
    final_energy_diagnostics = energy_batch_diagnostics(
        final_energy_values, final_global_chain_ids
    )
    final_energy_standard_error = final_energy_diagnostics[
        "energy_chain_cluster_standard_error"
    ]
    final_fixed_target_energy = {
        "energy": float(final_energy_values.real.mean()),
        "energy_per_site": (
            float(final_energy_values.real.mean()) / hcfg.n_sites
        ),
        "imaginary_energy": float(final_energy_values.imag.mean()),
        "sample_count": int(len(final_energy_values)),
        "parameter_version": model.parameter_version,
        "evidence_mode": final_evidence_mode,
        "energy_standard_error": final_energy_standard_error,
        "energy_standard_error_per_site": (
            None
            if final_energy_standard_error is None
            else final_energy_standard_error / hcfg.n_sites
        ),
        "diagnostics": final_energy_diagnostics,
    }
    final_physical_variance.update({
        "parameter_version": model.parameter_version,
        "evidence_mode": final_evidence_mode,
    })
    if not bool(final_physical_variance.get("physical_variance_available", False)):
        numerical_events.record(
            "FINAL_PHYSICAL_VARIANCE_UNAVAILABLE",
            step=len(history),
            severity="qualification",
            details=final_physical_variance,
        )
    final_probe["fixed_target_energy"] = final_fixed_target_energy
    final_probe["physical_variance"] = final_physical_variance
    final_probe["cost_ledger"] = (
        final_cost.as_dict()
        if context.world_size == 1
        else {
            "rank_reports": context.all_gather_object(
                final_cost.as_dict()
            )
        }
    )
    write_primary_json(
        out_dir / "final_fixed_target_diagnostics.json",
        final_probe,
        phase="write_final_fixed_target_diagnostics",
    )
    write_primary_json(
        out_dir / "numerical_events.json",
        numerical_events.as_dict(),
        phase="write_final_numerical_events",
    )

    target_reference_energy = tcfg.target_reference_energy
    if target_reference_energy is None and exact_reference is not None:
        target_reference_energy = exact_reference.get("ground_energy")
    time_to_target = compute_time_to_target(
        history,
        reference_energy=target_reference_energy,
        n_sites=hcfg.n_sites,
        energy_tolerance_per_site=tcfg.t_star_energy_tolerance_per_site,
        max_physical_variance_per_site=(
            tcfg.t_star_max_physical_variance_per_site
        ),
        sustained_steps=tcfg.t_star_sustained_steps,
    )
    final_status = build_run_status(
        completed_steps=len(history),
        target_steps=args.steps,
        current_stage=current_stage,
        training_cfg=tcfg,
        latest_stage1_gate=latest_stage1_gate,
        latest_stage2_gate=latest_stage2_gate,
        history=history,
        preflight_verified=preflight_verified,
        final_sampler_health=final_sampler_health,
        final_sampling_adaptation=final_sampling_adaptation,
        gradient_audit_state=gradient_audit_controller.state_dict(),
        final_fixed_target_energy=final_fixed_target_energy,
        final_physical_variance=final_physical_variance,
        time_to_target=time_to_target,
        numerical_event_summary=numerical_events.as_dict(),
    )
    write_training_checkpoint(len(history), final_status)
    write_primary_json(
        out_dir / "history.json",
        history,
        phase="write_final_history",
    )
    write_primary_json(
        out_dir / "run_summary.json",
        final_status,
        phase="write_final_summary",
    )
    if context.is_primary:
        if tcfg.require_stage2_gate and current_stage == 1:
            print(
                "warning: Stage 1 gate did not pass; training correctly "
                "remained in Stage 1"
            )
        elif tcfg.require_stage3_gate and current_stage < 3:
            print(
                "warning: Stage 2 gate did not pass; training correctly "
                "remained in Stage 2"
            )
        print(strict_json_dumps(final_status))
        print(f"completed; results saved in {out_dir.resolve()}")
    context.barrier()
    context.destroy()


if __name__ == "__main__":
    main()

from __future__ import annotations

import math
import time
from dataclasses import replace

import numpy as np
import torch

from nsanqs.paired_evidence import validate_independent_evaluation_seeds

from .config import HamiltonianConfig, ModelConfig, SamplerConfig
from .checkpointing import load_sampler_checkpoint_with_sha256
from .local_energy import ControlVariateLocalEnergy
from .model import SamplerAwareNSANQS
from .physics import SiteStateCodec, random_sector_configs
from .qualification import double_replica_variance
from .sampler import DelayedAcceptanceSampler
from .statistics import diagnose_chain_traces


FORMAL_FROZEN_MIN_SEEDS = 3
FORMAL_FROZEN_MIN_RETAINED_DRAWS = 256
FORMAL_FROZEN_MIN_ESS_FRACTION = 0.30
FORMAL_FROZEN_MAX_SPLIT_RHAT = 1.05
FORMAL_FROZEN_MIN_CHAIN_ACCEPTANCE = 0.05
FORMAL_FROZEN_MAX_CHAIN_ACCEPTANCE = 0.95
FORMAL_FROZEN_MAX_ABS_IMAGINARY_ENERGY = 1e-4
FORMAL_FROZEN_IMAGINARY_CONFIDENCE_SIGMA = 3.0
FORMAL_FROZEN_MAX_IMAGINARY_STANDARD_ERROR = 5e-3


def _finite_scalar(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def validate_formal_frozen_policy(
    *,
    min_seed_count: int,
    min_retained_draws: int,
    min_ess_fraction: float,
    max_split_rhat: float,
    min_chain_acceptance: float,
    max_chain_acceptance: float,
    max_abs_imaginary_energy: float,
    imaginary_energy_confidence_sigma: float,
    max_imaginary_energy_standard_error: float,
) -> None:
    """Reject formal CLI settings that weaken the release qualification policy."""

    reasons: list[str] = []
    numeric_values = (
        min_ess_fraction,
        max_split_rhat,
        min_chain_acceptance,
        max_chain_acceptance,
        max_abs_imaginary_energy,
        imaginary_energy_confidence_sigma,
        max_imaginary_energy_standard_error,
    )
    if not all(_finite_scalar(value) for value in numeric_values):
        reasons.append("nonfinite_threshold")
    if min_seed_count < FORMAL_FROZEN_MIN_SEEDS:
        reasons.append("min_seed_count")
    if min_retained_draws < FORMAL_FROZEN_MIN_RETAINED_DRAWS:
        reasons.append("min_retained_draws")
    if min_ess_fraction < FORMAL_FROZEN_MIN_ESS_FRACTION:
        reasons.append("min_ess_fraction")
    if max_split_rhat > FORMAL_FROZEN_MAX_SPLIT_RHAT:
        reasons.append("max_split_rhat")
    if min_chain_acceptance < FORMAL_FROZEN_MIN_CHAIN_ACCEPTANCE:
        reasons.append("min_chain_acceptance")
    if max_chain_acceptance > FORMAL_FROZEN_MAX_CHAIN_ACCEPTANCE:
        reasons.append("max_chain_acceptance")
    if max_abs_imaginary_energy > FORMAL_FROZEN_MAX_ABS_IMAGINARY_ENERGY:
        reasons.append("max_abs_imaginary_energy")
    if not math.isclose(
        imaginary_energy_confidence_sigma,
        FORMAL_FROZEN_IMAGINARY_CONFIDENCE_SIGMA,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        reasons.append("imaginary_energy_confidence_sigma")
    if (
        max_imaginary_energy_standard_error
        > FORMAL_FROZEN_MAX_IMAGINARY_STANDARD_ERROR
    ):
        reasons.append("max_imaginary_energy_standard_error")
    if reasons:
        raise ValueError(
            "formal frozen-evaluation thresholds weaken or change the "
            "release policy: " + ", ".join(reasons)
        )


@torch.no_grad()
def ablate_nsa_residual(model: SamplerAwareNSANQS) -> dict[str, object]:
    """Derive a frozen local/reference target by zeroing only NSA outputs.

    Internal NSA features may have trained during Stage 2, but zero output
    heads make both the low-rank determinant update and scalar correlation
    residual identically zero.  Local-backbone and reference parameters are
    untouched.
    """

    parent_parameter_version = int(model.parameter_version)
    zeroed = []
    for module_name in ("u_up", "u_down", "corr"):
        module = getattr(model.nsa, module_name)
        for parameter_name, parameter in module.named_parameters(recurse=False):
            parameter.zero_()
            zeroed.append(f"nsa.{module_name}.{parameter_name}")
    model.set_nsa_residual_ablation(True)
    model.increment_parameter_version()
    return {
        "target_variant": "nsa_residual_ablated",
        "parent_parameter_version": parent_parameter_version,
        "parameter_version": int(model.parameter_version),
        "zeroed_parameter_tensors": len(zeroed),
        "zeroed_parameters": zeroed,
        "local_and_reference_parameters_unchanged": True,
        "exact_local_target_path_enabled": True,
    }


def load_frozen_model_with_sha256(
    checkpoint_path: str,
    device: torch.device,
    *,
    require_production_qualified: bool = False,
    require_optimization_qualified: bool = False,
) -> tuple[
    SamplerAwareNSANQS,
    dict[str, object],
    dict[str, object],
    str,
]:
    """Load one immutable checkpoint snapshot and return its bound digest."""

    checkpoint, checkpoint_sha256 = load_sampler_checkpoint_with_sha256(
        checkpoint_path, map_location=device
    )
    run_status = checkpoint.get("run_status", {})
    optimization_qualified = bool(
        run_status.get(
            "optimization_qualified",
            run_status.get("production_qualified", False),
        )
    )
    if require_optimization_qualified and not optimization_qualified:
        reasons = run_status.get("blocking_reasons", ["missing_run_status"])
        raise ValueError(
            "checkpoint optimization is not qualified for frozen evaluation: "
            + ", ".join(str(reason) for reason in reasons)
        )
    if require_production_qualified and not bool(
        run_status.get("production_qualified", False)
    ):
        reasons = run_status.get("blocking_reasons", ["missing_run_status"])
        raise ValueError(
            "checkpoint is not qualified for formal frozen evaluation: "
            + ", ".join(str(reason) for reason in reasons)
        )
    manifest = checkpoint["manifest"]
    hcfg = HamiltonianConfig(**manifest["hamiltonian"])
    mcfg = ModelConfig(**manifest["model"])
    model = SamplerAwareNSANQS(hcfg, mcfg).to(device)
    model.load_state_dict(checkpoint["model"])
    model.parameter_version = int(
        checkpoint.get("model_parameter_version", len(checkpoint.get("history", [])))
    )
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, manifest, checkpoint, checkpoint_sha256


def load_frozen_model(
    checkpoint_path: str,
    device: torch.device,
    *,
    require_production_qualified: bool = False,
    require_optimization_qualified: bool = False,
) -> tuple[SamplerAwareNSANQS, dict[str, object], dict[str, object]]:
    """Load a frozen model while preserving the historical three-value API."""

    model, manifest, checkpoint, _ = load_frozen_model_with_sha256(
        checkpoint_path,
        device,
        require_production_qualified=require_production_qualified,
        require_optimization_qualified=require_optimization_qualified,
    )
    return model, manifest, checkpoint


def qualify_frozen_evaluation(
    seed_reports: list[dict[str, object]],
    combined: dict[str, object],
    *,
    optimization_qualified: bool,
    source_identity_verified: bool,
    min_seed_count: int,
    min_retained_draws: int,
    min_ess_fraction: float,
    max_split_rhat: float,
    min_chain_acceptance: float,
    max_chain_acceptance: float,
    max_abs_imaginary_energy: float,
    imaginary_energy_confidence_sigma: float = 3.0,
    max_imaginary_energy_standard_error: float = 5e-3,
) -> dict[str, object]:
    """Issue a fail-closed production certificate for a frozen target.

    Energy alone is not sufficient evidence: every independent evaluation seed
    and the pooled trace must pass mixing checks for the physical observables.
    A nearly constant imaginary-energy trace is intentionally excluded from the
    R-hat requirement and is instead bounded directly.
    """

    if min_seed_count < 2:
        raise ValueError("formal evaluation requires at least two seeds")
    if min_retained_draws < 8:
        raise ValueError("formal evaluation requires at least eight retained draws")
    if not 0.0 < min_ess_fraction <= 1.0:
        raise ValueError("min_ess_fraction must lie in (0, 1]")
    if not math.isfinite(max_split_rhat) or max_split_rhat < 1.0:
        raise ValueError("max_split_rhat must be at least one")
    if not 0.0 <= min_chain_acceptance < max_chain_acceptance <= 1.0:
        raise ValueError("invalid formal-evaluation acceptance bounds")
    if (
        not math.isfinite(max_abs_imaginary_energy)
        or max_abs_imaginary_energy < 0.0
    ):
        raise ValueError("imaginary-energy tolerance must be nonnegative")
    if (
        not math.isfinite(imaginary_energy_confidence_sigma)
        or imaginary_energy_confidence_sigma <= 0.0
    ):
        raise ValueError("imaginary-energy confidence sigma must be positive")
    if (
        not math.isfinite(max_imaginary_energy_standard_error)
        or max_imaginary_energy_standard_error <= 0.0
    ):
        raise ValueError(
            "imaginary-energy standard-error ceiling must be positive"
        )
    if optimization_qualified and source_identity_verified:
        validate_formal_frozen_policy(
            min_seed_count=min_seed_count,
            min_retained_draws=min_retained_draws,
            min_ess_fraction=min_ess_fraction,
            max_split_rhat=max_split_rhat,
            min_chain_acceptance=min_chain_acceptance,
            max_chain_acceptance=max_chain_acceptance,
            max_abs_imaginary_energy=max_abs_imaginary_energy,
            imaginary_energy_confidence_sigma=(
                imaginary_energy_confidence_sigma
            ),
            max_imaginary_energy_standard_error=(
                max_imaginary_energy_standard_error
            ),
        )

    blocking = []
    checks: list[dict[str, object]] = []
    imaginary_checks: list[dict[str, object]] = []
    required_observables = (
        "energy_real",
        "log_probability",
        "doublon_count",
        "staggered_spin",
    )
    if not optimization_qualified:
        blocking.append("training_optimization_unqualified")
    if not source_identity_verified:
        blocking.append("checkpoint_source_identity_not_verified")
    if len(seed_reports) < min_seed_count:
        blocking.append("insufficient_independent_evaluation_seeds")
    evaluation_seed_ids = [
        report.get("seed") if isinstance(report, dict) else None
        for report in seed_reports
    ]
    try:
        validate_independent_evaluation_seeds(evaluation_seed_ids)
    except ValueError:
        blocking.append("evaluation_seed_identity_invalid")
    combined_seed_count = combined.get("independent_seed_count")
    if (
        not isinstance(combined_seed_count, int)
        or isinstance(combined_seed_count, bool)
        or combined_seed_count != len(seed_reports)
    ):
        blocking.append("combined_independent_seed_count_mismatch")

    def check_report(label: str, report: dict[str, object]) -> None:
        diagnostics = report.get("diagnostics")
        if not isinstance(diagnostics, dict):
            blocking.append(f"{label}:diagnostics_missing")
            return
        retained = report.get("retained_draws_per_chain")
        if not isinstance(retained, int) or retained < min_retained_draws:
            blocking.append(f"{label}:insufficient_retained_draws")
        for observable in required_observables:
            row = diagnostics.get(observable)
            reason = None
            ess_fraction = None
            rhat = None
            if not isinstance(row, dict) or not bool(
                row.get("estimate_available", False)
            ):
                reason = "estimate_unavailable"
            else:
                chains = row.get("chains")
                draws = row.get("draws_per_chain")
                ess = row.get("ess")
                rhat = row.get("split_rhat")
                if not all(
                    isinstance(value, (int, float))
                    for value in (chains, draws, ess, rhat)
                ):
                    reason = "malformed_diagnostics"
                else:
                    total = float(chains) * float(draws)
                    ess_fraction = float(ess) / total if total > 0.0 else None
                    if (
                        ess_fraction is None
                        or not math.isfinite(ess_fraction)
                        or ess_fraction < min_ess_fraction
                    ):
                        reason = "ess_fraction_below_threshold"
                    elif (
                        not math.isfinite(float(rhat))
                        or float(rhat) > max_split_rhat
                    ):
                        reason = "split_rhat_above_threshold"
            checks.append({
                "scope": label,
                "observable": observable,
                "ess_fraction": ess_fraction,
                "split_rhat": rhat,
                "passed": reason is None,
                "reason": reason,
            })
            if reason is not None:
                blocking.append(f"{label}:{observable}:{reason}")

    def check_imaginary_energy(
        label: str, report: dict[str, object]
    ) -> None:
        mean = report.get("imaginary_energy_mean")
        diagnostics = report.get("diagnostics")
        diagnostic = (
            diagnostics.get("energy_imag")
            if isinstance(diagnostics, dict) else None
        )
        reason = None
        variance = report.get("imaginary_energy_estimator_variance")
        ess = report.get("imaginary_energy_ess")
        standard_error = report.get("imaginary_energy_mc_standard_error")
        rhat = None
        ess_fraction = None
        status = None
        if not isinstance(diagnostic, dict):
            reason = "statistics_unavailable"
        else:
            status = diagnostic.get("status")
            chains = diagnostic.get("chains")
            draws = diagnostic.get("draws_per_chain")
            rhat = diagnostic.get("split_rhat")
            if not _finite_scalar(mean):
                reason = "mean_nonfinite"
            elif status == "constant_trace":
                variance = 0.0
                ess = (
                    float(chains) * float(draws)
                    if _finite_scalar(chains) and _finite_scalar(draws)
                    else None
                )
                standard_error = 0.0
                retained = report.get("retained_draws_per_chain")
                if (
                    not _finite_scalar(chains)
                    or not _finite_scalar(draws)
                    or int(chains) < 2
                    or int(draws) < min_retained_draws
                    or not isinstance(retained, int)
                    or int(draws) != retained
                ):
                    reason = "constant_trace_sampling_malformed"
                elif abs(float(mean)) > max_abs_imaginary_energy:
                    reason = "constant_trace_out_of_bounds"
            else:
                if not _finite_scalar(variance):
                    within = diagnostic.get("within_chain_variance")
                    between = diagnostic.get("between_chain_variance")
                    if all(
                        _finite_scalar(value)
                        for value in (chains, draws, within, between)
                    ) and int(chains) >= 2 and int(draws) >= 2:
                        total = int(chains) * int(draws)
                        variance = (
                            int(chains) * (int(draws) - 1) * float(within)
                            + (int(chains) - 1) * float(between)
                        ) / (total - 1)
                if not _finite_scalar(ess):
                    ess = diagnostic.get("ess")
                if (
                    not _finite_scalar(standard_error)
                    and _finite_scalar(variance)
                    and _finite_scalar(ess)
                    and float(ess) > 0.0
                    and float(variance) >= 0.0
                ):
                    standard_error = math.sqrt(float(variance) / float(ess))
                if not bool(diagnostic.get("estimate_available", False)):
                    reason = "statistics_unavailable"
                elif not all(
                    _finite_scalar(value)
                    for value in (
                        chains, draws, variance, ess, standard_error, rhat,
                    )
                ):
                    reason = "statistics_nonfinite"
                elif float(variance) < 0.0 or float(ess) <= 0.0:
                    reason = "statistics_invalid"
                else:
                    total = float(chains) * float(draws)
                    ess_fraction = float(ess) / total if total > 0.0 else None
                    if (
                        ess_fraction is None
                        or ess_fraction < min_ess_fraction
                    ):
                        reason = "ess_fraction_below_threshold"
                    elif float(rhat) > max_split_rhat:
                        reason = "split_rhat_above_threshold"
                    elif (
                        float(standard_error)
                        > max_imaginary_energy_standard_error
                    ):
                        reason = "standard_error_above_threshold"
                    elif abs(float(mean)) > (
                        max_abs_imaginary_energy
                        + imaginary_energy_confidence_sigma
                        * float(standard_error)
                    ):
                        reason = "statistically_nonzero"
        acceptance_bound = (
            max_abs_imaginary_energy
            + imaginary_energy_confidence_sigma * float(standard_error)
            if _finite_scalar(standard_error) else None
        )
        zero_z_score = (
            abs(float(mean)) / float(standard_error)
            if (
                _finite_scalar(mean)
                and _finite_scalar(standard_error)
                and float(standard_error) > 0.0
            ) else (0.0 if _finite_scalar(mean) and float(mean) == 0.0 else None)
        )
        imaginary_checks.append({
            "scope": label,
            "policy": "zero_compatibility_with_mc_error_v1",
            "mean": mean,
            "estimator_variance": variance,
            "ess": ess,
            "ess_fraction": ess_fraction,
            "split_rhat": rhat,
            "standard_error": standard_error,
            "zero_z_score": zero_z_score,
            "absolute_tolerance": max_abs_imaginary_energy,
            "confidence_sigma": imaginary_energy_confidence_sigma,
            "max_standard_error": max_imaginary_energy_standard_error,
            "acceptance_bound": acceptance_bound,
            "diagnostic_status": status,
            "passed": reason is None,
            "reason": reason,
        })
        if reason is not None:
            blocking.append(f"{label}:imaginary_energy:{reason}")

    for report in seed_reports:
        seed_label = f"seed_{report.get('seed', 'unknown')}"
        check_report(seed_label, report)
        if not bool(report.get("fixed_target_convergence_verified", False)):
            blocking.append(f"{seed_label}:fixed_target_convergence_not_verified")
        if not bool(report.get("trainable_parameters_unchanged", False)):
            blocking.append(f"{seed_label}:parameters_changed")
        if not bool(report.get("target_wavefunction_unchanged", False)):
            blocking.append(f"{seed_label}:target_wavefunction_changed")
        sampler = report.get("sampler")
        if not isinstance(sampler, dict):
            blocking.append(f"{seed_label}:sampler_statistics_missing")
        else:
            acceptance_min = sampler.get("chain_acceptance_min")
            acceptance_max = sampler.get("chain_acceptance_max")
            if (
                not isinstance(acceptance_min, (int, float))
                or not isinstance(acceptance_max, (int, float))
                or float(acceptance_min) < min_chain_acceptance
                or float(acceptance_max) > max_chain_acceptance
            ):
                blocking.append(f"{seed_label}:chain_acceptance_out_of_bounds")
            if sampler.get("chains_without_legal_proposals"):
                blocking.append(f"{seed_label}:chains_without_legal_proposals")
            if sampler.get("chains_without_accepts"):
                blocking.append(f"{seed_label}:chains_without_accepts")
        check_imaginary_energy(seed_label, report)
        variance = report.get("physical_variance_estimate")
        if (
            not bool(report.get("physical_variance_available", False))
            or not isinstance(variance, (int, float))
            or not math.isfinite(float(variance))
            or float(variance) < 0.0
        ):
            blocking.append(f"{seed_label}:physical_variance_unavailable")

    combined_report = {
        **combined,
        "retained_draws_per_chain": combined.get("retained_draws_per_chain"),
    }
    check_report("combined", combined_report)
    check_imaginary_energy("combined", combined_report)
    for name in (
        "energy",
        "energy_mc_standard_error",
        "physical_variance_estimate",
    ):
        value = combined.get(name)
        if (
            not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or (name != "energy" and float(value) < 0.0)
        ):
            blocking.append(f"combined:{name}_unavailable")
    if not bool(combined.get("physical_variance_available", False)):
        blocking.append("combined:physical_variance_unavailable")

    blocking = list(dict.fromkeys(blocking))
    qualified = not blocking
    return {
        "status": (
            "production_qualified"
            if qualified else "formal_frozen_evaluation_failed"
        ),
        "optimization_qualified": bool(optimization_qualified),
        "source_identity_verified": bool(source_identity_verified),
        "production_qualified": qualified,
        "blocking_reasons": blocking,
        "thresholds": {
            "min_seed_count": min_seed_count,
            "min_retained_draws": min_retained_draws,
            "min_ess_fraction": min_ess_fraction,
            "max_split_rhat": max_split_rhat,
            "min_chain_acceptance": min_chain_acceptance,
            "max_chain_acceptance": max_chain_acceptance,
            "max_abs_imaginary_energy": max_abs_imaginary_energy,
            "imaginary_energy_confidence_sigma": (
                imaginary_energy_confidence_sigma
            ),
            "max_imaginary_energy_standard_error": (
                max_imaginary_energy_standard_error
            ),
            "imaginary_energy_policy": (
                "zero_compatibility_with_mc_error_v1"
            ),
        },
        "observable_checks": checks,
        "imaginary_energy_checks": imaginary_checks,
    }


@torch.no_grad()
def evaluate_frozen_seed(
    model: SamplerAwareNSANQS,
    *,
    seed: int,
    num_chains: int,
    warmup_sweeps: int,
    retained_draws: int,
    sweeps_between: int,
    min_draws: int,
    residual_samples: int,
    exact_local_energy: bool,
    sampler_config: SamplerConfig | None = None,
    convergence_recovery: bool = True,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    if retained_draws < min_draws:
        raise ValueError("retained_draws must be at least min_draws")
    device = next(model.parameters()).device
    anchor_generator = torch.Generator(device=device.type).manual_seed(
        seed + 9_000_001
    )
    anchors = random_sector_configs(
        min(8, max(2, num_chains)), model.hcfg, device, anchor_generator
    )
    anchor_log_psi_before = model.log_psi_full(anchors).clone()

    def parameter_fingerprint():
        return [
            (
                name,
                parameter.numel(),
                float(parameter.real.double().sum()),
                float(parameter.imag.double().sum()) if torch.is_complex(parameter) else 0.0,
                float(parameter.abs().double().square().sum()),
            )
            for name, parameter in model.named_parameters()
        ]

    fingerprint_before = parameter_fingerprint()
    if sampler_config is None:
        resolved_sampler_config = SamplerConfig(
            num_chains=num_chains,
            warmup_sweeps=warmup_sweeps,
            seed=seed,
            sweeps_between=sweeps_between,
            max_sweeps_between=sweeps_between,
            adaptive_sampling=False,
        )
    else:
        resolved_sampler_config = replace(
            sampler_config,
            num_chains=num_chains,
            warmup_sweeps=warmup_sweeps,
            seed=seed,
            sweeps_between=sweeps_between,
            max_sweeps_between=max(
                sweeps_between, sampler_config.max_sweeps_between
            ),
            adaptive_sampling=False,
        )
    sampler = DelayedAcceptanceSampler(
        model, resolved_sampler_config, next(model.parameters()).device
    )
    sampler.warmup(warmup_sweeps)
    convergence_report = None
    if convergence_recovery:
        single = sampler.run_fixed_target_convergence()
        convergence_report = single
        attempts = [{
            "mode": "single_temperature",
            "converged": bool(single["recovery"]["converged"]),
            "completed_sweeps": single["recovery"]["completed_sweeps"],
            "final_quality": single["recovery"]["final_quality"],
        }]
        if (
            not bool(single["recovery"]["converged"])
            and resolved_sampler_config.parallel_tempering_recovery
        ):
            convergence_report = sampler.run_parallel_tempering_convergence()
            attempts.append({
                "mode": "parallel_tempering",
                "converged": bool(
                    convergence_report["recovery"]["converged"]
                ),
                "completed_sweeps": convergence_report["recovery"][
                    "completed_sweeps"
                ],
                "final_quality": convergence_report["recovery"][
                    "final_quality"
                ],
                "swap_pairs": convergence_report["recovery"].get(
                    "swap_pairs", []
                ),
            })
        convergence_report["recovery"]["attempts"] = attempts
    convergence_verified = bool(
        not convergence_recovery
        or (
            isinstance(convergence_report, dict)
            and convergence_report["recovery"].get("converged", False)
        )
    )
    sampler.stats.reset()
    estimator = ControlVariateLocalEnergy(
        model,
        residual_samples=residual_samples,
        exact=exact_local_energy,
        seed=seed + 1_000_003,
        audit_full_probability=0.0,
        move_cache=sampler.move_cache,
    )
    replica_estimator = None
    if not exact_local_energy:
        replica_estimator = ControlVariateLocalEnergy(
            model,
            residual_samples=residual_samples,
            exact=False,
            seed=seed + 2_000_033,
            audit_full_probability=0.0,
            move_cache=sampler.move_cache,
        )
    parity = torch.where(
        model.geometry.coords.to(next(model.parameters()).device).sum(dim=1).remainder(2) == 0,
        torch.ones(model.hcfg.n_sites, device=next(model.parameters()).device),
        -torch.ones(model.hcfg.n_sites, device=next(model.parameters()).device),
    )
    traces = {
        "energy_real": [],
        "energy_imag": [],
        "log_probability": [],
        "doublon_count": [],
        "staggered_spin": [],
    }
    replica_traces = {
        "energy_replica_a_real": [],
        "energy_replica_a_imag": [],
        "energy_replica_b_real": [],
        "energy_replica_b_imag": [],
    }
    start = time.perf_counter()
    fixed_version = model.parameter_version
    for _ in range(retained_draws):
        for _ in range(sweeps_between):
            sampler.sweep()
        configs = sampler.current_configs()
        energy_a = estimator.estimate(configs)
        energy_b = (
            energy_a
            if replica_estimator is None
            else replica_estimator.estimate(configs)
        )
        energy = 0.5 * (energy_a + energy_b)
        up, down = SiteStateCodec.decode(configs)
        snapshot = {
            "energy_real": energy.real,
            "energy_imag": energy.imag,
            "log_probability": 2.0 * torch.stack(
                [cache.log_psi_full.real for cache in sampler.caches]
            ),
            "doublon_count": (up * down).sum(dim=1).float(),
            "staggered_spin": ((up - down).float() * parity).sum(dim=1),
        }
        for name, values in snapshot.items():
            traces[name].append(values.detach().cpu())
        replica_snapshot = {
            "energy_replica_a_real": energy_a.real,
            "energy_replica_a_imag": energy_a.imag,
            "energy_replica_b_real": energy_b.real,
            "energy_replica_b_imag": energy_b.imag,
        }
        for name, values in replica_snapshot.items():
            replica_traces[name].append(values.detach().cpu())
    elapsed = time.perf_counter() - start
    if model.parameter_version != fixed_version:
        raise RuntimeError("model parameters changed during frozen evaluation")
    anchor_log_psi_after = model.log_psi_full(anchors)
    finite_anchor = (
        torch.isfinite(anchor_log_psi_before.real)
        & torch.isfinite(anchor_log_psi_before.imag)
        & torch.isfinite(anchor_log_psi_after.real)
        & torch.isfinite(anchor_log_psi_after.imag)
    )
    support_unchanged = torch.equal(
        torch.isfinite(anchor_log_psi_before.real),
        torch.isfinite(anchor_log_psi_after.real),
    )
    target_difference = (
        float((anchor_log_psi_after[finite_anchor] - anchor_log_psi_before[finite_anchor]).abs().max())
        if bool(torch.any(finite_anchor)) else 0.0
    )
    trainable_parameters_unchanged = fingerprint_before == parameter_fingerprint()
    target_wavefunction_unchanged = support_unchanged and target_difference <= 1e-7
    if not trainable_parameters_unchanged or not target_wavefunction_unchanged:
        raise RuntimeError("frozen evaluation mutated model parameters or target wavefunction")
    matrices = {
        name: torch.stack(draws, dim=1).double().numpy()
        for name, draws in {**traces, **replica_traces}.items()
    }
    diagnostics = diagnose_chain_traces(
        {name: matrices[name] for name in traces}, min_draws=min_draws
    )
    energy_values = matrices["energy_real"]
    energy_mean = float(energy_values.mean())
    estimator_variance = float(energy_values.var(ddof=1))
    energy_a_values = torch.complex(
        torch.from_numpy(matrices["energy_replica_a_real"].reshape(-1)),
        torch.from_numpy(matrices["energy_replica_a_imag"].reshape(-1)),
    )
    energy_b_values = torch.complex(
        torch.from_numpy(matrices["energy_replica_b_real"].reshape(-1)),
        torch.from_numpy(matrices["energy_replica_b_imag"].reshape(-1)),
    )
    variance_report = double_replica_variance(
        energy_a_values, energy_b_values
    )
    energy_ess = diagnostics["energy_real"]["ess"]
    energy_mc_se = (
        math.sqrt(estimator_variance / energy_ess)
        if energy_ess is not None and energy_ess > 0 else None
    )
    imaginary_values = matrices["energy_imag"]
    imaginary_variance = float(imaginary_values.var(ddof=1))
    imaginary_ess = diagnostics["energy_imag"]["ess"]
    imaginary_mc_se = (
        math.sqrt(imaginary_variance / imaginary_ess)
        if imaginary_ess is not None and imaginary_ess > 0 else None
    )
    report = {
        "seed": seed,
        "parameter_version": fixed_version,
        "trainable_parameters_unchanged": trainable_parameters_unchanged,
        "target_wavefunction_unchanged": target_wavefunction_unchanged,
        "anchor_log_psi_max_abs_change": target_difference,
        "surrogate_recalibration_allowed": True,
        "fixed_target_convergence_required": bool(convergence_recovery),
        "fixed_target_convergence_verified": convergence_verified,
        "fixed_target_convergence": (
            None
            if convergence_report is None
            else convergence_report["recovery"]
        ),
        "num_chains": num_chains,
        "warmup_sweeps": warmup_sweeps,
        "retained_draws_per_chain": retained_draws,
        "sweeps_between_retained_draws": sweeps_between,
        "local_energy_mode": "exact" if exact_local_energy else "stochastic_residual",
        "residual_samples": residual_samples,
        "energy": energy_mean,
        "energy_per_site": energy_mean / model.hcfg.n_sites,
        "energy_variance": variance_report["physical_variance_estimate"],
        "energy_estimator_variance": estimator_variance,
        **variance_report,
        # Keep the producer contract explicit even though the replica report
        # also carries this value.
        "sample_count": int(matrices["energy_real"].size),
        "energy_mc_standard_error": energy_mc_se,
        "energy_mc_standard_error_per_site": (
            None if energy_mc_se is None else energy_mc_se / model.hcfg.n_sites
        ),
        "imaginary_energy_mean": float(matrices["energy_imag"].mean()),
        "imaginary_energy_estimator_variance": imaginary_variance,
        "imaginary_energy_ess": imaginary_ess,
        "imaginary_energy_mc_standard_error": imaginary_mc_se,
        "elapsed_seconds": elapsed,
        "energy_ess_per_second": (
            None if energy_ess is None else energy_ess / elapsed
        ),
        "diagnostics": diagnostics,
        "sampler": sampler.stats.as_dict(),
        "connected_move_cache": sampler.move_cache.diagnostics(),
        "local_energy_counters": estimator.counter_snapshot(),
        "replica_local_energy_counters": (
            None
            if replica_estimator is None
            else replica_estimator.counter_snapshot()
        ),
    }
    return report, matrices


def combine_frozen_evaluations(
    model: SamplerAwareNSANQS,
    seed_reports: list[dict[str, object]],
    seed_traces: list[dict[str, np.ndarray]],
    *,
    min_draws: int,
) -> dict[str, object]:
    if not seed_reports:
        raise ValueError("at least one frozen evaluation is required")
    names = seed_traces[0].keys()
    combined = {
        name: np.concatenate([traces[name] for traces in seed_traces], axis=0)
        for name in names
    }
    diagnostics = diagnose_chain_traces(
        {
            name: values
            for name, values in combined.items()
            if not name.startswith("energy_replica_")
        },
        min_draws=min_draws,
    )
    energy = combined["energy_real"]
    mean = float(energy.mean())
    estimator_variance = float(energy.var(ddof=1))
    replica_a = torch.complex(
        torch.from_numpy(combined["energy_replica_a_real"].reshape(-1)),
        torch.from_numpy(combined["energy_replica_a_imag"].reshape(-1)),
    )
    replica_b = torch.complex(
        torch.from_numpy(combined["energy_replica_b_real"].reshape(-1)),
        torch.from_numpy(combined["energy_replica_b_imag"].reshape(-1)),
    )
    variance_report = double_replica_variance(replica_a, replica_b)
    ess = diagnostics["energy_real"]["ess"]
    mc_se = (
        math.sqrt(estimator_variance / ess)
        if ess is not None and ess > 0 else None
    )
    imaginary = combined["energy_imag"]
    imaginary_variance = float(imaginary.var(ddof=1))
    imaginary_ess = diagnostics["energy_imag"]["ess"]
    imaginary_mc_se = (
        math.sqrt(imaginary_variance / imaginary_ess)
        if imaginary_ess is not None and imaginary_ess > 0 else None
    )
    seed_means = np.asarray([row["energy"] for row in seed_reports], dtype=np.float64)
    between_seed_se = (
        float(seed_means.std(ddof=1) / math.sqrt(len(seed_means)))
        if len(seed_means) >= 2 else None
    )
    total_elapsed = sum(float(row["elapsed_seconds"]) for row in seed_reports)
    return {
        "independent_seed_count": len(seed_reports),
        "combined_chain_count": int(combined["energy_real"].shape[0]),
        "retained_draws_per_chain": int(combined["energy_real"].shape[1]),
        "energy": mean,
        "energy_per_site": mean / model.hcfg.n_sites,
        "energy_variance": variance_report["physical_variance_estimate"],
        "energy_estimator_variance": estimator_variance,
        **variance_report,
        "sample_count": int(combined["energy_real"].size),
        "energy_mc_standard_error": mc_se,
        "energy_mc_standard_error_per_site": (
            None if mc_se is None else mc_se / model.hcfg.n_sites
        ),
        "between_seed_standard_error": between_seed_se,
        "between_seed_energy_range": float(np.ptp(seed_means)),
        "imaginary_energy_mean": float(combined["energy_imag"].mean()),
        "imaginary_energy_estimator_variance": imaginary_variance,
        "imaginary_energy_ess": imaginary_ess,
        "imaginary_energy_mc_standard_error": imaginary_mc_se,
        "total_elapsed_seconds": total_elapsed,
        "energy_ess_per_second": (
            None if ess is None else ess / total_elapsed
        ),
        "diagnostics": diagnostics,
    }

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import string
from typing import Any


PAIRED_EVIDENCE_SCHEMA_VERSION = 1
FORMAL_PAIRED_MIN_SIGMA = 3.0
FORMAL_PAIRED_MIN_SEED_COUNT = 3
FORMAL_PAIRED_MIN_RETAINED_DRAWS = 256
FORMAL_PAIRED_MIN_ESS_FRACTION = 0.30
FORMAL_PAIRED_MAX_SPLIT_RHAT = 1.05
FORMAL_PAIRED_MIN_CHAIN_ACCEPTANCE = 0.05
FORMAL_PAIRED_MAX_CHAIN_ACCEPTANCE = 0.95
FORMAL_PAIRED_MAX_VARIANCE_INCREASE = 0.0
FORMAL_PAIRED_MIN_CONSISTENT_SEED_FRACTION = 2.0 / 3.0
FORMAL_PAIRED_MAX_ABS_IMAGINARY_ENERGY = 1e-4
FORMAL_PAIRED_IMAGINARY_CONFIDENCE_SIGMA = 3.0
FORMAL_PAIRED_MAX_IMAGINARY_STANDARD_ERROR = 5e-3

# Every RNG used by one frozen-evaluation stream is derived from the base seed
# by one of these nonnegative offsets.  Keeping the resulting values in the
# unique 32-bit CPU-generator domain avoids distinct CLI integers that produce
# bitwise-identical streams in PyTorch.
FROZEN_EVALUATION_MAX_SEED_OFFSET = 9_000_001
FROZEN_EVALUATION_MAX_BASE_SEED = (
    2**32 - 1 - FROZEN_EVALUATION_MAX_SEED_OFFSET
)


def validate_independent_evaluation_seeds(seeds: object) -> list[int]:
    """Return safe independent base seeds or fail closed on RNG aliases."""

    if not isinstance(seeds, (list, tuple)) or not seeds:
        raise ValueError("at least one evaluation seed is required")
    normalized: list[int] = []
    for seed in seeds:
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError("evaluation seeds must be integers")
        value = int(seed)
        if not 0 <= value <= FROZEN_EVALUATION_MAX_BASE_SEED:
            raise ValueError(
                "evaluation seeds must lie in the collision-safe range "
                f"[0, {FROZEN_EVALUATION_MAX_BASE_SEED}]"
            )
        normalized.append(value)
    if len(set(normalized)) != len(normalized):
        raise ValueError("evaluation seeds must identify unique RNG streams")
    return normalized


def _read_stable_file_bytes(path: str | Path) -> bytes:
    """Capture one descriptor snapshot and reject in-place modification."""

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
        raise RuntimeError("file changed while it was being read")
    return payload


def file_sha256(path: str | Path) -> str:
    """Return the SHA-256 digest of one stable file snapshot."""

    return hashlib.sha256(_read_stable_file_bytes(path)).hexdigest()


def load_json_object_with_sha256(
    path: str | Path,
) -> tuple[dict[str, Any], str]:
    """Parse JSON and bind its digest to the exact parsed byte snapshot."""

    encoded = _read_stable_file_bytes(path)
    payload = json.loads(encoded.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload, hashlib.sha256(encoded).hexdigest()


def load_json_object(path: str | Path) -> dict[str, Any]:
    payload, _ = load_json_object_with_sha256(path)
    return payload


def write_strict_json(path: str | Path, payload: dict[str, Any]) -> None:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    )
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(encoded + "\n", encoding="utf-8")
    temporary.replace(output)


def _finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _sha256_string(value: object) -> bool:
    return bool(
        isinstance(value, str)
        and len(value) == 64
        and all(character in string.hexdigits for character in value)
    )


def _positive_int(value: object) -> bool:
    return bool(
        isinstance(value, int)
        and not isinstance(value, bool)
        and value > 0
    )


def _seed_map(report: dict[str, Any]) -> dict[int, dict[str, Any]]:
    rows = report.get("seed_reports")
    if not isinstance(rows, list):
        return {}
    mapped: dict[int, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("seed"), int):
            return {}
        seed = int(row["seed"])
        if seed in mapped:
            return {}
        mapped[seed] = row
    return mapped


def _seed_configuration(row: dict[str, Any]) -> tuple[object, ...]:
    return (
        row.get("num_chains"),
        row.get("warmup_sweeps"),
        row.get("retained_draws_per_chain"),
        row.get("sweeps_between_retained_draws"),
        row.get("local_energy_mode"),
    )


def _diagnostic_quality(
    row: dict[str, Any],
    *,
    min_ess_fraction: float,
    max_split_rhat: float,
    min_chain_acceptance: float,
    max_chain_acceptance: float,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    expected_chains = row.get("num_chains")
    expected_draws = row.get("retained_draws_per_chain")
    if not _positive_int(expected_chains) or not _positive_int(expected_draws):
        reasons.append("sampling_shape_malformed")
    if not bool(row.get("fixed_target_convergence_verified", False)):
        reasons.append("fixed_target_convergence_not_verified")
    if not bool(row.get("trainable_parameters_unchanged", False)):
        reasons.append("trainable_parameters_changed")
    if not bool(row.get("target_wavefunction_unchanged", False)):
        reasons.append("target_wavefunction_changed")
    sampler = row.get("sampler")
    if not isinstance(sampler, dict):
        reasons.append("sampler_statistics_missing")
    else:
        acceptance_min = sampler.get("chain_acceptance_min")
        acceptance_max = sampler.get("chain_acceptance_max")
        if (
            not _finite_number(acceptance_min)
            or not _finite_number(acceptance_max)
            or float(acceptance_min) < min_chain_acceptance
            or float(acceptance_max) > max_chain_acceptance
        ):
            reasons.append("chain_acceptance_out_of_bounds")
        if sampler.get("chains_without_legal_proposals"):
            reasons.append("chains_without_legal_proposals")
        if sampler.get("chains_without_accepts"):
            reasons.append("chains_without_accepts")
    diagnostics = row.get("diagnostics")
    if not isinstance(diagnostics, dict):
        return False, reasons + ["diagnostics_missing"]
    for name in (
        "energy_real",
        "log_probability",
        "doublon_count",
        "staggered_spin",
    ):
        diagnostic = diagnostics.get(name)
        if not isinstance(diagnostic, dict) or not bool(
            diagnostic.get("estimate_available", False)
        ):
            reasons.append(f"{name}:estimate_unavailable")
            continue
        chains = diagnostic.get("chains")
        draws = diagnostic.get("draws_per_chain")
        ess = diagnostic.get("ess")
        rhat = diagnostic.get("split_rhat")
        if (
            not _positive_int(chains)
            or not _positive_int(draws)
            or not _finite_number(ess)
            or not _finite_number(rhat)
        ):
            reasons.append(f"{name}:malformed")
            continue
        if chains != expected_chains or draws != expected_draws:
            reasons.append(f"{name}:sampling_shape_mismatch")
        total = float(chains) * float(draws)
        ess_fraction = float(ess) / total if total > 0.0 else 0.0
        if ess_fraction < min_ess_fraction:
            reasons.append(f"{name}:ess_fraction_below_threshold")
        if float(rhat) > max_split_rhat:
            reasons.append(f"{name}:split_rhat_above_threshold")
    return not reasons, reasons


def _combined_diagnostic_quality(
    row: dict[str, Any],
    *,
    min_ess_fraction: float,
    max_split_rhat: float,
    expected_chains: int,
    expected_draws: int,
) -> tuple[bool, list[str]]:
    """Check pooled chains so between-evaluation-seed disagreement cannot hide."""

    reasons: list[str] = []
    diagnostics = row.get("diagnostics")
    if not isinstance(diagnostics, dict):
        return False, ["diagnostics_missing"]
    for name in (
        "energy_real",
        "log_probability",
        "doublon_count",
        "staggered_spin",
    ):
        diagnostic = diagnostics.get(name)
        if not isinstance(diagnostic, dict) or not bool(
            diagnostic.get("estimate_available", False)
        ):
            reasons.append(f"{name}:estimate_unavailable")
            continue
        chains = diagnostic.get("chains")
        draws = diagnostic.get("draws_per_chain")
        ess = diagnostic.get("ess")
        rhat = diagnostic.get("split_rhat")
        if (
            not _positive_int(chains)
            or not _positive_int(draws)
            or not _finite_number(ess)
            or not _finite_number(rhat)
        ):
            reasons.append(f"{name}:malformed")
            continue
        if chains != expected_chains or draws != expected_draws:
            reasons.append(f"{name}:sampling_shape_mismatch")
        total = float(chains) * float(draws)
        ess_fraction = float(ess) / total if total > 0.0 else 0.0
        if ess_fraction < min_ess_fraction:
            reasons.append(f"{name}:ess_fraction_below_threshold")
        if float(rhat) > max_split_rhat:
            reasons.append(f"{name}:split_rhat_above_threshold")
    return not reasons, reasons


def _energy_standard_error_quality(
    row: dict[str, Any],
) -> tuple[bool, list[str]]:
    """Cross-check the energy MC error against variance and diagnostic ESS."""

    diagnostics = row.get("diagnostics")
    diagnostic = (
        diagnostics.get("energy_real")
        if isinstance(diagnostics, dict) else None
    )
    if not isinstance(diagnostic, dict):
        return False, ["diagnostics_missing"]
    variance = row.get("energy_estimator_variance")
    standard_error = row.get("energy_mc_standard_error")
    ess = diagnostic.get("ess")
    if not all(
        _finite_number(value) for value in (variance, standard_error, ess)
    ):
        return False, ["statistics_nonfinite"]
    if float(variance) < 0.0 or float(ess) <= 0.0:
        return False, ["statistics_invalid"]
    expected = math.sqrt(float(variance) / float(ess))
    if not math.isclose(
        float(standard_error), expected, rel_tol=1e-9, abs_tol=1e-12
    ):
        return False, ["standard_error_inconsistent"]
    return True, []


def _physical_variance_quality(
    row: dict[str, Any],
    *,
    expected_sample_count: int,
) -> tuple[bool, list[str]]:
    """Verify the saved replica-variance point estimate and availability flags."""

    reasons: list[str] = []
    if not bool(row.get("physical_variance_available", False)):
        reasons.append("unavailable")
    if not bool(row.get("finite", False)):
        reasons.append("nonfinite_flag")
    estimate = row.get("physical_variance_estimate")
    raw = row.get("physical_variance_raw")
    if not _finite_number(estimate) or not _finite_number(raw):
        reasons.append("estimate_nonfinite")
    elif (
        float(estimate) < 0.0
        or float(raw) < 0.0
        or not math.isclose(
            float(estimate), float(raw), rel_tol=1e-10, abs_tol=1e-12
        )
    ):
        reasons.append("estimate_inconsistent")
    sample_count = row.get("sample_count")
    if (
        not _positive_int(sample_count)
        or int(sample_count) != expected_sample_count
    ):
        reasons.append("sample_count_mismatch")
    return not reasons, reasons


def _imaginary_energy_quality(
    row: dict[str, Any],
    *,
    expected_chains: int,
    expected_draws: int,
    min_ess_fraction: float,
    max_split_rhat: float,
    max_abs_imaginary_energy: float,
    imaginary_energy_confidence_sigma: float,
    max_imaginary_energy_standard_error: float,
) -> tuple[bool, list[str]]:
    """Check zero compatibility at bounded precision using saved chain stats."""

    reasons: list[str] = []
    mean = row.get("imaginary_energy_mean")
    diagnostics = row.get("diagnostics")
    diagnostic = (
        diagnostics.get("energy_imag")
        if isinstance(diagnostics, dict) else None
    )
    if not _finite_number(mean):
        return False, ["mean_nonfinite"]
    if not isinstance(diagnostic, dict):
        return False, ["statistics_unavailable"]
    chains = diagnostic.get("chains")
    draws = diagnostic.get("draws_per_chain")
    if (
        not _positive_int(chains)
        or not _positive_int(draws)
        or chains != expected_chains
        or draws != expected_draws
    ):
        return False, ["sampling_shape_mismatch"]
    status = diagnostic.get("status")
    if status == "constant_trace":
        if abs(float(mean)) > max_abs_imaginary_energy:
            reasons.append("constant_trace_out_of_bounds")
        return not reasons, reasons
    if not bool(diagnostic.get("estimate_available", False)):
        return False, ["statistics_unavailable"]
    variance = row.get("imaginary_energy_estimator_variance")
    within = diagnostic.get("within_chain_variance")
    between = diagnostic.get("between_chain_variance")
    reconstructed_variance = None
    if all(_finite_number(value) for value in (within, between)):
        total = chains * draws
        reconstructed_variance = (
            chains * (draws - 1) * float(within)
            + (chains - 1) * float(between)
        ) / (total - 1)
    if not _finite_number(variance):
        variance = reconstructed_variance
    elif (
        reconstructed_variance is not None
        and not math.isclose(
            float(variance),
            reconstructed_variance,
            rel_tol=1e-9,
            abs_tol=1e-12,
        )
    ):
        reasons.append("variance_inconsistent")
    diagnostic_ess = diagnostic.get("ess")
    ess = row.get("imaginary_energy_ess")
    if not _finite_number(ess):
        ess = diagnostic_ess
    elif (
        _finite_number(diagnostic_ess)
        and not math.isclose(
            float(ess), float(diagnostic_ess), rel_tol=1e-9, abs_tol=1e-12
        )
    ):
        reasons.append("ess_inconsistent")
    standard_error = row.get("imaginary_energy_mc_standard_error")
    if (
        not _finite_number(standard_error)
        and _finite_number(variance)
        and _finite_number(ess)
        and float(variance) >= 0.0
        and float(ess) > 0.0
    ):
        standard_error = math.sqrt(float(variance) / float(ess))
    rhat = diagnostic.get("split_rhat")
    if not all(
        _finite_number(value)
        for value in (variance, ess, standard_error, rhat)
    ):
        return False, ["statistics_nonfinite"]
    if float(variance) < 0.0 or float(ess) <= 0.0:
        return False, ["statistics_invalid"]
    expected_standard_error = math.sqrt(float(variance) / float(ess))
    if not math.isclose(
        float(standard_error),
        expected_standard_error,
        rel_tol=1e-9,
        abs_tol=1e-12,
    ):
        reasons.append("standard_error_inconsistent")
    ess_fraction = float(ess) / (chains * draws)
    if ess_fraction < min_ess_fraction:
        reasons.append("ess_fraction_below_threshold")
    if float(rhat) > max_split_rhat:
        reasons.append("split_rhat_above_threshold")
    if float(standard_error) > max_imaginary_energy_standard_error:
        reasons.append("standard_error_above_threshold")
    if abs(float(mean)) > (
        max_abs_imaginary_energy
        + imaginary_energy_confidence_sigma * float(standard_error)
    ):
        reasons.append("statistically_nonzero")
    return not reasons, reasons


def _source_release(report: dict[str, Any]) -> object:
    provenance = report.get("provenance")
    if not isinstance(provenance, dict):
        return None
    release = provenance.get("release")
    return release.get("release_id") if isinstance(release, dict) else None


def _provenance_field(report: dict[str, Any], name: str) -> object:
    provenance = report.get("provenance")
    return provenance.get(name) if isinstance(provenance, dict) else None


def build_paired_nsa_evidence(
    full: dict[str, Any],
    ablated: dict[str, Any],
    *,
    full_report_sha256: str,
    ablated_report_sha256: str,
    comparison_source_sha256: str,
    min_sigma: float = 3.0,
    max_variance_increase: float = 0.0,
    min_consistent_seed_fraction: float = 2.0 / 3.0,
    min_retained_draws: int = 256,
    min_ess_fraction: float = 0.30,
    max_split_rhat: float = 1.05,
    min_chain_acceptance: float = 0.05,
    max_chain_acceptance: float = 0.95,
    max_abs_imaginary_energy: float = 1e-4,
    imaginary_energy_confidence_sigma: float = 3.0,
    max_imaginary_energy_standard_error: float = 5e-3,
    require_exact_local_energy: bool = True,
) -> dict[str, Any]:
    """Compare a frozen full-NSA target with its residual-ablated control.

    The comparison is deliberately independent of training-window statistics.
    It can authorize a later Stage-2-to-Stage-3 resume only when both reports
    are bound to the same checkpoint bytes and the same source tree.
    """

    if not _finite_number(min_sigma) or min_sigma <= 0.0:
        raise ValueError("min_sigma must be positive")
    if not _finite_number(max_variance_increase) or max_variance_increase < 0.0:
        raise ValueError("max_variance_increase must be nonnegative")
    if not 0.0 < min_consistent_seed_fraction <= 1.0:
        raise ValueError("min_consistent_seed_fraction must lie in (0, 1]")
    if (
        not isinstance(min_retained_draws, int)
        or isinstance(min_retained_draws, bool)
        or min_retained_draws < 1
    ):
        raise ValueError("min_retained_draws must be a positive integer")
    if not 0.0 < min_ess_fraction <= 1.0:
        raise ValueError("min_ess_fraction must lie in (0, 1]")
    if not _finite_number(max_split_rhat) or max_split_rhat < 1.0:
        raise ValueError("max_split_rhat must be at least one")
    if not 0.0 <= min_chain_acceptance < max_chain_acceptance <= 1.0:
        raise ValueError("invalid chain-acceptance bounds")
    if (
        not _finite_number(max_abs_imaginary_energy)
        or max_abs_imaginary_energy < 0.0
    ):
        raise ValueError("imaginary-energy tolerance must be nonnegative")
    if (
        not _finite_number(imaginary_energy_confidence_sigma)
        or imaginary_energy_confidence_sigma <= 0.0
    ):
        raise ValueError("imaginary-energy confidence sigma must be positive")
    if (
        not _finite_number(max_imaginary_energy_standard_error)
        or max_imaginary_energy_standard_error <= 0.0
    ):
        raise ValueError("imaginary-energy standard-error ceiling must be positive")

    validation_reasons: list[str] = []
    if full.get("target_variant") != "full_nsa":
        validation_reasons.append("full_report_target_variant_mismatch")
    if ablated.get("target_variant") != "nsa_residual_ablated":
        validation_reasons.append("ablated_report_target_variant_mismatch")
    if not bool(full.get("frozen_parameters_verified", False)):
        validation_reasons.append("full_report_not_frozen")
    if not bool(ablated.get("frozen_parameters_verified", False)):
        validation_reasons.append("ablated_report_not_frozen")

    full_checkpoint_hash = full.get("checkpoint_sha256")
    ablated_checkpoint_hash = ablated.get("checkpoint_sha256")
    checkpoint_identity_verified = bool(
        isinstance(full_checkpoint_hash, str)
        and len(full_checkpoint_hash) == 64
        and full_checkpoint_hash == ablated_checkpoint_hash
    )
    legacy_checkpoint_path_match = bool(
        isinstance(full.get("checkpoint"), str)
        and full.get("checkpoint") == ablated.get("checkpoint")
    )
    if not checkpoint_identity_verified and not legacy_checkpoint_path_match:
        validation_reasons.append("checkpoint_identity_mismatch")

    source_fields = (
        full.get("checkpoint_source_sha256"),
        full.get("evaluation_source_sha256"),
        ablated.get("checkpoint_source_sha256"),
        ablated.get("evaluation_source_sha256"),
    )
    report_source_identity_verified = bool(
        all(isinstance(value, str) and len(value) == 64 for value in source_fields)
        and len(set(source_fields)) == 1
    )
    if not report_source_identity_verified:
        validation_reasons.append("source_identity_mismatch")
    end_to_end_source_identity_verified = bool(
        report_source_identity_verified
        and isinstance(comparison_source_sha256, str)
        and len(comparison_source_sha256) == 64
        and comparison_source_sha256 == source_fields[0]
    )
    if _source_release(full) != _source_release(ablated):
        validation_reasons.append("release_identity_mismatch")
    for field in ("physics_sha256", "experiment_contract_sha256"):
        full_value = _provenance_field(full, field)
        ablated_value = _provenance_field(ablated, field)
        if (
            not isinstance(full_value, str)
            or len(full_value) != 64
            or full_value != ablated_value
        ):
            validation_reasons.append(f"{field}_mismatch")
    if full.get("training_seed") != ablated.get("training_seed"):
        validation_reasons.append("training_seed_mismatch")
    if full.get("checkpoint_completed_steps") != ablated.get(
        "checkpoint_completed_steps"
    ):
        validation_reasons.append("checkpoint_step_mismatch")

    full_version = full.get("parameter_version")
    derivation = ablated.get("target_derivation")
    if not isinstance(derivation, dict):
        validation_reasons.append("ablation_derivation_missing")
    else:
        if derivation.get("parent_parameter_version") != full_version:
            validation_reasons.append("ablation_parent_version_mismatch")
        if not bool(derivation.get("local_and_reference_parameters_unchanged", False)):
            validation_reasons.append("ablation_changed_local_or_reference_parameters")
        if not bool(derivation.get("exact_local_target_path_enabled", False)):
            validation_reasons.append("ablation_exact_local_target_path_missing")

    full_seeds = _seed_map(full)
    ablated_seeds = _seed_map(ablated)
    declared_full_seeds = full.get("evaluation_seeds")
    declared_ablated_seeds = ablated.get("evaluation_seeds")
    if (
        not full_seeds
        or full_seeds.keys() != ablated_seeds.keys()
        or declared_full_seeds != declared_ablated_seeds
        or list(full_seeds) != list(declared_full_seeds or [])
    ):
        validation_reasons.append("evaluation_seed_mismatch")
    try:
        validate_independent_evaluation_seeds(declared_full_seeds)
    except ValueError:
        validation_reasons.append("evaluation_seed_streams_not_independent")

    configuration_match = True
    exact_local_energy_verified = True
    for seed, full_row in full_seeds.items():
        ablated_row = ablated_seeds.get(seed, {})
        if _seed_configuration(full_row) != _seed_configuration(ablated_row):
            configuration_match = False
        if (
            full_row.get("local_energy_mode") != "exact"
            or ablated_row.get("local_energy_mode") != "exact"
        ):
            exact_local_energy_verified = False
    full_combined = full.get("combined")
    ablated_combined = ablated.get("combined")
    if not isinstance(full_combined, dict) or not isinstance(ablated_combined, dict):
        validation_reasons.append("combined_report_missing")
        full_combined = {}
        ablated_combined = {}
    for name in (
        "independent_seed_count",
        "combined_chain_count",
        "retained_draws_per_chain",
        "sample_count",
    ):
        if full_combined.get(name) != ablated_combined.get(name):
            configuration_match = False
    if not configuration_match:
        validation_reasons.append("evaluation_configuration_mismatch")
    if require_exact_local_energy and not exact_local_energy_verified:
        validation_reasons.append("exact_local_energy_not_verified")

    quality_reasons: list[str] = []
    for variant, rows in (("full", full_seeds), ("ablated", ablated_seeds)):
        for seed, row in rows.items():
            retained_draws = row.get("retained_draws_per_chain")
            if (
                not _positive_int(retained_draws)
                or int(retained_draws) < min_retained_draws
            ):
                quality_reasons.append(
                    f"{variant}:seed_{seed}:insufficient_retained_draws"
                )
            passed, reasons = _diagnostic_quality(
                row,
                min_ess_fraction=min_ess_fraction,
                max_split_rhat=max_split_rhat,
                min_chain_acceptance=min_chain_acceptance,
                max_chain_acceptance=max_chain_acceptance,
            )
            if not passed:
                quality_reasons.extend(
                    f"{variant}:seed_{seed}:{reason}" for reason in reasons
                )
            energy_error_passed, energy_error_reasons = (
                _energy_standard_error_quality(row)
            )
            if not energy_error_passed:
                quality_reasons.extend(
                    f"{variant}:seed_{seed}:energy_real:{reason}"
                    for reason in energy_error_reasons
                )
            expected_seed_samples = (
                int(row["num_chains"])
                * int(row["retained_draws_per_chain"])
                if (
                    _positive_int(row.get("num_chains"))
                    and _positive_int(row.get("retained_draws_per_chain"))
                ) else -1
            )
            variance_passed, variance_reasons = _physical_variance_quality(
                row, expected_sample_count=expected_seed_samples
            )
            if not variance_passed:
                quality_reasons.extend(
                    f"{variant}:seed_{seed}:physical_variance:{reason}"
                    for reason in variance_reasons
                )
            imaginary_passed, imaginary_reasons = _imaginary_energy_quality(
                row,
                expected_chains=(
                    row["num_chains"]
                    if _positive_int(row.get("num_chains")) else -1
                ),
                expected_draws=(
                    row["retained_draws_per_chain"]
                    if _positive_int(row.get("retained_draws_per_chain"))
                    else -1
                ),
                min_ess_fraction=min_ess_fraction,
                max_split_rhat=max_split_rhat,
                max_abs_imaginary_energy=max_abs_imaginary_energy,
                imaginary_energy_confidence_sigma=(
                    imaginary_energy_confidence_sigma
                ),
                max_imaginary_energy_standard_error=(
                    max_imaginary_energy_standard_error
                ),
            )
            if not imaginary_passed:
                quality_reasons.extend(
                    f"{variant}:seed_{seed}:energy_imag:{reason}"
                    for reason in imaginary_reasons
                )
    required_combined = (
        "energy",
        "energy_mc_standard_error",
        "physical_variance_estimate",
    )
    if not all(
        _finite_number(full_combined.get(name))
        and _finite_number(ablated_combined.get(name))
        for name in required_combined
    ):
        validation_reasons.append("combined_energy_or_variance_malformed")
    for variant, combined_row in (
        ("full", full_combined),
        ("ablated", ablated_combined),
    ):
        combined_retained_draws = combined_row.get(
            "retained_draws_per_chain"
        )
        if (
            not _positive_int(combined_retained_draws)
            or int(combined_retained_draws) < min_retained_draws
        ):
            quality_reasons.append(
                f"{variant}:combined:insufficient_retained_draws"
            )
        passed, reasons = _combined_diagnostic_quality(
            combined_row,
            min_ess_fraction=min_ess_fraction,
            max_split_rhat=max_split_rhat,
            expected_chains=(
                combined_row["combined_chain_count"]
                if _positive_int(combined_row.get("combined_chain_count"))
                else -1
            ),
            expected_draws=(
                combined_row["retained_draws_per_chain"]
                if _positive_int(
                    combined_row.get("retained_draws_per_chain")
                ) else -1
            ),
        )
        if not passed:
            quality_reasons.extend(
                f"{variant}:combined:{reason}" for reason in reasons
            )
        energy_error_passed, energy_error_reasons = (
            _energy_standard_error_quality(combined_row)
        )
        if not energy_error_passed:
            quality_reasons.extend(
                f"{variant}:combined:energy_real:{reason}"
                for reason in energy_error_reasons
            )
        expected_combined_samples = (
            int(combined_row["combined_chain_count"])
            * int(combined_row["retained_draws_per_chain"])
            if (
                _positive_int(combined_row.get("combined_chain_count"))
                and _positive_int(
                    combined_row.get("retained_draws_per_chain")
                )
            ) else -1
        )
        variance_passed, variance_reasons = _physical_variance_quality(
            combined_row, expected_sample_count=expected_combined_samples
        )
        if not variance_passed:
            quality_reasons.extend(
                f"{variant}:combined:physical_variance:{reason}"
                for reason in variance_reasons
            )
        imaginary_passed, imaginary_reasons = _imaginary_energy_quality(
            combined_row,
            expected_chains=(
                combined_row["combined_chain_count"]
                if _positive_int(combined_row.get("combined_chain_count"))
                else -1
            ),
            expected_draws=(
                combined_row["retained_draws_per_chain"]
                if _positive_int(
                    combined_row.get("retained_draws_per_chain")
                ) else -1
            ),
            min_ess_fraction=min_ess_fraction,
            max_split_rhat=max_split_rhat,
            max_abs_imaginary_energy=max_abs_imaginary_energy,
            imaginary_energy_confidence_sigma=(
                imaginary_energy_confidence_sigma
            ),
            max_imaginary_energy_standard_error=(
                max_imaginary_energy_standard_error
            ),
        )
        if not imaginary_passed:
            quality_reasons.extend(
                f"{variant}:combined:energy_imag:{reason}"
                for reason in imaginary_reasons
            )
        if not bool(combined_row.get("physical_variance_available", False)):
            quality_reasons.append(
                f"{variant}:combined:physical_variance_unavailable"
            )
        standard_error = combined_row.get("energy_mc_standard_error")
        if not _finite_number(standard_error) or float(standard_error) <= 0.0:
            quality_reasons.append(
                f"{variant}:combined:energy_standard_error_nonpositive"
            )
    sampler_quality_verified = not quality_reasons

    for variant, rows, combined_row in (
        ("full", full_seeds, full_combined),
        ("ablated", ablated_seeds, ablated_combined),
    ):
        row_values = list(rows.values())
        sample_counts = [row.get("sample_count") for row in row_values]
        chain_counts = [row.get("num_chains") for row in row_values]
        retained_counts = [
            row.get("retained_draws_per_chain") for row in row_values
        ]
        energies = [row.get("energy") for row in row_values]
        if not (
            row_values
            and all(_positive_int(value) for value in sample_counts)
            and all(_positive_int(value) for value in chain_counts)
            and all(_positive_int(value) for value in retained_counts)
            and all(_finite_number(value) for value in energies)
        ):
            validation_reasons.append(
                f"{variant}_seed_summary_statistics_malformed"
            )
            continue
        if any(
            int(sample_count) != int(chain_count) * int(retained_count)
            for sample_count, chain_count, retained_count in zip(
                sample_counts, chain_counts, retained_counts
            )
        ):
            validation_reasons.append(
                f"{variant}_seed_sample_count_shape_mismatch"
            )
        expected_samples = sum(int(value) for value in sample_counts)
        expected_chains = sum(int(value) for value in chain_counts)
        weighted_energy = sum(
            float(energy) * int(count)
            for energy, count in zip(energies, sample_counts)
        ) / expected_samples
        combined_sample_count = combined_row.get("sample_count")
        combined_chain_count = combined_row.get("combined_chain_count")
        combined_seed_count = combined_row.get("independent_seed_count")
        combined_retained_draws = combined_row.get(
            "retained_draws_per_chain"
        )
        if (
            not _positive_int(combined_sample_count)
            or combined_sample_count != expected_samples
        ):
            validation_reasons.append(f"{variant}_combined_sample_count_mismatch")
        if (
            not _positive_int(combined_chain_count)
            or combined_chain_count != expected_chains
        ):
            validation_reasons.append(f"{variant}_combined_chain_count_mismatch")
        if (
            not _positive_int(combined_retained_draws)
            or not _positive_int(combined_sample_count)
            or not _positive_int(combined_chain_count)
            or combined_sample_count
            != combined_chain_count * combined_retained_draws
        ):
            validation_reasons.append(
                f"{variant}_combined_sample_shape_mismatch"
            )
        if (
            not _positive_int(combined_seed_count)
            or combined_seed_count != len(row_values)
        ):
            validation_reasons.append(f"{variant}_combined_seed_count_mismatch")
        if (
            not _finite_number(combined_row.get("energy"))
            or not math.isclose(
                float(combined_row["energy"]),
                weighted_energy,
                rel_tol=1e-10,
                abs_tol=1e-10,
            )
        ):
            validation_reasons.append(f"{variant}_combined_energy_mismatch")

    energy_delta = None
    energy_delta_standard_error = None
    pooled_independent_mc_z = None
    variance_delta = None
    variance_relative_change = None
    if not validation_reasons or set(validation_reasons) <= {
        "exact_local_energy_not_verified"
    }:
        full_energy = float(full_combined["energy"])
        ablated_energy = float(ablated_combined["energy"])
        full_se = float(full_combined["energy_mc_standard_error"])
        ablated_se = float(ablated_combined["energy_mc_standard_error"])
        if full_se <= 0.0 or ablated_se <= 0.0:
            validation_reasons.append("nonpositive_energy_standard_error")
        else:
            energy_delta = full_energy - ablated_energy
            energy_delta_standard_error = math.hypot(full_se, ablated_se)
            pooled_independent_mc_z = (
                -energy_delta / energy_delta_standard_error
            )
        full_variance = float(full_combined["physical_variance_estimate"])
        ablated_variance = float(ablated_combined["physical_variance_estimate"])
        if full_variance < 0.0 or ablated_variance < 0.0:
            validation_reasons.append("negative_physical_variance")
        else:
            variance_delta = full_variance - ablated_variance
            variance_relative_change = (
                variance_delta / ablated_variance
                if ablated_variance > 0.0
                else None
            )

    per_seed: list[dict[str, Any]] = []
    negative_seed_count = 0
    for seed in full_seeds:
        full_row = full_seeds[seed]
        ablated_row = ablated_seeds[seed]
        if not all(
            _finite_number(row.get(name))
            for row in (full_row, ablated_row)
            for name in ("energy", "energy_mc_standard_error")
        ):
            validation_reasons.append(f"seed_{seed}:energy_or_error_malformed")
            continue
        delta = float(full_row["energy"]) - float(ablated_row["energy"])
        delta_se = math.hypot(
            float(full_row["energy_mc_standard_error"]),
            float(ablated_row["energy_mc_standard_error"]),
        )
        seed_z = -delta / delta_se if delta_se > 0.0 else None
        if delta < 0.0:
            negative_seed_count += 1
        per_seed.append({
            "seed": seed,
            "full_energy": float(full_row["energy"]),
            "ablated_energy": float(ablated_row["energy"]),
            "energy_delta_full_minus_ablated": delta,
            "independent_mc_standard_error": delta_se,
            "improvement_z": seed_z,
            "full_physical_variance": full_row.get("physical_variance_estimate"),
            "ablated_physical_variance": ablated_row.get(
                "physical_variance_estimate"
            ),
        })
    consistent_seed_fraction = (
        negative_seed_count / len(full_seeds) if full_seeds else 0.0
    )
    full_ess_per_second = full_combined.get("energy_ess_per_second")
    ablated_ess_per_second = ablated_combined.get("energy_ess_per_second")
    retained_draw_values = [
        int(value)
        for value in (
            *(
                row.get("retained_draws_per_chain")
                for row in full_seeds.values()
            ),
            *(
                row.get("retained_draws_per_chain")
                for row in ablated_seeds.values()
            ),
            full_combined.get("retained_draws_per_chain"),
            ablated_combined.get("retained_draws_per_chain"),
        )
        if _positive_int(value)
    ]
    observed_min_retained_draws = (
        min(retained_draw_values) if retained_draw_values else None
    )
    full_slowdown_factor = (
        float(ablated_ess_per_second) / float(full_ess_per_second)
        if (
            _finite_number(full_ess_per_second)
            and _finite_number(ablated_ess_per_second)
            and float(full_ess_per_second) > 0.0
        ) else None
    )

    def recovery_mode_counts(rows: dict[int, dict[str, Any]]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for row in rows.values():
            recovery = row.get("fixed_target_convergence")
            mode = (
                recovery.get("mode")
                if isinstance(recovery, dict) else "unavailable"
            )
            label = str(mode)
            counts[label] = counts.get(label, 0) + 1
        return counts
    matched_seed_standard_error = None
    matched_evaluation_seed_z = None
    if len(per_seed) >= 2:
        deltas = [
            float(row["energy_delta_full_minus_ablated"])
            for row in per_seed
        ]
        delta_mean = sum(deltas) / len(deltas)
        delta_variance = sum(
            (value - delta_mean) ** 2 for value in deltas
        ) / (len(deltas) - 1)
        matched_seed_standard_error = math.sqrt(
            delta_variance / len(deltas)
        )
        if matched_seed_standard_error > 0.0 and energy_delta is not None:
            matched_evaluation_seed_z = (
                -energy_delta / matched_seed_standard_error
            )
    covariance_robust_standard_error_upper_bound = None
    covariance_robust_improvement_z_lower_bound = None
    if (
        energy_delta is not None
        and _finite_number(full_combined.get("energy_mc_standard_error"))
        and _finite_number(ablated_combined.get("energy_mc_standard_error"))
    ):
        # The two jobs reuse nominal evaluation seeds, but their chains target
        # different distributions and the cross-job covariance is unavailable.
        # Cauchy-Schwarz gives SE(delta) <= SE(full) + SE(ablated), so using the
        # sum is conservative for every possible covariance.
        covariance_robust_standard_error_upper_bound = (
            float(full_combined["energy_mc_standard_error"])
            + float(ablated_combined["energy_mc_standard_error"])
        )
        if covariance_robust_standard_error_upper_bound > 0.0:
            covariance_robust_improvement_z_lower_bound = (
                -energy_delta
                / covariance_robust_standard_error_upper_bound
            )

    analysis_valid = not validation_reasons
    variance_ok = bool(
        variance_delta is not None
        and variance_delta <= max_variance_increase
    )
    contribution_demonstrated = bool(
        analysis_valid
        and sampler_quality_verified
        and energy_delta is not None
        and energy_delta < 0.0
        and covariance_robust_improvement_z_lower_bound is not None
        and covariance_robust_improvement_z_lower_bound >= min_sigma
        and variance_ok
        and consistent_seed_fraction >= min_consistent_seed_fraction
    )
    significant_regression = bool(
        analysis_valid
        and sampler_quality_verified
        and energy_delta is not None
        and energy_delta > 0.0
        and covariance_robust_improvement_z_lower_bound is not None
        and covariance_robust_improvement_z_lower_bound <= -min_sigma
    )
    if contribution_demonstrated:
        classification = "nsa_contribution_demonstrated"
    elif significant_regression:
        classification = "nsa_significant_regression"
    elif analysis_valid and sampler_quality_verified:
        classification = "inconclusive"
    else:
        classification = "invalid_evidence"

    formal_policy_reasons: list[str] = []
    if min_sigma < FORMAL_PAIRED_MIN_SIGMA:
        formal_policy_reasons.append("min_sigma_below_release_policy")
    if len(full_seeds) < FORMAL_PAIRED_MIN_SEED_COUNT:
        formal_policy_reasons.append("insufficient_evaluation_seeds")
    if min_retained_draws < FORMAL_PAIRED_MIN_RETAINED_DRAWS:
        formal_policy_reasons.append("min_retained_draws_below_release_policy")
    if min_ess_fraction < FORMAL_PAIRED_MIN_ESS_FRACTION:
        formal_policy_reasons.append("min_ess_fraction_below_release_policy")
    if max_split_rhat > FORMAL_PAIRED_MAX_SPLIT_RHAT:
        formal_policy_reasons.append("max_split_rhat_above_release_policy")
    if min_chain_acceptance < FORMAL_PAIRED_MIN_CHAIN_ACCEPTANCE:
        formal_policy_reasons.append(
            "min_chain_acceptance_below_release_policy"
        )
    if max_chain_acceptance > FORMAL_PAIRED_MAX_CHAIN_ACCEPTANCE:
        formal_policy_reasons.append(
            "max_chain_acceptance_above_release_policy"
        )
    if max_variance_increase > FORMAL_PAIRED_MAX_VARIANCE_INCREASE:
        formal_policy_reasons.append("variance_nonregression_policy_weakened")
    if (
        min_consistent_seed_fraction
        < FORMAL_PAIRED_MIN_CONSISTENT_SEED_FRACTION
    ):
        formal_policy_reasons.append("seed_consistency_policy_weakened")
    if (
        max_abs_imaginary_energy
        > FORMAL_PAIRED_MAX_ABS_IMAGINARY_ENERGY
    ):
        formal_policy_reasons.append("imaginary_tolerance_policy_weakened")
    if not math.isclose(
        imaginary_energy_confidence_sigma,
        FORMAL_PAIRED_IMAGINARY_CONFIDENCE_SIGMA,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        formal_policy_reasons.append("imaginary_confidence_policy_changed")
    if (
        max_imaginary_energy_standard_error
        > FORMAL_PAIRED_MAX_IMAGINARY_STANDARD_ERROR
    ):
        formal_policy_reasons.append("imaginary_precision_policy_weakened")
    if not require_exact_local_energy:
        formal_policy_reasons.append("exact_local_energy_not_required")
    formal_transition_policy_verified = not formal_policy_reasons

    transition_authorized = bool(
        contribution_demonstrated
        and checkpoint_identity_verified
        and end_to_end_source_identity_verified
        and exact_local_energy_verified
        and formal_transition_policy_verified
    )
    authorization_reasons: list[str] = []
    if not contribution_demonstrated:
        authorization_reasons.append("nsa_contribution_not_demonstrated")
    if not checkpoint_identity_verified:
        authorization_reasons.append("checkpoint_bytes_not_verified")
    if not end_to_end_source_identity_verified:
        authorization_reasons.append("end_to_end_source_identity_not_verified")
    if not exact_local_energy_verified:
        authorization_reasons.append("exact_local_energy_not_verified")
    authorization_reasons.extend(
        f"formal_policy:{reason}" for reason in formal_policy_reasons
    )

    return {
        "schema_version": PAIRED_EVIDENCE_SCHEMA_VERSION,
        "inference_scope": (
            "frozen_checkpoint_residual_ablation_within_one_training_run"
        ),
        "analysis_valid": analysis_valid,
        "validation_reasons": list(dict.fromkeys(validation_reasons)),
        "quality_reasons": list(dict.fromkeys(quality_reasons)),
        "classification": classification,
        "nsa_contribution_demonstrated": contribution_demonstrated,
        "comparison": {
            "energy_full": full_combined.get("energy"),
            "energy_ablated": ablated_combined.get("energy"),
            "energy_delta_full_minus_ablated": energy_delta,
            "pooled_independent_mc_standard_error": (
                energy_delta_standard_error
            ),
            "pooled_independent_mc_z": pooled_independent_mc_z,
            "matched_evaluation_seed_standard_error": (
                matched_seed_standard_error
            ),
            "matched_evaluation_seed_t": matched_evaluation_seed_z,
            "matched_evaluation_seed_degrees_of_freedom": (
                len(per_seed) - 1 if len(per_seed) >= 2 else None
            ),
            "covariance_robust_standard_error_upper_bound": (
                covariance_robust_standard_error_upper_bound
            ),
            "covariance_robust_improvement_z_lower_bound": (
                covariance_robust_improvement_z_lower_bound
            ),
            "physical_variance_full": full_combined.get(
                "physical_variance_estimate"
            ),
            "physical_variance_ablated": ablated_combined.get(
                "physical_variance_estimate"
            ),
            "physical_variance_delta_full_minus_ablated": variance_delta,
            "physical_variance_relative_change": variance_relative_change,
            "variance_point_estimate_nonregression": variance_ok,
            "negative_energy_seed_count": negative_seed_count,
            "evaluation_seed_count": len(full_seeds),
            "consistent_seed_fraction": consistent_seed_fraction,
            "minimum_retained_draws_per_chain": (
                observed_min_retained_draws
            ),
            "per_seed": per_seed,
            "sampling_efficiency": {
                "full_energy_ess_per_second": full_ess_per_second,
                "ablated_energy_ess_per_second": ablated_ess_per_second,
                "full_runtime_slowdown_factor": full_slowdown_factor,
                "full_recovery_mode_counts": recovery_mode_counts(full_seeds),
                "ablated_recovery_mode_counts": recovery_mode_counts(
                    ablated_seeds
                ),
            },
        },
        "sampler_quality_verified": sampler_quality_verified,
        "formal_transition_policy_verified": (
            formal_transition_policy_verified
        ),
        "formal_transition_policy_reasons": formal_policy_reasons,
        "checkpoint_identity": {
            "verified_by_sha256": checkpoint_identity_verified,
            "legacy_path_match_only": (
                legacy_checkpoint_path_match and not checkpoint_identity_verified
            ),
            "checkpoint_sha256": (
                full_checkpoint_hash if checkpoint_identity_verified else None
            ),
            "checkpoint_filename": (
                Path(str(full.get("checkpoint"))).name
                if isinstance(full.get("checkpoint"), str) else None
            ),
            "completed_steps": full.get("checkpoint_completed_steps"),
            "training_seed": full.get("training_seed"),
            "parameter_version": full_version,
        },
        "source_identity": {
            "report_pair_verified": report_source_identity_verified,
            "end_to_end_verified": end_to_end_source_identity_verified,
            "verified": end_to_end_source_identity_verified,
            "evaluation_source_sha256": full.get("evaluation_source_sha256"),
            "checkpoint_source_sha256": full.get("checkpoint_source_sha256"),
            "release_id": _source_release(full),
            "comparison_source_sha256": comparison_source_sha256,
        },
        "input_reports": {
            "full_sha256": full_report_sha256,
            "ablated_sha256": ablated_report_sha256,
        },
        "thresholds": {
            "min_sigma": min_sigma,
            "max_variance_increase": max_variance_increase,
            "min_consistent_seed_fraction": min_consistent_seed_fraction,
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
            "require_exact_local_energy": require_exact_local_energy,
        },
        "stage2_transition_authorized": transition_authorized,
        "stage2_transition_blocking_reasons": authorization_reasons,
    }


def validate_stage2_evidence_for_resume(
    evidence: dict[str, Any],
    *,
    checkpoint_sha256: str,
    current_source_sha256: str,
    training_seed: int,
    parameter_version: int,
    completed_steps: int,
    required_sigma: float,
    required_min_ess_fraction: float,
    required_max_split_rhat: float,
    required_min_chain_acceptance: float,
    required_max_chain_acceptance: float,
) -> dict[str, Any]:
    """Fail closed unless paired evidence is bound to this exact resume state."""

    reasons: list[str] = []
    if evidence.get("schema_version") != PAIRED_EVIDENCE_SCHEMA_VERSION:
        reasons.append("unsupported_evidence_schema")
    if evidence.get("inference_scope") != (
        "frozen_checkpoint_residual_ablation_within_one_training_run"
    ):
        reasons.append("unsupported_inference_scope")
    if not bool(evidence.get("analysis_valid", False)):
        reasons.append("paired_analysis_invalid")
    if not bool(evidence.get("nsa_contribution_demonstrated", False)):
        reasons.append("nsa_contribution_not_demonstrated")
    if not bool(evidence.get("stage2_transition_authorized", False)):
        reasons.append("evidence_not_authorized_for_stage_transition")
    if evidence.get("classification") != "nsa_contribution_demonstrated":
        reasons.append("evidence_classification_mismatch")
    if evidence.get("validation_reasons") != []:
        reasons.append("evidence_validation_reasons_not_empty")
    if evidence.get("quality_reasons") != []:
        reasons.append("evidence_quality_reasons_not_empty")
    if not bool(evidence.get("sampler_quality_verified", False)):
        reasons.append("sampler_quality_not_verified")
    if evidence.get("stage2_transition_blocking_reasons") != []:
        reasons.append("stage2_transition_blockers_not_empty")
    if not bool(evidence.get("formal_transition_policy_verified", False)):
        reasons.append("formal_transition_policy_not_verified")
    if evidence.get("formal_transition_policy_reasons") != []:
        reasons.append("formal_transition_policy_reasons_not_empty")
    identity = evidence.get("checkpoint_identity")
    if not isinstance(identity, dict):
        reasons.append("checkpoint_identity_missing")
        identity = {}
    if identity.get("checkpoint_sha256") != checkpoint_sha256:
        reasons.append("checkpoint_sha256_mismatch")
    if not bool(identity.get("verified_by_sha256", False)):
        reasons.append("checkpoint_sha256_not_verified")
    if bool(identity.get("legacy_path_match_only", False)):
        reasons.append("legacy_checkpoint_identity_not_authorized")
    if identity.get("training_seed") != training_seed:
        reasons.append("training_seed_mismatch")
    if identity.get("parameter_version") != parameter_version:
        reasons.append("parameter_version_mismatch")
    if identity.get("completed_steps") != completed_steps:
        reasons.append("completed_steps_mismatch")
    source = evidence.get("source_identity")
    if not isinstance(source, dict):
        reasons.append("source_identity_missing")
        source = {}
    if source.get("comparison_source_sha256") != current_source_sha256:
        reasons.append("comparison_source_sha256_mismatch")
    if source.get("evaluation_source_sha256") != current_source_sha256:
        reasons.append("evaluation_source_sha256_mismatch")
    if source.get("checkpoint_source_sha256") != current_source_sha256:
        reasons.append("checkpoint_source_sha256_mismatch")
    if not bool(source.get("verified", False)):
        reasons.append("source_identity_not_verified")
    thresholds = evidence.get("thresholds")
    evidence_sigma = (
        thresholds.get("min_sigma") if isinstance(thresholds, dict) else None
    )
    required_effective_sigma = max(
        float(required_sigma), FORMAL_PAIRED_MIN_SIGMA
    )
    if (
        not _finite_number(evidence_sigma)
        or float(evidence_sigma) < required_effective_sigma
    ):
        reasons.append("evidence_sigma_weaker_than_training_gate")
    comparison = evidence.get("comparison")
    if not isinstance(comparison, dict):
        reasons.append("stage2_evidence_comparison_missing")
        comparison = {}
    energy_delta = comparison.get("energy_delta_full_minus_ablated")
    robust_se = comparison.get(
        "covariance_robust_standard_error_upper_bound"
    )
    robust_z = comparison.get(
        "covariance_robust_improvement_z_lower_bound"
    )
    variance_delta = comparison.get(
        "physical_variance_delta_full_minus_ablated"
    )
    consistent_fraction = comparison.get("consistent_seed_fraction")
    evidence_seed_count = comparison.get("evaluation_seed_count")
    negative_seed_count = comparison.get("negative_energy_seed_count")
    observed_min_retained_draws = comparison.get(
        "minimum_retained_draws_per_chain"
    )
    max_variance_increase = (
        thresholds.get("max_variance_increase")
        if isinstance(thresholds, dict) else None
    )
    min_consistent_fraction = (
        thresholds.get("min_consistent_seed_fraction")
        if isinstance(thresholds, dict) else None
    )
    evidence_min_ess_fraction = (
        thresholds.get("min_ess_fraction")
        if isinstance(thresholds, dict) else None
    )
    evidence_max_split_rhat = (
        thresholds.get("max_split_rhat")
        if isinstance(thresholds, dict) else None
    )
    evidence_min_chain_acceptance = (
        thresholds.get("min_chain_acceptance")
        if isinstance(thresholds, dict) else None
    )
    evidence_max_chain_acceptance = (
        thresholds.get("max_chain_acceptance")
        if isinstance(thresholds, dict) else None
    )
    evidence_max_abs_imaginary_energy = (
        thresholds.get("max_abs_imaginary_energy")
        if isinstance(thresholds, dict) else None
    )
    evidence_imaginary_confidence_sigma = (
        thresholds.get("imaginary_energy_confidence_sigma")
        if isinstance(thresholds, dict) else None
    )
    evidence_max_imaginary_standard_error = (
        thresholds.get("max_imaginary_energy_standard_error")
        if isinstance(thresholds, dict) else None
    )
    evidence_min_retained_draws = (
        thresholds.get("min_retained_draws")
        if isinstance(thresholds, dict) else None
    )
    if not all(
        _finite_number(value)
        for value in (
            energy_delta,
            robust_se,
            robust_z,
            variance_delta,
            consistent_fraction,
            max_variance_increase,
            min_consistent_fraction,
            evidence_min_ess_fraction,
            evidence_max_split_rhat,
            evidence_min_chain_acceptance,
            evidence_max_chain_acceptance,
            evidence_max_abs_imaginary_energy,
            evidence_imaginary_confidence_sigma,
            evidence_max_imaginary_standard_error,
            evidence_min_retained_draws,
        )
    ):
        reasons.append("paired_evidence_statistics_malformed")
    else:
        if float(energy_delta) >= 0.0:
            reasons.append("paired_energy_not_improved")
        if float(robust_se) <= 0.0:
            reasons.append("paired_energy_standard_error_nonpositive")
        else:
            recomputed_z = -float(energy_delta) / float(robust_se)
            if not math.isclose(
                recomputed_z, float(robust_z), rel_tol=1e-12, abs_tol=1e-12
            ):
                reasons.append("paired_improvement_z_inconsistent")
        if float(robust_z) < required_effective_sigma:
            reasons.append("paired_improvement_below_required_sigma")
        if float(max_variance_increase) > 0.0:
            reasons.append("variance_policy_weaker_than_nonregression")
        if float(variance_delta) > float(max_variance_increase):
            reasons.append("paired_variance_regressed")
        if not bool(
            comparison.get("variance_point_estimate_nonregression", False)
        ):
            reasons.append("variance_point_estimate_regressed")
        if float(min_consistent_fraction) < 2.0 / 3.0:
            reasons.append("seed_consistency_policy_too_weak")
        if float(consistent_fraction) < float(min_consistent_fraction):
            reasons.append("seed_consistency_below_threshold")
        required_effective_ess = max(
            float(required_min_ess_fraction),
            FORMAL_PAIRED_MIN_ESS_FRACTION,
        )
        required_effective_rhat = min(
            float(required_max_split_rhat),
            FORMAL_PAIRED_MAX_SPLIT_RHAT,
        )
        required_effective_min_acceptance = max(
            float(required_min_chain_acceptance),
            FORMAL_PAIRED_MIN_CHAIN_ACCEPTANCE,
        )
        required_effective_max_acceptance = min(
            float(required_max_chain_acceptance),
            FORMAL_PAIRED_MAX_CHAIN_ACCEPTANCE,
        )
        if float(evidence_min_ess_fraction) < required_effective_ess:
            reasons.append("evidence_ess_policy_weaker_than_training")
        if float(evidence_max_split_rhat) > required_effective_rhat:
            reasons.append("evidence_rhat_policy_weaker_than_training")
        if (
            float(evidence_min_chain_acceptance)
            < required_effective_min_acceptance
        ):
            reasons.append("evidence_min_acceptance_weaker_than_training")
        if (
            float(evidence_max_chain_acceptance)
            > required_effective_max_acceptance
        ):
            reasons.append("evidence_max_acceptance_weaker_than_training")
        if (
            int(evidence_min_retained_draws)
            < FORMAL_PAIRED_MIN_RETAINED_DRAWS
        ):
            reasons.append("evidence_retained_draw_policy_too_weak")
        if not bool(thresholds.get("require_exact_local_energy", False)):
            reasons.append("exact_local_energy_policy_not_required")
        if float(evidence_max_abs_imaginary_energy) > 1e-4:
            reasons.append("imaginary_absolute_tolerance_policy_too_weak")
        if not math.isclose(
            float(evidence_imaginary_confidence_sigma),
            3.0,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            reasons.append("imaginary_confidence_policy_changed")
        if float(evidence_max_imaginary_standard_error) > 5e-3:
            reasons.append("imaginary_precision_policy_too_weak")
    if (
        not isinstance(evidence_seed_count, int)
        or isinstance(evidence_seed_count, bool)
        or evidence_seed_count < 3
        or not isinstance(negative_seed_count, int)
        or isinstance(negative_seed_count, bool)
        or negative_seed_count < 0
        or negative_seed_count > evidence_seed_count
    ):
        reasons.append("paired_seed_counts_malformed")
    if (
        not isinstance(observed_min_retained_draws, int)
        or isinstance(observed_min_retained_draws, bool)
        or observed_min_retained_draws
        < FORMAL_PAIRED_MIN_RETAINED_DRAWS
    ):
        reasons.append("paired_retained_draw_count_insufficient")
    input_reports = evidence.get("input_reports")
    if (
        not isinstance(input_reports, dict)
        or not _sha256_string(input_reports.get("full_sha256"))
        or not _sha256_string(input_reports.get("ablated_sha256"))
    ):
        reasons.append("input_report_hashes_malformed")
    if reasons:
        raise ValueError(
            "Stage-2 paired evidence does not match this resume state: "
            + ", ".join(dict.fromkeys(reasons))
        )
    return {
        "schema_version": evidence["schema_version"],
        "classification": evidence["classification"],
        "inference_scope": evidence["inference_scope"],
        "checkpoint_sha256": checkpoint_sha256,
        "training_seed": training_seed,
        "parameter_version": parameter_version,
        "completed_steps": completed_steps,
        "energy_delta_full_minus_ablated": comparison.get(
            "energy_delta_full_minus_ablated"
        ),
        "covariance_robust_standard_error_upper_bound": comparison.get(
            "covariance_robust_standard_error_upper_bound"
        ),
        "covariance_robust_improvement_z_lower_bound": comparison.get(
            "covariance_robust_improvement_z_lower_bound"
        ),
        "physical_variance_delta_full_minus_ablated": comparison.get(
            "physical_variance_delta_full_minus_ablated"
        ),
        "consistent_seed_fraction": comparison.get("consistent_seed_fraction"),
        "min_sigma": float(evidence_sigma),
        "input_reports": evidence.get("input_reports"),
    }


def rebuild_paired_nsa_evidence(
    evidence: dict[str, Any],
    full: dict[str, Any],
    ablated: dict[str, Any],
    *,
    full_report_sha256: str,
    ablated_report_sha256: str,
    comparison_source_sha256: str,
) -> dict[str, Any]:
    """Recompute a certificate from its raw reports and exact policy.

    A certificate is an audit artifact, not an authority by itself. Formal
    resume therefore requires the two report files and rejects a certificate
    that is not exactly reproducible from those inputs.
    """

    thresholds = evidence.get("thresholds")
    if not isinstance(thresholds, dict):
        raise ValueError("paired evidence thresholds are missing")
    required = {
        "min_sigma",
        "max_variance_increase",
        "min_consistent_seed_fraction",
        "min_retained_draws",
        "min_ess_fraction",
        "max_split_rhat",
        "min_chain_acceptance",
        "max_chain_acceptance",
        "max_abs_imaginary_energy",
        "imaginary_energy_confidence_sigma",
        "max_imaginary_energy_standard_error",
        "require_exact_local_energy",
    }
    if set(thresholds) != required:
        raise ValueError(
            "paired evidence threshold policy is incomplete or contains "
            "unsupported fields"
        )
    rebuilt = build_paired_nsa_evidence(
        full,
        ablated,
        full_report_sha256=full_report_sha256,
        ablated_report_sha256=ablated_report_sha256,
        comparison_source_sha256=comparison_source_sha256,
        min_sigma=thresholds["min_sigma"],
        max_variance_increase=thresholds["max_variance_increase"],
        min_consistent_seed_fraction=thresholds[
            "min_consistent_seed_fraction"
        ],
        min_retained_draws=thresholds["min_retained_draws"],
        min_ess_fraction=thresholds["min_ess_fraction"],
        max_split_rhat=thresholds["max_split_rhat"],
        min_chain_acceptance=thresholds["min_chain_acceptance"],
        max_chain_acceptance=thresholds["max_chain_acceptance"],
        max_abs_imaginary_energy=thresholds["max_abs_imaginary_energy"],
        imaginary_energy_confidence_sigma=thresholds[
            "imaginary_energy_confidence_sigma"
        ],
        max_imaginary_energy_standard_error=thresholds[
            "max_imaginary_energy_standard_error"
        ],
        require_exact_local_energy=thresholds["require_exact_local_energy"],
    )
    if rebuilt != evidence:
        raise ValueError(
            "paired evidence certificate is not exactly reproducible from "
            "the supplied frozen-evaluation reports"
        )
    return rebuilt

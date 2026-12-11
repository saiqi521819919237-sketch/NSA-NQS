from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from nsanqs.source_hash import source_tree_hash
from nsanqs.paired_evidence import validate_independent_evaluation_seeds
from nsanqs.sampler_aware.config import SamplerConfig
from nsanqs.sampler_aware.json_utils import strict_json_dumps, write_strict_json
from nsanqs.sampler_aware.frozen_evaluation import (
    ablate_nsa_residual,
    combine_frozen_evaluations,
    evaluate_frozen_seed,
    load_frozen_model_with_sha256,
    qualify_frozen_evaluation,
    validate_formal_frozen_policy,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Independent long-chain evaluation of a frozen sampler-aware checkpoint"
    )
    parser.add_argument("checkpoint")
    parser.add_argument("--seeds", default="101,202,303")
    parser.add_argument("--chains", type=int, default=None)
    parser.add_argument("--warmup-sweeps", type=int, default=50)
    parser.add_argument("--draws", type=int, default=256)
    parser.add_argument("--sweeps-between", type=int, default=1)
    parser.add_argument("--min-draws", type=int, default=32)
    parser.add_argument("--residual-samples", type=int, default=64)
    parser.add_argument("--exact-local-energy", action="store_true")
    parser.add_argument("--min-evaluation-seeds", type=int, default=3)
    parser.add_argument("--min-retained-draws", type=int, default=256)
    parser.add_argument("--min-ess-fraction", type=float, default=None)
    parser.add_argument("--max-split-rhat", type=float, default=None)
    parser.add_argument("--min-chain-acceptance", type=float, default=None)
    parser.add_argument("--max-chain-acceptance", type=float, default=None)
    parser.add_argument("--max-abs-imaginary-energy", type=float, default=1e-4)
    parser.add_argument(
        "--imaginary-energy-confidence-sigma", type=float, default=3.0
    )
    parser.add_argument(
        "--max-imaginary-energy-standard-error", type=float, default=5e-3
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", default="frozen_evaluation.json")
    parser.add_argument(
        "--diagnostic-only",
        action="store_true",
        help=(
            "allow unqualified or cross-release checkpoints but force the "
            "result to remain non-production"
        ),
    )
    parser.add_argument(
        "--ablate-nsa-residual",
        action="store_true",
        help="zero only NSA output heads and evaluate the derived local/reference target",
    )
    parser.add_argument("--allow-unqualified-checkpoint", action="store_true")
    parser.add_argument("--allow-code-hash-mismatch", action="store_true")
    return parser.parse_args()


def parse_evaluation_seeds(value: str) -> list[int]:
    seeds = [int(item.strip()) for item in value.split(",") if item.strip()]
    return validate_independent_evaluation_seeds(seeds)


def main():
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    diagnostic_only = bool(
        args.diagnostic_only
        or args.allow_unqualified_checkpoint
        or args.allow_code_hash_mismatch
        or args.ablate_nsa_residual
    )
    model, manifest, checkpoint, checkpoint_sha256 = (
        load_frozen_model_with_sha256(
            args.checkpoint,
            device,
            require_optimization_qualified=not diagnostic_only,
        )
    )
    checkpoint_code_hash = manifest.get("provenance", {}).get("code_sha256")
    current_code_hash = source_tree_hash()
    source_identity_verified = bool(
        isinstance(checkpoint_code_hash, str)
        and checkpoint_code_hash == current_code_hash
    )
    if not source_identity_verified and not diagnostic_only:
        raise ValueError(
            "checkpoint source hash does not match the frozen evaluator source; "
            "restore the exact release or use --diagnostic-only; a cross-release "
            "result can never receive production qualification"
        )
    target_derivation = (
        ablate_nsa_residual(model) if args.ablate_nsa_residual else None
    )
    seeds = parse_evaluation_seeds(args.seeds)
    chains = args.chains or int(manifest["sampler"]["num_chains"])
    frozen_sampler_config = SamplerConfig(**manifest["sampler"])
    sampler_cfg = manifest["sampler"]
    training_cfg = manifest["training"]
    resolved_min_ess_fraction = (
        float(sampler_cfg["target_probe_ess_fraction"])
        if args.min_ess_fraction is None else args.min_ess_fraction
    )
    resolved_max_split_rhat = (
        float(sampler_cfg["target_probe_rhat"])
        if args.max_split_rhat is None else args.max_split_rhat
    )
    resolved_min_chain_acceptance = (
        float(training_cfg["min_chain_acceptance"])
        if args.min_chain_acceptance is None else args.min_chain_acceptance
    )
    resolved_max_chain_acceptance = (
        float(training_cfg["max_chain_acceptance"])
        if args.max_chain_acceptance is None else args.max_chain_acceptance
    )
    if not diagnostic_only:
        validate_formal_frozen_policy(
            min_seed_count=args.min_evaluation_seeds,
            min_retained_draws=args.min_retained_draws,
            min_ess_fraction=resolved_min_ess_fraction,
            max_split_rhat=resolved_max_split_rhat,
            min_chain_acceptance=resolved_min_chain_acceptance,
            max_chain_acceptance=resolved_max_chain_acceptance,
            max_abs_imaginary_energy=args.max_abs_imaginary_energy,
            imaginary_energy_confidence_sigma=(
                args.imaginary_energy_confidence_sigma
            ),
            max_imaginary_energy_standard_error=(
                args.max_imaginary_energy_standard_error
            ),
        )
    seed_reports = []
    seed_traces = []
    for seed in seeds:
        report, traces = evaluate_frozen_seed(
            model,
            seed=seed,
            num_chains=chains,
            warmup_sweeps=args.warmup_sweeps,
            retained_draws=args.draws,
            sweeps_between=args.sweeps_between,
            min_draws=args.min_draws,
            residual_samples=args.residual_samples,
            exact_local_energy=args.exact_local_energy,
            sampler_config=frozen_sampler_config,
            convergence_recovery=True,
        )
        seed_reports.append(report)
        seed_traces.append(traces)
    combined = combine_frozen_evaluations(
        model, seed_reports, seed_traces, min_draws=args.min_draws
    )
    if source_tree_hash() != current_code_hash:
        raise RuntimeError(
            "source tree changed during frozen evaluation; discard this run"
        )
    run_status = checkpoint.get("run_status", {})
    optimization_qualified = bool(
        run_status.get(
            "optimization_qualified",
            run_status.get("production_qualified", False),
        )
    )
    qualification = qualify_frozen_evaluation(
        seed_reports,
        combined,
        optimization_qualified=(
            optimization_qualified and not diagnostic_only
        ),
        source_identity_verified=source_identity_verified,
        min_seed_count=args.min_evaluation_seeds,
        min_retained_draws=args.min_retained_draws,
        min_ess_fraction=resolved_min_ess_fraction,
        max_split_rhat=resolved_max_split_rhat,
        min_chain_acceptance=resolved_min_chain_acceptance,
        max_chain_acceptance=resolved_max_chain_acceptance,
        max_abs_imaginary_energy=args.max_abs_imaginary_energy,
        imaginary_energy_confidence_sigma=(
            args.imaginary_energy_confidence_sigma
        ),
        max_imaginary_energy_standard_error=(
            args.max_imaginary_energy_standard_error
        ),
    )
    payload = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_completed_steps": int(checkpoint["completed_steps"]),
        "training_seed": manifest["seed"],
        "evaluation_seeds": seeds,
        "parameter_version": model.parameter_version,
        "evaluation_mode": (
            "diagnostic_only" if diagnostic_only else "formal_production"
        ),
        "diagnostic_only": diagnostic_only,
        "target_variant": (
            "full_nsa" if target_derivation is None
            else target_derivation["target_variant"]
        ),
        "target_derivation": target_derivation,
        "training_run_status": run_status,
        "provenance": manifest.get("provenance"),
        "evaluation_source_sha256": current_code_hash,
        "checkpoint_source_sha256": checkpoint_code_hash,
        "frozen_parameters_verified": all(
            row["trainable_parameters_unchanged"]
            and row["target_wavefunction_unchanged"]
            for row in seed_reports
        ),
        "seed_reports": seed_reports,
        "combined": combined,
        "qualification": qualification,
        "production_qualified": qualification["production_qualified"],
    }
    encoded = strict_json_dumps(payload, indent=2)
    write_strict_json(args.output, payload)
    print(encoded)


if __name__ == "__main__":
    main()

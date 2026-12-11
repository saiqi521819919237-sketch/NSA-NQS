from __future__ import annotations

import argparse
import json
from pathlib import Path

from nsanqs.paired_evidence import (
    build_paired_nsa_evidence,
    load_json_object_with_sha256,
    write_strict_json,
)
from nsanqs.source_hash import source_tree_hash


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fail-closed comparison of frozen full-NSA and NSA-ablated reports"
        )
    )
    parser.add_argument("full_report")
    parser.add_argument("ablated_report")
    parser.add_argument("--output", default="paired_nsa_evidence.json")
    parser.add_argument("--min-sigma", type=float, default=3.0)
    parser.add_argument("--max-variance-increase", type=float, default=0.0)
    parser.add_argument(
        "--min-consistent-seed-fraction", type=float, default=2.0 / 3.0
    )
    parser.add_argument("--min-retained-draws", type=int, default=256)
    parser.add_argument("--min-ess-fraction", type=float, default=0.30)
    parser.add_argument("--max-split-rhat", type=float, default=1.05)
    parser.add_argument("--min-chain-acceptance", type=float, default=0.05)
    parser.add_argument("--max-chain-acceptance", type=float, default=0.95)
    parser.add_argument(
        "--allow-stochastic-local-energy",
        action="store_true",
        help="diagnostic only: do not require exact local energy in both reports",
    )
    parser.add_argument(
        "--require-demonstrated",
        action="store_true",
        help="return status 1 unless the conservative evidence exceeds min-sigma",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    full_path = Path(args.full_report)
    ablated_path = Path(args.ablated_report)
    comparison_source_sha256 = source_tree_hash()
    full, full_sha256 = load_json_object_with_sha256(full_path)
    ablated, ablated_sha256 = load_json_object_with_sha256(ablated_path)
    evidence = build_paired_nsa_evidence(
        full,
        ablated,
        full_report_sha256=full_sha256,
        ablated_report_sha256=ablated_sha256,
        comparison_source_sha256=comparison_source_sha256,
        min_sigma=args.min_sigma,
        max_variance_increase=args.max_variance_increase,
        min_consistent_seed_fraction=args.min_consistent_seed_fraction,
        min_retained_draws=args.min_retained_draws,
        min_ess_fraction=args.min_ess_fraction,
        max_split_rhat=args.max_split_rhat,
        min_chain_acceptance=args.min_chain_acceptance,
        max_chain_acceptance=args.max_chain_acceptance,
        require_exact_local_energy=not args.allow_stochastic_local_energy,
    )
    if source_tree_hash() != comparison_source_sha256:
        raise RuntimeError(
            "source tree changed during paired comparison; discard this run"
        )
    write_strict_json(args.output, evidence)
    comparison = evidence["comparison"]
    summary = {
        "classification": evidence["classification"],
        "analysis_valid": evidence["analysis_valid"],
        "nsa_contribution_demonstrated": evidence[
            "nsa_contribution_demonstrated"
        ],
        "stage2_transition_authorized": evidence[
            "stage2_transition_authorized"
        ],
        "energy_delta_full_minus_ablated": comparison[
            "energy_delta_full_minus_ablated"
        ],
        "pooled_independent_mc_z": comparison["pooled_independent_mc_z"],
        "covariance_robust_improvement_z_lower_bound": comparison[
            "covariance_robust_improvement_z_lower_bound"
        ],
        "matched_evaluation_seed_t": comparison[
            "matched_evaluation_seed_t"
        ],
        "matched_evaluation_seed_degrees_of_freedom": comparison[
            "matched_evaluation_seed_degrees_of_freedom"
        ],
        "physical_variance_relative_change": comparison[
            "physical_variance_relative_change"
        ],
        "checkpoint_binding": (
            "sha256"
            if evidence["checkpoint_identity"]["verified_by_sha256"]
            else "legacy_path_only"
        ),
        "output": str(Path(args.output)),
    }
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False))
    if not evidence["analysis_valid"]:
        raise SystemExit(2)
    if args.require_demonstrated and not evidence[
        "nsa_contribution_demonstrated"
    ]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

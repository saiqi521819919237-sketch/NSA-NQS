from __future__ import annotations


RELEASE_ID = "NSA-NQS-SA-2026.07.29-stagewise-v7.3.1-multigpu-dev5"
CHECKPOINT_SCHEMA_VERSION = 9
PREFLIGHT_REPORT_SCHEMA_VERSION = 6

REQUIRED_CAPABILITIES = (
    "safe_checkpoint_resume",
    "stage_local_drift_conditioned_optimizer_backoff",
    "gradient_parameter_group_diagnostics",
    "stochastic_gradient_audit",
    "physical_variance_independent_replica",
    "fixed_target_ess_rhat_diagnostics",
    "numerical_event_ledger",
    "high_precision_ill_conditioned_determinant_fallback",
    "fixed_target_convergence_stopped_sampler_recovery",
    "bounded_parallel_tempering_recovery",
    "gate_aware_stage3_budget_extension",
    "transition_relative_stage3_budget",
    "stage_boundary_checkpoints",
    "terminal_converged_fixed_target_qualification",
    "bounded_recovery_tail_streak_grace",
    "diagnostic_only_nsa_ablation_evaluation",
    "checkpoint_bound_paired_nsa_evidence",
    "immutable_artifact_identity_binding",
    "collision_safe_evaluation_seed_identity",
    "release_floor_paired_evidence_policy",
    "fresh_runtime_preflight_on_resume",
    "external_evidence_stage3_promotion",
    "uncertainty_aware_imaginary_energy_qualification",
    "formal_frozen_target_production_qualification",
    "applied_parameter_update_diagnostics",
)


def release_contract() -> dict[str, object]:
    return {
        "release_id": RELEASE_ID,
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "preflight_report_schema_version": PREFLIGHT_REPORT_SCHEMA_VERSION,
        "required_capabilities": list(REQUIRED_CAPABILITIES),
    }

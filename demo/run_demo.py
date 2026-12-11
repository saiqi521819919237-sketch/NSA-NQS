from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from nsanqs.paired_evidence import (
    build_paired_nsa_evidence,
    load_json_object_with_sha256,
    write_strict_json,
)
from nsanqs.source_hash import source_tree_hash


EXPECTED_FULL_SHA256 = (
    "93f0c47862ffd706a06ef9cd569ca1d9a07d763d4b8008e71f178184461c7667"
)
EXPECTED_ABLATED_SHA256 = (
    "b7ca56ea0470b946687236d502e94e46198a8c03dc9647e88a54396a3c3e9a32"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate the sanitized v7.3 NSA contribution demo"
    )
    parser.add_argument("full_report")
    parser.add_argument("ablated_report")
    parser.add_argument("--output-dir", default="demo_output")
    return parser.parse_args()


def _combined_diagnostic(report, name):
    return report["combined"]["diagnostics"][name]


def _format(value: object, digits: int = 6) -> str:
    return f"{float(value):.{digits}f}"


def render_markdown(evidence, full, ablated) -> str:
    comparison = evidence["comparison"]
    efficiency = comparison["sampling_efficiency"]
    full_energy_diag = _combined_diagnostic(full, "energy_real")
    ablated_energy_diag = _combined_diagnostic(ablated, "energy_real")
    per_seed_lines = [
        "| evaluation seed | full energy | ablated energy | full−ablated |",
        "|---:|---:|---:|---:|",
    ]
    for row in comparison["per_seed"]:
        per_seed_lines.append(
            "| {seed} | {full} | {ablated} | {delta} |".format(
                seed=row["seed"],
                full=_format(row["full_energy"]),
                ablated=_format(row["ablated_energy"]),
                delta=_format(row["energy_delta_full_minus_ablated"]),
            )
        )
    return "\n".join([
        "# NSA-NQS v7.3 固定 checkpoint 成对诊断 Demo",
        "",
        "> 这是诊断证据，不是 production qualification，也不是跨训练 seed 的算法胜负结论。",
        "",
        "## 完整性与裁决",
        "",
        f"- full 报告 SHA-256：`{evidence['input_reports']['full_sha256']}`",
        f"- ablated 报告 SHA-256：`{evidence['input_reports']['ablated_sha256']}`",
        f"- 裁决：`{evidence['classification']}`",
        f"- 推断范围：`{evidence['inference_scope']}`",
        f"- 分析协议有效：`{str(evidence['analysis_valid']).lower()}`",
        f"- 两份原报告内部源码一致：`{str(evidence['source_identity']['report_pair_verified']).lower()}`",
        f"- 与 v7.3.1 裁决器端到端源码一致：`{str(evidence['source_identity']['end_to_end_verified']).lower()}`",
        f"- 旧报告仅路径绑定：`{str(evidence['checkpoint_identity']['legacy_path_match_only']).lower()}`",
        f"- 可直接驱动正式 Stage 3：`{str(evidence['stage2_transition_authorized']).lower()}`",
        "",
        "旧 v7.3 报告没有 checkpoint 文件 SHA-256，报告与当前裁决器也不是同一源码身份；因此它只能支持诊断结论，不能被 v7.3.1 自动提升为正式资格。",
        "",
        "## 主要物理结果",
        "",
        f"- full NSA：`E={_format(comparison['energy_full'])}`",
        f"- ablated：`E={_format(comparison['energy_ablated'])}`",
        f"- `ΔE=E_full−E_ablated={_format(comparison['energy_delta_full_minus_ablated'])}`",
        f"- 独立 MC 近似：`z={_format(comparison['pooled_independent_mc_z'], 3)}`",
        "- 估计标准误下、未知跨作业协方差的 Cauchy plug-in 保守指标："
        f"`z_lower={_format(comparison['covariance_robust_improvement_z_lower_bound'], 3)}`",
        "- evaluation-stream 敏感性检查："
        f"`t={_format(comparison['matched_evaluation_seed_t'], 3)}, df={comparison['matched_evaluation_seed_degrees_of_freedom']}`",
        "- 方差点估计相对变化："
        f"`{100.0 * float(comparison['physical_variance_relative_change']):.2f}%`（没有方差差误差条，不宣称显著）",
        "",
        *per_seed_lines,
        "",
        "## 采样质量与代价",
        "",
        f"- full energy R-hat：`{_format(full_energy_diag['split_rhat'])}`，ESS：`{_format(full_energy_diag['ess'], 0)}`",
        f"- ablated energy R-hat：`{_format(ablated_energy_diag['split_rhat'])}`，ESS：`{_format(ablated_energy_diag['ess'], 0)}`",
        f"- full NSA 的运行代价约为 ablated 的 `{_format(efficiency['full_runtime_slowdown_factor'], 2)}×`",
        f"- full 固定目标恢复模式：`{efficiency['full_recovery_mode_counts']}`",
        f"- ablated 固定目标恢复模式：`{efficiency['ablated_recovery_mode_counts']}`",
        "",
        "## 可以与不可以说什么",
        "",
        "可以说：在 seed-42 训练得到的这个固定 checkpoint 上，NSA residual 对变分能量有可辨识的正贡献，且 retained traces 混合健康。",
        "",
        "不可以说：结果已经 production-qualified、NSA 已跨训练 seed 可重复、NSA 已战胜同算力重新训练的普通 NQS，或方差降低已经统计显著。",
        "",
    ])


def main() -> None:
    args = parse_args()
    full_path = Path(args.full_report)
    ablated_path = Path(args.ablated_report)
    comparison_source_sha256 = source_tree_hash()
    full, full_hash = load_json_object_with_sha256(full_path)
    ablated, ablated_hash = load_json_object_with_sha256(ablated_path)
    if full_hash != EXPECTED_FULL_SHA256:
        raise SystemExit(f"full report SHA-256 mismatch: {full_hash}")
    if ablated_hash != EXPECTED_ABLATED_SHA256:
        raise SystemExit(f"ablated report SHA-256 mismatch: {ablated_hash}")
    evidence = build_paired_nsa_evidence(
        full,
        ablated,
        full_report_sha256=full_hash,
        ablated_report_sha256=ablated_hash,
        comparison_source_sha256=comparison_source_sha256,
    )
    if source_tree_hash() != comparison_source_sha256:
        raise RuntimeError(
            "source tree changed during demo comparison; discard this run"
        )
    if not evidence["analysis_valid"]:
        raise SystemExit(
            "paired evidence validation failed: "
            + ", ".join(evidence["validation_reasons"])
        )
    if not evidence["nsa_contribution_demonstrated"]:
        raise SystemExit("the canonical reports do not demonstrate NSA contribution")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_strict_json(output_dir / "paired_nsa_evidence.json", evidence)
    (output_dir / "DEMO_RESULT_CN.md").write_text(
        render_markdown(evidence, full, ablated), encoding="utf-8"
    )
    print("DEMO_EVIDENCE_PASS")
    print("classification=nsa_contribution_demonstrated")
    print(
        "energy_delta_full_minus_ablated="
        f"{evidence['comparison']['energy_delta_full_minus_ablated']:.12f}"
    )
    print(
        "covariance_robust_z_lower_bound="
        f"{evidence['comparison']['covariance_robust_improvement_z_lower_bound']:.6f}"
    )
    print("scope=diagnostic_only_single_training_checkpoint")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import platform
from pathlib import Path
from typing import Any


EXPECTED_RELEASE = "NSA-NQS-SA-2026.07.29-stagewise-v7.3.1-multigpu-dev5"
EXPECTED_SOURCE_SHA256 = (
    "1c0d156c3049db3072e633f1aa08bd2fd2675bbcbc7df29a379388b175c3a5b8"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a sanitized 107 run report")
    parser.add_argument("--project-dir", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--preflight-report", required=True)
    parser.add_argument("--benchmark-log", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--profile",
        required=True,
        choices=("smoke", "quick", "distributed", "evidence"),
    )
    parser.add_argument("--partition", default="unknown")
    parser.add_argument("--job-id", default="unknown")
    return parser.parse_args()


def load_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def load_array(path: Path) -> list[dict[str, Any]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list) or not all(isinstance(row, dict) for row in value):
        raise ValueError(f"expected JSON object array: {path}")
    return value


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def all_finite(value: Any) -> bool:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return True
    if isinstance(value, int):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, list):
        return all(all_finite(item) for item in value)
    if isinstance(value, dict):
        return all(all_finite(item) for item in value.values())
    return True


def energy_from_row(row: dict[str, Any]) -> float | None:
    for key in ("energy", "energy_real", "global_energy"):
        value = row.get(key)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            return float(value)
    diagnostics = row.get("reported_energy")
    if isinstance(diagnostics, dict):
        for key in ("mean", "energy", "real"):
            value = diagnostics.get(key)
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                return float(value)
    return None


def lattice_sites(history: list[dict[str, Any]], summary: dict[str, Any]) -> int:
    manifest = summary.get("manifest")
    if isinstance(manifest, dict):
        hamiltonian = manifest.get("hamiltonian")
        if isinstance(hamiltonian, dict):
            lx, ly = hamiltonian.get("lx"), hamiltonian.get("ly")
            if isinstance(lx, int) and isinstance(ly, int):
                return lx * ly
    for row in history:
        energy = row.get("energy")
        energy_per_site = row.get("energy_per_site")
        if (
            isinstance(energy, (int, float))
            and isinstance(energy_per_site, (int, float))
            and math.isfinite(float(energy))
            and math.isfinite(float(energy_per_site))
            and float(energy_per_site) != 0.0
        ):
            inferred = round(float(energy) / float(energy_per_site))
            if inferred > 0:
                return inferred
        physics = row.get("physics")
        if isinstance(physics, dict):
            lx, ly = physics.get("lx"), physics.get("ly")
            if isinstance(lx, int) and isinstance(ly, int):
                return lx * ly
    return 1


def model_sync_ok(history: list[dict[str, Any]]) -> tuple[bool, float]:
    differences: list[float] = []
    for row in history:
        distributed = row.get("distributed_training")
        if not isinstance(distributed, dict):
            continue
        value = distributed.get("model_max_abs_difference")
        if isinstance(value, (int, float)):
            differences.append(float(value))
    maximum = max(differences, default=0.0)
    return math.isfinite(maximum) and maximum == 0.0, maximum


def nonfinite_event_count(events: dict[str, Any]) -> int:
    counts = events.get("counts", {})
    if not isinstance(counts, dict):
        return 0
    total = 0
    for name, value in counts.items():
        if "NONFINITE" in str(name).upper() and isinstance(value, int):
            total += value
    return total


def benchmark_passed(text: str) -> bool:
    """Validate the exact 2x2 JSON contract instead of trusting a PASS substring."""
    try:
        start = text.index("{")
        end = text.rindex("}") + 1
        payload = json.loads(text[start:end])
        exact = payload["exact"]
        initialized = payload["initialized_model"]
        values = (
            exact["ground_residual_norm"],
            exact["hermiticity_max_abs"],
            initialized["local_energy_identity_abs_error"],
            initialized["imaginary_energy_abs"],
        )
        if not all(isinstance(value, (int, float)) for value in values):
            return False
        if not all(math.isfinite(float(value)) for value in values):
            return False
        return bool(
            initialized.get("variational_bound_ok") is True
            and float(exact["ground_residual_norm"]) < 1e-10
            and float(exact["hermiticity_max_abs"]) < 1e-11
            and float(initialized["local_energy_identity_abs_error"]) < 1e-10
            and float(initialized["imaginary_energy_abs"]) < 1e-10
            and exact.get("sector_dimension")
            == initialized.get("sector_dimension")
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False


def platform_runtime_passed(
    runtime: Any, partition: str, job_id: str
) -> bool:
    """Bind a claimed 107 run to CUDA and the current Slurm job metadata."""
    if not isinstance(runtime, dict):
        return False
    if partition == "local-test":
        return bool(runtime.get("python") and runtime.get("torch"))
    if partition not in {"P107-A100", "P107-RTX5090"}:
        return False
    return bool(
        runtime.get("device") == "cuda"
        and runtime.get("cuda")
        and runtime.get("device_name")
        and str(runtime.get("slurm_job_id")) == str(job_id)
    )


def moving_average(values: list[float], window: int = 5) -> list[float]:
    result = []
    for index in range(len(values)):
        start = max(0, index + 1 - window)
        chunk = values[start : index + 1]
        result.append(sum(chunk) / len(chunk))
    return result


def render_svg(points: list[tuple[int, float, int]], title: str) -> str:
    width, height = 960, 500
    left, right, top, bottom = 88, 28, 54, 68
    plot_w = width - left - right
    plot_h = height - top - bottom
    if not points:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">'
            '<rect width="100%" height="100%" fill="white"/>'
            '<text x="40" y="80" font-family="sans-serif">No energy values found.</text>'
            "</svg>"
        )
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    smooth = moving_average(ys)
    y_min = min(ys + smooth)
    y_max = max(ys + smooth)
    if y_max == y_min:
        y_min -= 0.5
        y_max += 0.5
    margin = 0.08 * (y_max - y_min)
    y_min -= margin
    y_max += margin
    x_min, x_max = min(xs), max(xs)
    if x_max == x_min:
        x_max += 1

    def px(x: float) -> float:
        return left + (x - x_min) / (x_max - x_min) * plot_w

    def py(y: float) -> float:
        return top + (y_max - y) / (y_max - y_min) * plot_h

    stage_colors = {1: "#2563eb", 2: "#d97706", 3: "#16a34a"}
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{left}" y="30" font-family="sans-serif" font-size="20" font-weight="700">{html.escape(title)}</text>',
    ]
    for tick in range(6):
        value = y_min + (y_max - y_min) * tick / 5
        y = py(value)
        parts.append(f'<line x1="{left}" y1="{y:.2f}" x2="{width-right}" y2="{y:.2f}" stroke="#e5e7eb"/>')
        parts.append(f'<text x="{left-10}" y="{y+4:.2f}" text-anchor="end" font-family="monospace" font-size="12">{value:.5f}</text>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#111827"/>')
    parts.append(f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#111827"/>')
    raw_path = " ".join(
        ("M" if index == 0 else "L") + f" {px(x):.2f} {py(y):.2f}"
        for index, (x, y, _stage) in enumerate(points)
    )
    smooth_path = " ".join(
        ("M" if index == 0 else "L") + f" {px(xs[index]):.2f} {py(value):.2f}"
        for index, value in enumerate(smooth)
    )
    parts.append(f'<path d="{raw_path}" fill="none" stroke="#94a3b8" stroke-width="1.2" opacity="0.8"/>')
    parts.append(f'<path d="{smooth_path}" fill="none" stroke="#111827" stroke-width="3"/>')
    for x, y, stage in points:
        color = stage_colors.get(stage, "#64748b")
        parts.append(f'<circle cx="{px(x):.2f}" cy="{py(y):.2f}" r="3" fill="{color}"/>')
    for index, (stage, color) in enumerate(stage_colors.items()):
        x = left + index * 110
        parts.append(f'<circle cx="{x}" cy="{height-24}" r="5" fill="{color}"/>')
        parts.append(f'<text x="{x+10}" y="{height-20}" font-family="sans-serif" font-size="13">Stage {stage}</text>')
    parts.append(f'<text x="{width/2}" y="{height-42}" text-anchor="middle" font-family="sans-serif" font-size="14">Optimization step</text>')
    parts.append(f'<text x="18" y="{height/2}" transform="rotate(-90 18 {height/2})" text-anchor="middle" font-family="sans-serif" font-size="14">Energy per site</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    args = parse_args()
    project_dir = Path(args.project_dir).resolve()
    run_dir = Path(args.run_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    preflight_path = Path(args.preflight_report).resolve()
    benchmark_path = Path(args.benchmark_log).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    import sys

    sys.path.insert(0, str(project_dir))
    from nsanqs.release import RELEASE_ID
    from nsanqs.source_hash import source_tree_hash

    history_path = run_dir / "history.json"
    summary_path = run_dir / "run_summary.json"
    events_path = run_dir / "numerical_events.json"
    final_path = run_dir / "final_fixed_target_diagnostics.json"
    checkpoint_path = run_dir / "checkpoint.pt"
    required = [
        history_path,
        summary_path,
        events_path,
        final_path,
        checkpoint_path,
        preflight_path,
        benchmark_path,
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise SystemExit("missing required artifacts: " + ", ".join(missing))

    history = load_array(history_path)
    summary = load_object(summary_path)
    events = load_object(events_path)
    final = load_object(final_path)
    preflight = load_object(preflight_path)
    benchmark_text = benchmark_path.read_text(encoding="utf-8", errors="replace")
    current_source_hash = source_tree_hash()
    identity_ok = (
        RELEASE_ID == EXPECTED_RELEASE
        and current_source_hash == EXPECTED_SOURCE_SHA256
        and preflight.get("release_id") == EXPECTED_RELEASE
        and preflight.get("code_sha256") == EXPECTED_SOURCE_SHA256
    )
    preflight_ok = preflight.get("status") == "PASS"
    benchmark_ok = benchmark_passed(benchmark_text)
    runtime = preflight.get("runtime")
    runtime_ok = platform_runtime_passed(runtime, args.partition, args.job_id)
    finite_ok = all_finite(history) and all_finite(summary) and all_finite(final)
    sync_ok, max_model_difference = model_sync_ok(history)
    nonfinite_events = nonfinite_event_count(events)
    stages = sorted(
        {
            int(row["stage"])
            for row in history
            if isinstance(row.get("stage"), int)
        }
    )
    expected_stages = {1, 2, 3} if args.profile in {"quick", "distributed"} else None
    stages_ok = expected_stages is None or expected_stages.issubset(set(stages))
    platform_execution_passed = all(
        [
            identity_ok,
            preflight_ok,
            benchmark_ok,
            runtime_ok,
            bool(history),
            finite_ok,
            sync_ok,
            nonfinite_events == 0,
            stages_ok,
            args.partition in {"P107-A100", "P107-RTX5090", "local-test"},
        ]
    )
    optimization_qualified = bool(summary.get("optimization_qualified", False))
    production_qualified = bool(summary.get("production_qualified", False))
    competition_evidence_passed = bool(
        args.profile == "evidence"
        and platform_execution_passed
        and optimization_qualified
    )
    scope = (
        "formal_4x4_evidence"
        if args.profile == "evidence"
        else "demonstration_only"
    )
    sites = lattice_sites(history, summary)
    energy_rows = []
    for index, row in enumerate(history, start=1):
        energy = energy_from_row(row)
        stage = row.get("stage")
        if energy is not None and isinstance(stage, int):
            step = row.get("step")
            step_value = int(step) if isinstance(step, int) else index
            energy_rows.append((step_value, energy / sites, stage))
    initial_energy = energy_rows[0][1] if energy_rows else None
    final_energy = energy_rows[-1][1] if energy_rows else None

    artifact_hashes = {
        path.name: sha256(path)
        for path in required
    }
    evidence = {
        "schema": "nsanqs_107_run_evidence_v1",
        "profile": args.profile,
        "scope": scope,
        "platform": {
            "partition": args.partition,
            "slurm_job_id": args.job_id,
            "host_report_platform": platform.platform(),
            "preflight_runtime": runtime,
        },
        "identity": {
            "release_id": RELEASE_ID,
            "source_sha256": current_source_hash,
            "expected_release_id": EXPECTED_RELEASE,
            "expected_source_sha256": EXPECTED_SOURCE_SHA256,
            "verified": identity_ok,
        },
        "checks": {
            "preflight_passed": preflight_ok,
            "exact_2x2_benchmark_passed": benchmark_ok,
            "platform_runtime_bound": runtime_ok,
            "history_nonempty": bool(history),
            "all_reported_numbers_finite": finite_ok,
            "model_synchronized": sync_ok,
            "max_model_parameter_difference": max_model_difference,
            "nonfinite_numerical_events": nonfinite_events,
            "stages_seen": stages,
            "required_stage_coverage_passed": stages_ok,
        },
        "training": {
            "completed_steps": len(history),
            "sites": sites,
            "initial_energy_per_site": initial_energy,
            "final_energy_per_site": final_energy,
            "optimization_qualified": optimization_qualified,
            "production_qualified": production_qualified,
            "run_status": summary.get("status"),
        },
        "platform_execution_passed": platform_execution_passed,
        "competition_evidence_passed": competition_evidence_passed,
        "artifact_sha256": artifact_hashes,
        "interpretation": (
            "This run is end-to-end platform evidence, not a convergence claim."
            if scope == "demonstration_only"
            else "Formal scientific qualification remains governed by run_summary.json."
        ),
    }

    (output_dir / "107_RUN_EVIDENCE.json").write_text(
        json.dumps(evidence, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "energy_curve.svg").write_text(
        render_svg(energy_rows, f"NSANQS 107 {args.profile} run"),
        encoding="utf-8",
    )
    markdown = [
        f"# NSANQS 107 平台运行报告（{args.profile}）",
        "",
        f"- 平台分区：`{args.partition}`",
        f"- Slurm Job ID：`{args.job_id}`",
        f"- release：`{RELEASE_ID}`",
        f"- source SHA-256：`{current_source_hash}`",
        f"- 运行范围：`{scope}`",
        f"- `platform_execution_passed={str(platform_execution_passed).lower()}`",
        f"- `source_identity_verified={str(identity_ok).lower()}`",
        f"- `competition_evidence_passed={str(competition_evidence_passed).lower()}`",
        "",
        "## 验收结果",
        "",
        f"- CUDA/数值 preflight：`{preflight.get('status')}`",
        f"- 2×2 精确基准：`{'PASS' if benchmark_ok else 'FAIL'}`",
        f"- CUDA/Slurm 运行时绑定：`{'PASS' if runtime_ok else 'FAIL'}`",
        f"- 完成训练步数：`{len(history)}`",
        f"- 覆盖 Stage：`{stages}`",
        f"- 全部报告数值有限：`{str(finite_ok).lower()}`",
        f"- 多 rank 最大参数差：`{max_model_difference}`",
        f"- 非有限数值事件：`{nonfinite_events}`",
        f"- optimization qualified：`{str(optimization_qualified).lower()}`",
        f"- production qualified：`{str(production_qualified).lower()}`",
        "",
        "## 能量轨迹",
        "",
        f"- 初始能量/格点：`{initial_energy}`",
        f"- 末次训练批能量/格点：`{final_energy}`",
        "- 训练批能量含蒙特卡洛噪声，单个 batch 可暂时低于精确基态；它不是冻结长链变分能量。",
        "",
        "![energy curve](energy_curve.svg)",
        "",
        "## 解释边界",
        "",
        (
            "本次 quick/distributed/smoke 为从随机初始化开始的 107 端到端运行证据。"
            "阶段切换为短程展示而放宽，因此不能据此声称物理收敛。"
            if scope == "demonstration_only"
            else
            "本次 evidence 使用正式 Stage gate。是否具备科学资格只能按上述 qualification 字段解释；"
            "运行完成不自动等于基态精度达到 SOTA。"
        ),
        "",
        "物理所 8×8 历史结果属于外部大规模扩展，不是本次 107 作业的产物。",
        "",
        "## 可复核产物",
        "",
    ]
    markdown.extend(
        f"- `{name}`：`{digest}`" for name, digest in sorted(artifact_hashes.items())
    )
    (output_dir / "107_RUN_REPORT_CN.md").write_text(
        "\n".join(markdown) + "\n", encoding="utf-8"
    )
    print(f"platform_execution_passed={str(platform_execution_passed).lower()}")
    print(f"source_identity_verified={str(identity_ok).lower()}")
    print(f"competition_evidence_passed={str(competition_evidence_passed).lower()}")
    if not platform_execution_passed:
        raise SystemExit("107 platform evidence validation failed")


if __name__ == "__main__":
    main()

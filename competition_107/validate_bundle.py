from __future__ import annotations

import argparse
import json
import py_compile
import subprocess
import sys
import tempfile
from pathlib import Path


EXPECTED_RELEASE = "NSA-NQS-SA-2026.07.29-stagewise-v7.3.1-multigpu-dev5"
EXPECTED_SOURCE_SHA256 = (
    "1c0d156c3049db3072e633f1aa08bd2fd2675bbcbc7df29a379388b175c3a5b8"
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the NSANQS 107 bundle")
    parser.add_argument("project_dir", nargs="?", default=Path(__file__).parents[1])
    args = parser.parse_args()
    root = Path(args.project_dir).resolve()
    sys.path.insert(0, str(root))

    from nsanqs.release import RELEASE_ID
    from nsanqs.source_hash import source_tree_hash

    required = [
        root / "COMPETITION_107_README_CN.md",
        root / "competition_107" / "README_CN.md",
        root / "competition_107" / "DECISION_RECORD_CN.md",
        root / "competition_107" / "HISTORICAL_EVIDENCE_CN.md",
        root / "competition_107" / "COMPETITION_NARRATIVE_CN.md",
        root / "competition_107" / "SUBMISSION_STATUS_CN.md",
        root / "competition_107" / "submit_107.sh",
        root / "competition_107" / "run_107.sbatch",
        root / "competition_107" / "build_107_report.py",
        root / "competition_107" / "test_build_107_report.py",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise SystemExit("missing bundle files: " + ", ".join(missing))

    with tempfile.TemporaryDirectory(prefix="nsanqs-107-validate-") as temporary:
        py_compile.compile(
            str(root / "competition_107" / "build_107_report.py"),
            cfile=str(Path(temporary) / "build_107_report.pyc"),
            doraise=True,
        )
    subprocess.run(
        ["bash", "-n", str(root / "competition_107" / "submit_107.sh")],
        check=True,
    )
    subprocess.run(
        ["bash", "-n", str(root / "competition_107" / "run_107.sbatch")],
        check=True,
    )
    subprocess.run(
        [sys.executable, "-m", "unittest", "competition_107.test_build_107_report"],
        cwd=root,
        check=True,
    )
    result = {
        "schema": "nsanqs_107_bundle_validation_v1",
        "release_id": RELEASE_ID,
        "source_sha256": source_tree_hash(),
        "release_verified": RELEASE_ID == EXPECTED_RELEASE,
        "source_identity_verified": source_tree_hash() == EXPECTED_SOURCE_SHA256,
        "required_files_present": True,
        "python_compile_passed": True,
        "shell_syntax_passed": True,
        "report_contract_tests_passed": True,
    }
    result["passed"] = all(
        [
            result["release_verified"],
            result["source_identity_verified"],
            result["required_files_present"],
            result["python_compile_passed"],
            result["shell_syntax_passed"],
            result["report_contract_tests_passed"],
        ]
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    if not result["passed"]:
        raise SystemExit("bundle validation failed")


if __name__ == "__main__":
    main()

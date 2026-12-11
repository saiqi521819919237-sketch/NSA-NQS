from __future__ import annotations

import hashlib
from pathlib import Path


_SOURCE_SUFFIXES = {".py", ".txt", ".md", ".sbatch"}
_SOURCE_NAMES = {"requirements.txt"}
_EXCLUDED_PARTS = {"__pycache__", ".pytest_cache", ".git", "results"}


def source_tree_hash(package_root: str | Path | None = None) -> str:
    """Hash source and run-contract files without importing numerical runtimes."""

    root = (
        Path(package_root)
        if package_root is not None
        else Path(__file__).resolve().parent
    )
    digest = hashlib.sha256()
    files = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if any(
            part in _EXCLUDED_PARTS or part.startswith("results_")
            for part in relative.parts
        ):
            continue
        if path.suffix not in _SOURCE_SUFFIXES and path.name not in _SOURCE_NAMES:
            continue
        files.append((relative.as_posix(), path))
    for relative, path in sorted(files):
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()

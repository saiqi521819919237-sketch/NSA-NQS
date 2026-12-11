from __future__ import annotations

import os
import sys


def require_legacy_opt_in(entrypoint: str) -> None:
    """Prevent historical training entrypoints from producing formal results."""

    if os.environ.get("NSANQS_ALLOW_LEGACY") != "1":
        raise SystemExit(
            f"{entrypoint} is a historical, non-production entrypoint. "
            "Use run_sampler_aware.py for formal physics runs. "
            "For deliberate historical reproduction only, set "
            "NSANQS_ALLOW_LEGACY=1."
        )
    print(
        "WARNING: legacy NSA-NQS path enabled; outputs are not "
        "sampler-aware production-qualified.",
        file=sys.stderr,
    )

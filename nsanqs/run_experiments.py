import sys
from pathlib import Path


PACKAGE_PARENT = Path(__file__).resolve().parent.parent
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

if __name__ == "__main__":
    from nsanqs.legacy_guard import require_legacy_opt_in

    require_legacy_opt_in("run_experiments.py")
    from nsanqs.experiments.run_experiments import run_comparison

    run_comparison(nx=2, ny=2, U=4.0, t=1.0, n_steps=1000)

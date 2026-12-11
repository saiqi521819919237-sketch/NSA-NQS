import sys
from pathlib import Path


PACKAGE_PARENT = Path(__file__).resolve().parent.parent
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

if __name__ == "__main__":
    from nsanqs.legacy_guard import require_legacy_opt_in

    require_legacy_opt_in("experiment_4x4.py")
    from nsanqs.experiments.experiment_4x4 import main

    main()

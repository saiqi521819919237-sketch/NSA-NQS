import sys
from pathlib import Path


PACKAGE_PARENT = Path(__file__).resolve().parent.parent
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from nsanqs.tools.evaluate_frozen_sampler_aware import main


if __name__ == "__main__":
    main()

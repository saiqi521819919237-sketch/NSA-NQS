import sys
from pathlib import Path

import numpy as np


PROJECT_DIR = Path(__file__).resolve().parents[1]
PACKAGE_PARENT = PROJECT_DIR.parent
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from nsanqs.hamiltonian import build_hubbard_hamiltonian_sparse


def _sector_indices(n_orbitals, n_electrons=None, n_up=None, n_down=None):
    sector = []
    n_sites = n_orbitals // 2
    for state in range(1 << n_orbitals):
        bits = [(state >> i) & 1 for i in range(n_orbitals)]
        if n_electrons is not None and sum(bits) != n_electrons:
            continue
        if n_up is not None:
            up_count = sum(bits[2 * s] for s in range(n_sites))
            if up_count != n_up:
                continue
        if n_down is not None:
            down_count = sum(bits[2 * s + 1] for s in range(n_sites))
            if down_count != n_down:
                continue
        sector.append(state)
    return sector


def main():
    nx, ny, U, t = 2, 2, 4.0, 1.0
    H, n_orbitals = build_hubbard_hamiltonian_sparse(nx, ny, U, t)

    from scipy.sparse.linalg import eigsh

    for name, sector in [
        ("N=4", _sector_indices(n_orbitals, n_electrons=4)),
        ("N_up=2,N_down=2", _sector_indices(n_orbitals, n_up=2, n_down=2)),
    ]:
        H_sec = H[np.ix_(sector, sector)]
        e, v = eigsh(H_sec, k=1, which="SA")
        vec = v[:, 0]
        print(f"{name:18s}: dim={len(sector):3d}, E0={e[0]:.9f}")
        print(
            f"  ground-state signs: positive={np.sum(vec > 1e-10)}, "
            f"negative={np.sum(vec < -1e-10)}, near_zero={np.sum(np.abs(vec) <= 1e-10)}"
        )


if __name__ == "__main__":
    main()

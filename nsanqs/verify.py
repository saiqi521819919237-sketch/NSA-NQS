import torch
import numpy as np

try:
    from .config import Config
    from .model import DirectNet
    from .hamiltonian import (
        HubbardHamiltonian,
        build_hubbard_hamiltonian_sparse,
        exact_diagonalization,
    )
    from .train import generate_all_configs, compute_energy_exact
except ImportError:  # Allow running this file directly during quick experiments.
    from config import Config
    from model import DirectNet
    from hamiltonian import (
        HubbardHamiltonian,
        build_hubbard_hamiltonian_sparse,
        exact_diagonalization,
    )
    from train import generate_all_configs, compute_energy_exact


def verify_model(model, config, verbose=True):
    hamiltonian = HubbardHamiltonian(
        config.nx, config.ny, config.U, config.t, config.n_electrons
    )

    H_sp, n_orb = build_hubbard_hamiltonian_sparse(config.nx, config.ny, config.U, config.t)
    dim = 2**n_orb
    sector = []
    for i in range(dim):
        bits = [(i >> orb) & 1 for orb in range(n_orb)]
        n_total = sum(bits)
        n_up = sum(bits[2 * s] for s in range(config.n_sites))
        n_down = sum(bits[2 * s + 1] for s in range(config.n_sites))
        if (
            n_total == config.n_electrons
            and n_up == config.n_up
            and n_down == config.n_down
        ):
            sector.append(i)

    if len(sector) > 10000:
        if verbose:
            print(f"Hilbert space too large for exact diagonalization ({len(sector)} states)")
        return None

    from scipy.sparse.linalg import eigsh
    H_sec = H_sp[np.ix_(sector, sector)]
    e_exact, _ = eigsh(H_sec, k=1, which='SA')
    E_exact = e_exact[0]

    all_configs = generate_all_configs(
        config.n_orbitals, config.n_electrons, config.n_up, config.n_down
    )
    energy, _ = compute_energy_exact(model, hamiltonian, all_configs)
    E_model = energy.item()

    error = abs(E_model - E_exact) / abs(E_exact) * 100

    if verbose:
        print(f"System: {config.nx}x{config.ny} Hubbard, U/t={config.U/config.t:.1f}")
        print(f"  Exact energy:  {E_exact:.6f}")
        print(f"  Model energy:  {E_model:.6f}")
        print(f"  Relative error: {error:.2f}%")

    return {
        'exact_energy': E_exact,
        'model_energy': E_model,
        'relative_error': error,
    }

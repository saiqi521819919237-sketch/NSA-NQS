from .config import Config, NSAConfig


_LAZY_EXPORTS = {
    "HubbardHamiltonian": ("hamiltonian", "HubbardHamiltonian"),
    "build_hubbard_lattice": ("hamiltonian", "build_hubbard_lattice"),
    "build_hubbard_hamiltonian_sparse": (
        "hamiltonian",
        "build_hubbard_hamiltonian_sparse",
    ),
    "exact_diagonalization": ("hamiltonian", "exact_diagonalization"),
    "QiankunNet": ("model", "QiankunNet"),
    "DirectNet": ("model", "DirectNet"),
    "CausalTransformerBlock": ("model", "CausalTransformerBlock"),
    "HubbardNQS": ("nqs_model", "HubbardNQS"),
    "SlaterJastrowNQS": ("nqs_model", "SlaterJastrowNQS"),
    "NSparseAttention": ("nqs_model", "NSparseAttention"),
    "autoregressive_sample": ("sampler", "autoregressive_sample"),
    "validate_samples": ("sampler", "validate_samples"),
    "train_exact": ("train", "train_exact"),
    "train_vmc": ("train", "train_vmc"),
    "compute_eloc": ("train", "compute_eloc"),
    "compute_energy_exact": ("train", "compute_energy_exact"),
    "generate_all_configs": ("train", "generate_all_configs"),
    "RobustMCMC": ("vmc_train", "RobustMCMC"),
    "compute_eloc_vmc": ("vmc_train", "compute_eloc"),
    "compute_rhat": ("vmc_train", "compute_rhat"),
    "compute_ess": ("vmc_train", "compute_ess"),
    "fermion_sign_batch": ("vmc_train", "fermion_sign_batch"),
}


def __getattr__(name):
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module 'nsanqs' has no attribute {name!r}")

    module_name, attr_name = _LAZY_EXPORTS[name]
    from importlib import import_module

    module = import_module(f".{module_name}", __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


__all__ = ["Config", "NSAConfig", *_LAZY_EXPORTS.keys()]

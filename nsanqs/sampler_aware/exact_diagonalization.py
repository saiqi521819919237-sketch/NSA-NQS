from __future__ import annotations

from dataclasses import dataclass
import itertools
import math

import torch

from .config import HamiltonianConfig
from .model import SamplerAwareNSANQS
from .physics import LatticeGeometry, SiteStateCodec, connected_moves


@dataclass(frozen=True)
class ExactSectorSolution:
    configs: torch.Tensor
    hamiltonian: torch.Tensor
    eigenvalues: torch.Tensor
    eigenvectors: torch.Tensor
    hermiticity_max_abs: float

    @property
    def ground_energy(self) -> float:
        return float(self.eigenvalues[0])


def sector_dimension(cfg: HamiltonianConfig) -> int:
    return math.comb(cfg.n_sites, cfg.n_up) * math.comb(cfg.n_sites, cfg.n_down)


def enumerate_sector_configs(
    cfg: HamiltonianConfig, device: torch.device | None = None
) -> torch.Tensor:
    device = torch.device("cpu") if device is None else device
    configs = []
    for up_sites in itertools.combinations(range(cfg.n_sites), cfg.n_up):
        for down_sites in itertools.combinations(range(cfg.n_sites), cfg.n_down):
            up = torch.zeros(cfg.n_sites, dtype=torch.long, device=device)
            down = torch.zeros_like(up)
            up[list(up_sites)] = 1
            down[list(down_sites)] = 1
            configs.append(SiteStateCodec.encode(up, down))
    if not configs:
        raise ValueError("requested particle sector is empty")
    return torch.stack(configs)


def build_sector_hamiltonian(
    cfg: HamiltonianConfig,
    *,
    max_dimension: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Build H[x, x'] in the exact convention used by local energy."""

    dimension = sector_dimension(cfg)
    if dimension > max_dimension:
        raise ValueError(
            f"sector dimension {dimension} exceeds exact limit {max_dimension}"
        )
    configs = enumerate_sector_configs(cfg)
    geometry = LatticeGeometry(cfg)
    index = {tuple(config.tolist()): i for i, config in enumerate(configs)}
    hamiltonian = torch.zeros(
        (dimension, dimension), dtype=torch.complex128
    )
    for row, config in enumerate(configs):
        diagonal, terms = connected_moves(config, geometry)
        hamiltonian[row, row] += diagonal
        for term in terms:
            column = index[tuple(term.new_config.tolist())]
            # HamiltonianTerm.H_value follows the local-energy convention
            # E_loc(x)=sum_x' H[x,x'] psi(x')/psi(x).
            hamiltonian[row, column] += term.value
    hermiticity = float((hamiltonian - hamiltonian.mH).abs().max())
    if hermiticity > 1e-11:
        raise AssertionError(
            f"sampler-aware sector Hamiltonian is not Hermitian: {hermiticity}"
        )
    return configs, hamiltonian, hermiticity


def solve_sector_exact(
    cfg: HamiltonianConfig, *, max_dimension: int = 4096
) -> ExactSectorSolution:
    configs, hamiltonian, hermiticity = build_sector_hamiltonian(
        cfg, max_dimension=max_dimension
    )
    eigenvalues, eigenvectors = torch.linalg.eigh(hamiltonian)
    return ExactSectorSolution(
        configs=configs,
        hamiltonian=hamiltonian,
        eigenvalues=eigenvalues,
        eigenvectors=eigenvectors,
        hermiticity_max_abs=hermiticity,
    )


@torch.no_grad()
def exact_ground_state_summary(
    cfg: HamiltonianConfig, solution: ExactSectorSolution
) -> dict[str, object]:
    ground = solution.eigenvalues[0]
    tolerance = max(1e-10, 1e-9 * max(1.0, abs(float(ground))))
    degeneracy = int(torch.count_nonzero((solution.eigenvalues - ground).abs() <= tolerance))
    first_above = (
        float(solution.eigenvalues[degeneracy])
        if degeneracy < len(solution.eigenvalues) else None
    )
    vector = solution.eigenvectors[:, 0]
    probability = vector.abs().square()
    up, down = SiteStateCodec.decode(solution.configs)
    doublon = (up * down).sum(dim=1).double()
    parity = torch.where(
        torch.arange(cfg.n_sites).remainder(cfg.lx).add(
            torch.arange(cfg.n_sites).div(cfg.lx, rounding_mode="floor")
        ).remainder(2) == 0,
        torch.ones(cfg.n_sites, dtype=torch.double),
        -torch.ones(cfg.n_sites, dtype=torch.double),
    )
    staggered_spin = ((up - down).double() * parity).sum(dim=1)
    residual = solution.hamiltonian @ vector - ground * vector
    unique_ground_state = degeneracy == 1
    doublon_expectation = float(torch.sum(probability * doublon))
    staggered_square = float(
        torch.sum(probability * staggered_spin.square()) / (cfg.n_sites ** 2)
    )
    return {
        "sector_dimension": len(solution.configs),
        "ground_energy": float(ground),
        "ground_energy_per_site": float(ground) / cfg.n_sites,
        "ground_degeneracy": degeneracy,
        "first_energy_above_ground_multiplet": first_above,
        "gap_above_ground_multiplet": (
            None if first_above is None else first_above - float(ground)
        ),
        "ground_residual_norm": float(torch.linalg.vector_norm(residual)),
        "hermiticity_max_abs": solution.hermiticity_max_abs,
        "ground_observables_unique": unique_ground_state,
        "ground_observables_status": (
            "unique_ground_state"
            if unique_ground_state
            else "undefined_without_selecting_a_state_or_mixture_in_degenerate_subspace"
        ),
        "ground_doublon_count": (
            doublon_expectation if unique_ground_state else None
        ),
        "ground_doublon_per_site": (
            doublon_expectation / cfg.n_sites if unique_ground_state else None
        ),
        "ground_staggered_spin_squared_per_site_squared": (
            staggered_square if unique_ground_state else None
        ),
    }


@torch.no_grad()
def model_variational_summary(
    model: SamplerAwareNSANQS,
    solution: ExactSectorSolution,
) -> dict[str, object]:
    device = next(model.parameters()).device
    configs = solution.configs.to(device)
    log_psi = model.log_psi_full(configs).to(torch.complex128).cpu()
    finite = torch.isfinite(log_psi.real) & torch.isfinite(log_psi.imag)
    if not bool(torch.any(finite)):
        raise ValueError("model has zero amplitude on the entire exact sector")
    shift = log_psi.real[finite].max()
    psi = torch.zeros_like(log_psi)
    psi[finite] = torch.exp(log_psi[finite] - shift)
    norm = torch.vdot(psi, psi).real
    h_psi = solution.hamiltonian @ psi
    energy_complex = torch.vdot(psi, h_psi) / norm
    residual = h_psi - energy_complex.real * psi
    variance = torch.vdot(residual, residual).real / norm
    support = psi.abs() > 0
    local_energy = h_psi[support] / psi[support]
    probability = psi[support].abs().square() / norm
    local_identity = torch.sum(probability * local_energy)

    ground = solution.eigenvalues[0]
    tolerance = max(1e-10, 1e-9 * max(1.0, abs(float(ground))))
    degeneracy = int(torch.count_nonzero((solution.eigenvalues - ground).abs() <= tolerance))
    normalized = psi / torch.sqrt(norm)
    ground_overlap = sum(
        float(torch.vdot(solution.eigenvectors[:, index], normalized).abs().square())
        for index in range(degeneracy)
    )
    energy = float(energy_complex.real)
    return {
        "energy": energy,
        "energy_per_site": energy / model.hcfg.n_sites,
        "imaginary_energy_abs": abs(float(energy_complex.imag)),
        "variance": float(variance),
        "energy_above_exact": energy - float(ground),
        "variational_bound_ok": energy >= float(ground) - 1e-9,
        "local_energy_identity_abs_error": abs(
            float((local_identity - energy_complex).abs())
        ),
        "ground_subspace_overlap": ground_overlap,
        "support_config_count": int(torch.count_nonzero(support)),
        "sector_dimension": len(psi),
    }

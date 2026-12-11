import numpy as np
import torch
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import eigsh


def build_hubbard_lattice(nx, ny):
    n_sites = nx * ny
    neighbors = []
    for s in range(n_sites):
        ix = s % nx
        iy = s // nx
        right = (ix + 1) % nx + iy * nx
        left = (ix - 1) % nx + iy * nx
        up = ix + ((iy + 1) % ny) * nx
        down = ix + ((iy - 1) % ny) * nx
        site_neighbors = sorted(set([right, left, up, down]))
        neighbors.append(site_neighbors)
    return n_sites, neighbors


def site_to_orbitals(site):
    return (2 * site, 2 * site + 1)


def build_hubbard_hamiltonian_sparse(nx, ny, U, t):
    n_sites, neighbors = build_hubbard_lattice(nx, ny)
    n_orbitals = 2 * n_sites
    dim = 1 << n_orbitals

    H = lil_matrix((dim, dim), dtype=np.float64)

    for s in range(n_sites):
        orb_up, orb_down = site_to_orbitals(s)
        for config in range(dim):
            if (config >> orb_up) & 1 and (config >> orb_down) & 1:
                H[config, config] += U

    for s in range(n_sites):
        for s2 in neighbors[s]:
            if s2 <= s:
                continue
            for spin_orb in [0, 1]:
                orb_i = 2 * s + spin_orb
                orb_j = 2 * s2 + spin_orb

                for config in range(dim):
                    occ_i = (config >> orb_i) & 1
                    occ_j = (config >> orb_j) & 1
                    if occ_i == 0 and occ_j == 1:
                        new_config = config
                        new_config |= (1 << orb_i)
                        new_config &= ~(1 << orb_j)
                        sign = _fermion_sign(config, orb_j, orb_i, n_orbitals)
                        H[new_config, config] += -t * sign
                        H[config, new_config] += -t * sign

    return csr_matrix(H), n_orbitals


def _fermion_sign(config, orb_from, orb_to, n_orbitals):
    lo = min(orb_from, orb_to)
    hi = max(orb_from, orb_to)
    count = 0
    for k in range(lo + 1, hi):
        if (config >> k) & 1:
            count += 1
    return 1.0 if count % 2 == 0 else -1.0


def exact_diagonalization(nx, ny, U, t):
    H, n_orbitals = build_hubbard_hamiltonian_sparse(nx, ny, U, t)
    eigenvalues, _ = eigsh(H, k=1, which='SA')
    return eigenvalues[0]


class HubbardHamiltonian:
    def __init__(self, nx, ny, U, t, n_electrons):
        self.nx = nx
        self.ny = ny
        self.U = U
        self.t = t
        self.n_electrons = n_electrons
        self.n_sites, self.neighbors = build_hubbard_lattice(nx, ny)
        self.n_orbitals = 2 * self.n_sites

        self._neighbor_pairs = []
        for s in range(self.n_sites):
            for s2 in self.neighbors[s]:
                if s2 > s:
                    self._neighbor_pairs.append((s, s2))

        self._hop_clusters = []
        for s1, s2 in self._neighbor_pairs:
            for spin_idx in [0, 1]:
                oi = 2 * s1 + spin_idx
                oj = 2 * s2 + spin_idx
                self._hop_clusters.append((oi, oj))

    def get_coupled_configs(self, x):
        x_np = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.array(x)
        coupled = []

        onsite_e = 0.0
        for s in range(self.n_sites):
            if x_np[2 * s] == 1 and x_np[2 * s + 1] == 1:
                onsite_e += self.U
        coupled.append((x_np.copy(), onsite_e))

        for s1, s2 in self._neighbor_pairs:
            for spin_idx in [0, 1]:
                orb_i = 2 * s1 + spin_idx
                orb_j = 2 * s2 + spin_idx

                if x_np[orb_i] == 0 and x_np[orb_j] == 1:
                    x_new = x_np.copy()
                    x_new[orb_i] = 1
                    x_new[orb_j] = 0
                    sign = _fermion_sign_np(x_np, orb_j, orb_i)
                    coupled.append((x_new, -self.t * sign))

                elif x_np[orb_j] == 0 and x_np[orb_i] == 1:
                    x_new = x_np.copy()
                    x_new[orb_j] = 1
                    x_new[orb_i] = 0
                    sign = _fermion_sign_np(x_np, orb_i, orb_j)
                    coupled.append((x_new, -self.t * sign))

        return coupled

    def compute_eloc(self, x, model, batch_size=256):
        x_t = x if isinstance(x, torch.Tensor) else torch.tensor(x, dtype=torch.long)
        if x_t.dim() == 1:
            x_t = x_t.unsqueeze(0)

        psi_x = model.psi(x_t)
        device = x_t.device
        coupled = self.get_coupled_configs(x_t[0])

        eloc = torch.tensor(
            0.0,
            dtype=torch.complex64 if psi_x.is_complex() else torch.float32,
            device=device,
        )

        x_prime_list = []
        matrix_elements = []
        for x_prime, h_val in coupled:
            if h_val != 0.0:
                x_prime_list.append(torch.tensor(x_prime, dtype=torch.long, device=device))
                matrix_elements.append(h_val)

        if len(x_prime_list) > 0:
            x_prime_batch = torch.stack(x_prime_list)
            psi_prime = model.psi(x_prime_batch)

            for idx, h_val in enumerate(matrix_elements):
                eloc = eloc + h_val * psi_prime[idx] / psi_x[0]

        return eloc.real

    def compute_eloc_batch(self, x_batch, model):
        x_t = x_batch if isinstance(x_batch, torch.Tensor) else torch.tensor(x_batch, dtype=torch.long)
        batch_size = x_t.shape[0]
        device = x_t.device

        psi_x = model.psi(x_t)

        all_x_prime = []
        all_h_vals = []
        all_indices = []

        for b in range(batch_size):
            coupled = self.get_coupled_configs(x_t[b])
            for x_prime, h_val in coupled:
                if h_val != 0.0:
                    all_x_prime.append(torch.tensor(x_prime, dtype=torch.long, device=device))
                    all_h_vals.append(h_val)
                    all_indices.append(b)

        eloc = torch.zeros(batch_size, dtype=psi_x.dtype, device=device)

        if len(all_x_prime) > 0:
            x_prime_batch = torch.stack(all_x_prime)
            h_vals = torch.tensor(all_h_vals, dtype=torch.float32, device=device)
            indices = torch.tensor(all_indices, dtype=torch.long, device=device)

            chunk_size = 512
            for start in range(0, len(x_prime_batch), chunk_size):
                end = min(start + chunk_size, len(x_prime_batch))
                psi_prime_chunk = model.psi(x_prime_batch[start:end])
                h_chunk = h_vals[start:end]
                idx_chunk = indices[start:end]

                ratios = h_chunk.to(psi_prime_chunk.dtype) * (
                    psi_prime_chunk / (psi_x[idx_chunk] + 1e-12)
                )
                eloc.scatter_add_(0, idx_chunk, ratios)

        return eloc.real


def _fermion_sign_np(config, orb_from, orb_to):
    lo = min(orb_from, orb_to)
    hi = max(orb_from, orb_to)
    count = 0
    for k in range(lo + 1, hi):
        if config[k] == 1:
            count += 1
    return 1.0 if count % 2 == 0 else -1.0

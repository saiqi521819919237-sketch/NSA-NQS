import time
from itertools import combinations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .config import Config
    from .model import QiankunNet, DirectNet
    from .sampler import autoregressive_sample, validate_samples
    from .hamiltonian import HubbardHamiltonian
except ImportError:  # Allow running this file directly during quick experiments.
    from config import Config
    from model import QiankunNet, DirectNet
    from sampler import autoregressive_sample, validate_samples
    from hamiltonian import HubbardHamiltonian


def generate_all_configs(n_orbitals, n_electrons, n_up=None, n_down=None):
    configs = []

    if n_up is not None or n_down is not None:
        n_sites = n_orbitals // 2
        if n_up is None:
            n_up = n_electrons - n_down
        if n_down is None:
            n_down = n_electrons - n_up

        up_orbitals = [2 * s for s in range(n_sites)]
        down_orbitals = [2 * s + 1 for s in range(n_sites)]
        for up_positions in combinations(up_orbitals, n_up):
            for down_positions in combinations(down_orbitals, n_down):
                cfg = [0] * n_orbitals
                for p in up_positions:
                    cfg[p] = 1
                for p in down_positions:
                    cfg[p] = 1
                configs.append(cfg)
    else:
        for positions in combinations(range(n_orbitals), n_electrons):
            cfg = [0] * n_orbitals
            for p in positions:
                cfg[p] = 1
            configs.append(cfg)

    return torch.tensor(configs, dtype=torch.long)


def _build_coupled_arrays(hamiltonian, x_batch):
    n = x_batch.shape[0]
    all_x_prime = []
    all_h_vals = []
    all_batch_idx = []
    for b in range(n):
        coupled = hamiltonian.get_coupled_configs(x_batch[b])
        for x_prime, h_val in coupled:
            if abs(h_val) > 1e-12:
                all_x_prime.append(x_prime)
                all_h_vals.append(h_val)
                all_batch_idx.append(b)
    return all_x_prime, all_h_vals, all_batch_idx


def _eval_psi_chunked(model, x_prime_t, chunk_size):
    psi_chunks = []
    for start in range(0, len(x_prime_t), chunk_size):
        end = min(start + chunk_size, len(x_prime_t))
        psi_chunks.append(model.psi(x_prime_t[start:end]))
    return torch.cat(psi_chunks)


def compute_energy_exact(model, hamiltonian, x_batch, chunk_size=512):
    n = x_batch.shape[0]
    device = x_batch.device
    psi_x = model.psi(x_batch)

    all_x_prime, all_h_vals, all_batch_idx = _build_coupled_arrays(hamiltonian, x_batch)

    psi_sq = (psi_x * psi_x.conj()).real
    norm = psi_sq.sum()

    if len(all_x_prime) == 0:
        return torch.tensor(0.0, requires_grad=True, device=device), norm

    x_prime_t = torch.tensor(np.array(all_x_prime), dtype=torch.long, device=device)
    h_vals_t = torch.tensor(all_h_vals, dtype=torch.float32, device=device)
    batch_idx = torch.tensor(all_batch_idx, dtype=torch.long, device=device)

    psi_prime = _eval_psi_chunked(model, x_prime_t, chunk_size)
    contributions = h_vals_t.to(psi_prime.dtype) * psi_prime

    h_psi = torch.zeros(n, dtype=psi_prime.dtype, device=device)
    h_psi = h_psi.index_add(0, batch_idx, contributions)

    energy = (psi_x.conj() * h_psi).sum().real / norm
    return energy, norm


def compute_eloc(model, hamiltonian, x_batch, chunk_size=512):
    n = x_batch.shape[0]
    with torch.no_grad():
        device = x_batch.device
        psi_x = model.psi(x_batch)

        all_x_prime, all_h_vals, all_batch_idx = _build_coupled_arrays(hamiltonian, x_batch)

        if len(all_x_prime) == 0:
            return torch.zeros(n, dtype=psi_x.dtype, device=device)

        x_prime_t = torch.tensor(np.array(all_x_prime), dtype=torch.long, device=device)
        h_vals_t = torch.tensor(all_h_vals, dtype=torch.float32, device=device)
        batch_idx = torch.tensor(all_batch_idx, dtype=torch.long, device=device)

        psi_prime = _eval_psi_chunked(model, x_prime_t, chunk_size)
        ratios = h_vals_t.to(psi_prime.dtype) * psi_prime / (psi_x[batch_idx] + 1e-12)

        eloc = torch.zeros(n, dtype=psi_prime.dtype, device=device)
        eloc = eloc.index_add(0, batch_idx, ratios)
    return eloc


def vmc_loss(model, eloc, x_batch):
    log_amp = model.log_amp(x_batch) if hasattr(model, "log_amp") else None
    if log_amp is None:
        log_psi = torch.log(model.psi(x_batch).abs() + 1e-12)
    else:
        log_psi = log_amp

    eloc_real = eloc.real if eloc.is_complex() else eloc
    baseline = eloc_real.mean().detach()
    advantage = (eloc_real - baseline).detach()

    loss = 2.0 * (advantage * log_psi).mean()
    energy = eloc_real.mean().detach()
    return loss, energy, eloc_real.std().detach()


def train_exact(config, model=None, hamiltonian=None, verbose=True, use_direct=True):
    torch.manual_seed(config.seed)

    if model is None:
        model = DirectNet(config) if use_direct else QiankunNet(config)
    if hamiltonian is None:
        hamiltonian = HubbardHamiltonian(
            config.nx, config.ny, config.U, config.t, config.n_electrons
        )

    all_configs = generate_all_configs(
        config.n_orbitals, config.n_electrons, config.n_up, config.n_down
    )
    n_configs = all_configs.shape[0]

    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    energy_history = []
    best_energy = float("inf")
    best_state = None

    if verbose:
        model_type = "DirectNet" if use_direct else "QiankunNet"
        print(
            f"Training NSA-NQS ({model_type}, exact) on "
            f"{config.nx}x{config.ny} Hubbard (U/t={config.U / config.t})"
        )
        print(f"  Hilbert space size: {n_configs}")
        print(f"  use_nsa={config.use_nsa}")
        if hasattr(model, "sign_rule"):
            print(f"  sign_rule={model.sign_rule}")
        print(f"  sector=(N_up={config.n_up}, N_down={config.n_down})")
        print()

    start_time = time.time()

    for step in range(config.n_steps):
        model.train()
        optimizer.zero_grad()

        energy, norm = compute_energy_exact(model, hamiltonian, all_configs)
        energy_val = energy.item()
        energy_history.append(energy_val)

        if energy_val < best_energy:
            best_energy = energy_val
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        energy.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()

        if verbose and step % config.log_every == 0:
            elapsed = time.time() - start_time
            print(
                f"Step {step:5d} | E = {energy_val:10.6f} | "
                f"best = {best_energy:10.6f} | "
                f"time = {elapsed:6.1f}s"
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    if verbose:
        total_time = time.time() - start_time
        print(f"\nTraining complete. Best energy: {best_energy:.6f}, Time: {total_time:.1f}s")

    return model, energy_history, best_energy


def train_vmc(config, model=None, hamiltonian=None, verbose=True):
    torch.manual_seed(config.seed)

    if model is None:
        model = QiankunNet(config)
    if hamiltonian is None:
        hamiltonian = HubbardHamiltonian(
            config.nx, config.ny, config.U, config.t, config.n_electrons
        )

    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    energy_history = []
    best_energy = float("inf")
    best_state = None

    if verbose:
        print(
            f"Training NSA-NQS (QiankunNet, VMC) on "
            f"{config.nx}x{config.ny} Hubbard (U/t={config.U / config.t})"
        )
        print(f"  n_orbitals={config.n_orbitals}, n_electrons={config.n_electrons}")
        print(f"  batch_size={config.batch_size}, use_nsa={config.use_nsa}")
        print()

    start_time = time.time()

    for step in range(config.n_steps):
        model.eval()
        with torch.no_grad():
            samples = autoregressive_sample(
                model, config.batch_size, config.n_orbitals, config.n_electrons
            )

        model.train()
        optimizer.zero_grad()

        eloc = compute_eloc(model, hamiltonian, samples)
        loss, energy_val_t, eloc_std_t = vmc_loss(model, eloc, samples)

        energy_val = energy_val_t.item()
        eloc_std = eloc_std_t.item()
        energy_history.append(energy_val)

        if energy_val < best_energy:
            best_energy = energy_val
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()

        if verbose and step % config.log_every == 0:
            elapsed = time.time() - start_time
            with torch.no_grad():
                correct, unique = validate_samples(samples, config.n_electrons)
            print(
                f"Step {step:5d} | E = {energy_val:10.6f} | "
                f"std = {eloc_std:8.4f} | "
                f"best = {best_energy:10.6f} | "
                f"unique = {unique:4d}/{config.batch_size} | "
                f"time = {elapsed:6.1f}s"
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    if verbose:
        total_time = time.time() - start_time
        print(f"\nTraining complete. Best energy: {best_energy:.6f}, Time: {total_time:.1f}s")

    return model, energy_history, best_energy

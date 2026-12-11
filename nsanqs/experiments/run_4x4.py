import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

PROJECT_DIR = Path(__file__).resolve().parents[1]
PACKAGE_PARENT = PROJECT_DIR.parent
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from nsanqs.config import Config, NSAConfig
from nsanqs.model import DirectNet
from nsanqs.hamiltonian import HubbardHamiltonian
from nsanqs.vmc_train import RobustMCMC, compute_eloc, compute_rhat, compute_ess
from nsanqs.sampler import validate_samples


def cosine_lr(step, max_lr, min_lr, warmup_steps, total_steps):
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


def train_4x4(config, model, hamiltonian, sampler, n_steps=1000, verbose=True,
               U_schedule=None, amp_reg_init=1e-4, amp_reg_final=1e-6):
    if U_schedule is None:
        U_schedule = [config.U]

    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, eps=1e-8)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: cosine_lr(step, config.learning_rate, 1e-5, 200, n_steps)
        / config.learning_rate,
    )

    energy_history = []
    best_energy = float("inf")
    best_state = None
    n_samples = config.batch_size
    n_between = 5

    if verbose:
        model_type = "NSA" if config.use_nsa else "Dense"
        n_params = sum(p.numel() for p in model.parameters())
        mode_str = "Exchange" if sampler._use_exchange else "Random"
        print(f"Training 4x4 Hubbard ({model_type}) U/t={config.U / config.t:.1f}")
        print(f"  params={n_params:,}, batch={config.batch_size}, lr={config.learning_rate}")
        print(f"  n_orbitals={config.n_orbitals}, n_electrons={config.n_electrons}")
        print(f"  proposal={mode_str}, U_schedule={U_schedule}")
        print()

    start_time = time.time()

    n_phases = len(U_schedule)
    steps_per_phase = n_steps // n_phases
    global_step = 0

    for phase, U_current in enumerate(U_schedule):
        hamiltonian = HubbardHamiltonian(
            config.nx, config.ny, U_current, config.t, config.n_electrons
        )
        sampler.hop_clusters = torch.tensor(
            hamiltonian._hop_clusters, dtype=torch.long, device=sampler.device
        )
        sampler.n_clusters = sampler.hop_clusters.shape[0]

        phase_steps = steps_per_phase if phase < n_phases - 1 else (
            n_steps - phase * steps_per_phase
        )

        for step in range(phase_steps):
            global_step += 1
            progress = global_step / n_steps

            model.eval()
            with torch.no_grad():
                samples = sampler.sample(model, n_samples, n_between=n_between)
            model.train()

            optimizer.zero_grad()

            eloc = compute_eloc(model, hamiltonian, samples)

            log_amp = model.log_amp(samples)

            eloc_real = eloc.real if eloc.is_complex() else eloc
            baseline = eloc_real.mean().detach()
            advantage = (eloc_real - baseline).detach()

            loss = 2.0 * (advantage * log_amp).mean()

            amp_reg_weight = amp_reg_init * (1.0 - progress) + amp_reg_final * progress
            amp_reg = amp_reg_weight * (log_amp ** 2).mean()
            loss = loss + amp_reg

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
            scheduler.step()

            energy_val = baseline.item()
            eloc_std = eloc_real.std().item()
            energy_history.append(energy_val)

            if energy_val < best_energy:
                best_energy = energy_val
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

            spc = sampler._spc
            n_chains = sampler.n_chains
            n_diag = spc * n_chains
            rhat = float('nan')
            ess = float('nan')
            if n_diag <= len(eloc) and spc >= 2:
                eloc_per_chain = eloc[:n_diag].reshape(spc, n_chains).t()
                rhat = compute_rhat(eloc_per_chain)
                ess = compute_ess(eloc_per_chain)

            if sampler.accept_rate < 0.15:
                n_between = min(n_between + 2, 20)
            elif sampler.accept_rate > 0.5 and n_between > 5:
                n_between = max(n_between - 1, 5)

            if eloc_std / max(abs(energy_val), 1.0) > 2.0:
                n_samples = min(n_samples * 2, 1024)
            elif eloc_std / max(abs(energy_val), 1.0) < 0.3 and n_samples > 128:
                n_samples = max(n_samples // 2, 128)

            if verbose and step % config.log_every == 0:
                elapsed = time.time() - start_time
                with torch.no_grad():
                    correct, unique = validate_samples(samples, config.n_electrons)
                e_per_site = energy_val / config.n_sites
                lr_now = optimizer.param_groups[0]["lr"]
                rhat_str = f"{rhat:.3f}" if not math.isnan(rhat) else "  N/A"
                ess_str = f"{ess:.0f}" if not math.isnan(ess) else " N/A"
                print(
                    f"Step {global_step:5d} | E={energy_val:10.4f} | E/site={e_per_site:8.4f} | "
                    f"std={eloc_std:8.4f} | best={best_energy:10.4f} | "
                    f"acc={sampler.accept_rate:.3f} | R_hat={rhat_str} | ESS={ess_str} | "
                    f"ns={n_samples} | nb={n_between} | "
                    f"lr={lr_now:.2e} | gnorm={grad_norm:.3f} | t={elapsed:6.1f}s"
                )

    if best_state is not None:
        model.load_state_dict(best_state)

    if verbose:
        total_time = time.time() - start_time
        print(f"\nDone. Best E={best_energy:.6f}, Time={total_time:.1f}s")

    return model, energy_history, best_energy


def run_experiment(tag, config, n_steps=1000, U_schedule=None):
    torch.manual_seed(config.seed)

    model = DirectNet(config)
    U_init = U_schedule[0] if U_schedule else config.U
    hamiltonian = HubbardHamiltonian(
        config.nx, config.ny, U_init, config.t, config.n_electrons
    )
    sampler = RobustMCMC(64, config.n_orbitals, config.n_electrons, hamiltonian=hamiltonian)

    print(f"Initial thermalization (200 steps)...")
    sampler.thermalize(model, n_steps=200)

    model, history, best_e = train_4x4(
        config, model, hamiltonian, sampler, n_steps=n_steps,
        U_schedule=U_schedule
    )

    return {
        "tag": tag,
        "best_energy": float(best_e),
        "use_nsa": config.use_nsa,
        "n_params": sum(p.numel() for p in model.parameters()),
        "history": [float(e) for e in history],
    }


def main():
    out_dir = PROJECT_DIR / "results_4x4"
    os.makedirs(out_dir, exist_ok=True)

    n_steps = 2000
    U = 4.0
    t = 1.0

    base = dict(
        nx=4, ny=4, U=U, t=t,
        d_model=64, n_head=4, n_layer=2, d_ffn=128, dim_head=16,
        sign_rule="marshall",
        batch_size=256, learning_rate=1e-4, grad_clip=0.5,
        log_every=100, seed=42,
    )

    results = {}

    print("=" * 70)
    print("EXPERIMENT 1: Dense Attention Baseline (4x4)")
    print("  Improvements: MetropolisExchange + Stats + Dynamic + Progressive")
    print("=" * 70)
    cfg_dense = Config(use_nsa=False, **base)
    results["dense"] = run_experiment("Dense", cfg_dense, n_steps=n_steps,
                                       U_schedule=[0.0, 1.0, 2.0, 4.0])

    print()
    print("=" * 70)
    print("EXPERIMENT 2: NSA Attention (4x4)")
    print("=" * 70)
    nsa_cfg = NSAConfig(
        sliding_window_size=4,
        compress_block_size=8,
        selection_block_size=8,
        num_selected_blocks=2,
    )
    cfg_nsa = Config(use_nsa=True, nsa=nsa_cfg, **base)
    results["nsa"] = run_experiment("NSA", cfg_nsa, n_steps=n_steps,
                                     U_schedule=[0.0, 1.0, 2.0, 4.0])

    print()
    print("=" * 70)
    print("COMPARISON SUMMARY")
    print("=" * 70)
    for tag, res in results.items():
        e = res["best_energy"]
        e_site = e / 16
        print(f"  {tag:6s}: best_E={e:10.4f}, E/site={e_site:8.4f}, params={res['n_params']:,}")

    with open(out_dir / "4x4_comparison.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {out_dir / '4x4_comparison.json'}")


if __name__ == "__main__":
    from nsanqs.legacy_guard import require_legacy_opt_in

    require_legacy_opt_in("experiments/run_4x4.py")
    main()

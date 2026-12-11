import json
import math
import os
import sys
import time
import argparse
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
PACKAGE_PARENT = PROJECT_DIR.parent

RUNTIME_DIR = PROJECT_DIR / ".runtime"
TMP_DIR = RUNTIME_DIR / "tmp"
TORCH_CACHE_DIR = RUNTIME_DIR / "torchinductor"
TMP_DIR.mkdir(parents=True, exist_ok=True)
TORCH_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TMP", str(TMP_DIR))
os.environ.setdefault("TEMP", str(TMP_DIR))
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(TORCH_CACHE_DIR))

import torch

if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from nsanqs.nqs_model import HubbardNQS, SlaterJastrowNQS
from nsanqs.config import Config, NSAConfig
from nsanqs.model import DirectNet
from nsanqs.vmc_train import RobustMCMC, compute_eloc, compute_rhat, compute_ess
from nsanqs.hamiltonian import HubbardHamiltonian


def parse_float_list(text):
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def inv_softplus(value):
    return math.log(math.expm1(max(float(value), 1e-8)))


def set_scalar_priors(model, doublon_penalty, spin_jastrow):
    if not (
            hasattr(model, "doublon_penalty_raw")
            and hasattr(model, "spin_jastrow_raw")):
        return
    with torch.no_grad():
        model.doublon_penalty_raw.fill_(inv_softplus(doublon_penalty))
        model.spin_jastrow_raw.fill_(inv_softplus(spin_jastrow))


def scalar_prior_values(model, effective=True):
    if not (
            hasattr(model, "doublon_penalty_raw")
            and hasattr(model, "spin_jastrow_raw")):
        return None
    scale = 1.0
    if effective and hasattr(model, "u_fraction"):
        scale = float(model.u_fraction.detach().item())
    doublon = torch.nn.functional.softplus(
        model.doublon_penalty_raw.detach()
    ).item() * scale
    spin = torch.nn.functional.softplus(
        model.spin_jastrow_raw.detach()
    ).item() * scale
    return doublon, spin


def af_order_value(model):
    if not hasattr(model, "af_order"):
        return None
    return float(model.af_order.detach().item())


def make_optimizer(model, lr, prior_lr):
    prior_keys = {"doublon_penalty_raw", "spin_jastrow_raw"}
    prior_params = []
    other_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.split(".")[-1] in prior_keys:
            prior_params.append(param)
        else:
            other_params.append(param)

    if prior_params and prior_lr > 0:
        return torch.optim.Adam(
            [
                {"params": other_params, "lr": lr},
                {"params": prior_params, "lr": prior_lr},
            ],
            eps=1e-8,
        )
    return torch.optim.Adam(model.parameters(), lr=lr, eps=1e-8)


def add_profile_time(profile_stats, key, start_time):
    if profile_stats is not None:
        profile_stats[key] = profile_stats.get(key, 0.0) + (time.perf_counter() - start_time)


def allocate_phase_steps(n_steps, phase_weights):
    total = sum(phase_weights)
    raw = [max(1, int(n_steps * w / total)) for w in phase_weights]
    diff = n_steps - sum(raw)
    raw[-1] += diff
    return raw


def auto_spin_exchange_prob(U_current, ansatz='hubbard'):
    if ansatz == 'slater':
        if U_current <= 0.5:
            return 0.0
        if U_current <= 1.5:
            return 0.15
        if U_current <= 2.0:
            return 0.25
        return 0.45
    if U_current <= 0.5:
        return 0.0
    if U_current <= 1.5:
        return 0.2
    if U_current <= 2.0:
        return 0.4
    return 0.75


def auto_global_exchange_prob(U_current, ansatz='hubbard'):
    if ansatz != 'slater':
        return 0.0
    if U_current <= 0.5:
        return 0.35
    if U_current <= 1.5:
        return 0.35
    if U_current <= 2.0:
        return 0.30
    return 0.25


def init_mode_for_u(U_current, ansatz='hubbard'):
    if ansatz == 'slater':
        return 'random'
    return 'random' if U_current <= 1.0 else 'single'


def build_nsa_config(nsa_config):
    if isinstance(nsa_config, NSAConfig):
        return nsa_config
    nsa_config = nsa_config or {}
    return NSAConfig(
        sliding_window_size=nsa_config.get('sliding_window_size', nsa_config.get('window_size', 4)),
        compress_block_size=nsa_config.get('compress_block_size', 8),
        selection_block_size=nsa_config.get('selection_block_size', 8),
        num_selected_blocks=nsa_config.get('num_selected_blocks', 2),
    )


def evaluate_energy(model, nx, ny, U, t, n_electrons, n_up, n_down,
                    ansatz, n_samples, thermalize_steps, spin_exchange_prob,
                    global_exchange_prob):
    n_sites = nx * ny
    n_orbitals = 2 * n_sites
    ham = HubbardHamiltonian(nx, ny, U, t, n_electrons)
    sampler = RobustMCMC(
        64, n_orbitals, n_electrons, hamiltonian=ham, n_flips=1,
        n_up=n_up, n_down=n_down,
        spin_exchange_prob=(
            auto_spin_exchange_prob(U, ansatz)
            if spin_exchange_prob is None else spin_exchange_prob
        ),
        global_exchange_prob=(
            auto_global_exchange_prob(U, ansatz)
            if global_exchange_prob is None else global_exchange_prob
        ),
        init_mode=init_mode_for_u(U, ansatz),
    )
    sampler.thermalize(model, n_steps=thermalize_steps)
    model.eval()
    with torch.no_grad():
        samples = sampler.sample(model, n_samples, n_between=50)
        eloc = compute_eloc(model, ham, samples)
    model.train()

    e_real = eloc.real if eloc.is_complex() else eloc
    spc = sampler._spc
    n_diag = spc * sampler.n_chains
    rhat = float('nan')
    ess = float('nan')
    if n_diag <= len(eloc) and spc >= 2:
        eloc_per_chain = eloc[:n_diag].reshape(spc, sampler.n_chains).t()
        rhat = compute_rhat(eloc_per_chain)
        ess = compute_ess(eloc_per_chain)

    doublon_mean = (
        (samples[:, 0::2] * samples[:, 1::2]).float().sum(dim=-1).mean().item()
    )
    return {
        'energy': e_real.mean().item(),
        'std': e_real.std().item(),
        'min': e_real.min().item(),
        'max': e_real.max().item(),
        'accept_rate': sampler.accept_rate,
        'rhat': rhat,
        'ess': ess,
        'doublon': doublon_mean,
        'n_samples': n_samples,
    }


def scan_slater_priors(model, nx, ny, U_target, t, n_electrons, n_up, n_down,
                       ansatz, af_orders, penalties, jastrows, n_samples,
                       thermalize_steps, spin_exchange_prob,
                       global_exchange_prob, physical_floor=-13.75):
    if ansatz != 'slater' or not hasattr(model, "set_u_fraction"):
        return None

    old_u_fraction = float(model.u_fraction.detach().item())
    old_doublon = float(model.doublon_penalty_raw.detach().item())
    old_spin = float(model.spin_jastrow_raw.detach().item())
    old_af = af_order_value(model)

    best = None
    model.set_u_fraction(1.0)
    print("\n  Slater prior scan at final U:")
    for af in af_orders:
        if hasattr(model, "set_af_order"):
            model.set_af_order(af, t=t)
        for penalty in penalties:
            for jastrow in jastrows:
                set_scalar_priors(model, penalty, jastrow)
                stats = evaluate_energy(
                    model, nx, ny, U_target, t, n_electrons, n_up, n_down,
                    ansatz, n_samples, thermalize_steps,
                    spin_exchange_prob, global_exchange_prob,
                )
                below_floor = stats['energy'] < physical_floor
                healthy = (
                    stats['accept_rate'] >= 0.04
                    and stats['std'] <= 80.0
                    and not below_floor
                )
                stderr = stats['std'] / math.sqrt(max(n_samples, 1))
                low_acc_penalty = max(0.0, 0.08 - stats['accept_rate']) * 20.0
                score = (
                    stats['energy'] + stderr
                    + 0.10 * af + 0.05 * penalty + 0.05 * jastrow
                    + low_acc_penalty
                )
                flag = " !" if below_floor else ""
                print(
                    f"    af={af:.3f}, g={penalty:.3f}, j={jastrow:.3f} | "
                    f"E={stats['energy']:9.4f}{flag} | std={stats['std']:5.2f} | "
                    f"score={score:9.4f} | acc={stats['accept_rate']:.3f} | "
                    f"dbl={stats['doublon']:.2f}"
                )
                if healthy and (best is None or score < best['score']):
                    best = {
                        'af_order': af,
                        'doublon_penalty': penalty,
                        'spin_jastrow': jastrow,
                        'score': score,
                        **stats,
                    }

    if best is None:
        with torch.no_grad():
            model.doublon_penalty_raw.fill_(old_doublon)
            model.spin_jastrow_raw.fill_(old_spin)
        if old_af is not None and hasattr(model, "set_af_order"):
            model.set_af_order(old_af, t=t)
        model.set_u_fraction(old_u_fraction)
        print("  Prior scan found no healthy candidate; keeping existing priors.")
        return None

    if hasattr(model, "set_af_order"):
        model.set_af_order(best['af_order'], t=t)
    set_scalar_priors(model, best['doublon_penalty'], best['spin_jastrow'])
    model.set_u_fraction(old_u_fraction)
    print(
        f"  Selected priors: af={best['af_order']:.3f}, "
        f"g={best['doublon_penalty']:.3f}, "
        f"j={best['spin_jastrow']:.3f}, scan_E={best['energy']:.4f}, "
        f"score={best['score']:.4f}"
    )
    return best


def run_4x4_experiment(tag, use_nsa=False, nsa_config=None,
                       n_steps=1200, lr=2e-5, seed=42,
                       prior_lr=5e-4,
                       U_schedule=None, phase_weights=None,
                       amp_reg_init=1e-3, amp_reg_final=1e-4,
                       n_samples_init=256, n_samples_max=512,
                       thermalize_steps=150, log_every=100,
                       min_accept_update=0.01,
                       energy_floor_per_site=-1.60,
                       max_eloc_std=80.0,
                       spin_exchange_prob=None,
                       global_exchange_prob=None,
                       eval_samples=1024,
                       prior_scan=True,
                       prior_scan_af_orders=None,
                       prior_scan_penalties=None,
                       prior_scan_jastrows=None,
                       prior_scan_samples=256,
                       prior_scan_thermalize=200,
                       max_log_amp=2.0,
                       ansatz='slater',
                       sign_rule='learned',
                       profile=False):
    nx, ny, U_target, t = 4, 4, 4.0, 1.0
    n_sites = nx * ny
    n_orbitals = 2 * n_sites
    n_electrons = n_sites
    n_up = n_sites // 2
    n_down = n_sites - n_up
    energy_floor = energy_floor_per_site * n_sites

    if U_schedule is None:
        U_schedule = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, U_target]
    if phase_weights is None:
        phase_weights = [1.0] * len(U_schedule)
        phase_weights[-2:] = [1.5, 2.0]
    if len(phase_weights) != len(U_schedule):
        raise ValueError("phase_weights must have the same length as U_schedule")

    torch.manual_seed(seed)

    if ansatz == 'slater':
        model = SlaterJastrowNQS(
            nx, ny, d_model=64, n_head=4, n_layer=2, d_ffn=128,
            use_nsa=use_nsa, nsa_config=nsa_config, max_log_amp=max_log_amp, t=t
        )
        model.set_u_fraction(U_schedule[0] / U_target if U_target > 0 else 0.0)
    elif ansatz == 'direct':
        cfg = Config(
            nx=nx, ny=ny, U=U_target, t=t,
            d_model=64, n_head=4, n_layer=2, d_ffn=128, dim_head=16,
            use_nsa=use_nsa, nsa=build_nsa_config(nsa_config),
            max_log_amp=max_log_amp, sign_rule=sign_rule,
            batch_size=n_samples_init, learning_rate=lr,
        )
        model = DirectNet(cfg)
    elif ansatz == 'hubbard':
        model = HubbardNQS(nx, ny, d_model=64, n_head=4, n_layer=2, d_ffn=128,
                           use_nsa=use_nsa, nsa_config=nsa_config, max_log_amp=max_log_amp)
        model.set_u_fraction(U_schedule[0] / U_target if U_target > 0 else 0.0)
    else:
        raise ValueError("ansatz must be 'slater', 'direct', or 'hubbard'")
    n_params = sum(p.numel() for p in model.parameters())

    if prior_scan_penalties is None:
        prior_scan_penalties = [0.40, 0.60, 0.80]
    if prior_scan_jastrows is None:
        prior_scan_jastrows = [0.0]
    if prior_scan_af_orders is None:
        prior_scan_af_orders = [0.0, 0.2, 0.4, 0.6]
    prior_scan_stats = None
    if prior_scan and ansatz == 'slater':
        prior_scan_stats = scan_slater_priors(
            model, nx, ny, U_target, t, n_electrons, n_up, n_down,
            ansatz, prior_scan_af_orders, prior_scan_penalties, prior_scan_jastrows,
            prior_scan_samples, prior_scan_thermalize,
            spin_exchange_prob, global_exchange_prob,
        )
    target_af_order = af_order_value(model) or 0.0

    ham = HubbardHamiltonian(nx, ny, U_schedule[0], t, n_electrons)
    sampler = RobustMCMC(
        64, n_orbitals, n_electrons, hamiltonian=ham, n_flips=2,
        n_up=n_up, n_down=n_down,
        spin_exchange_prob=(
            auto_spin_exchange_prob(U_schedule[0], ansatz)
            if spin_exchange_prob is None else spin_exchange_prob
        ),
        global_exchange_prob=(
            auto_global_exchange_prob(U_schedule[0], ansatz)
            if global_exchange_prob is None else global_exchange_prob
        ),
        init_mode=init_mode_for_u(U_schedule[0], ansatz)
    )

    mode_str = "Exchange" if sampler._use_exchange else "Random"
    print(f"\n{'='*60}")
    print(f"  {tag}")
    sign_desc = sign_rule if ansatz == 'direct' else ('slater determinant' if ansatz == 'slater' else 'marshall')
    print(f"  ansatz={ansatz} | sign={sign_desc}")
    print(f"  params={n_params:,} | lr={lr} | prior_lr={prior_lr} | max_log_amp={max_log_amp} | proposal={mode_str}")
    print(f"  U_schedule={U_schedule} | amp_reg: {amp_reg_init} -> {amp_reg_final}")
    print(f"  phase_weights={phase_weights} | n_samples_max={n_samples_max}")
    print(f"  eval_samples={eval_samples}")
    print(f"  guards: min_acc={min_accept_update}, E_floor={energy_floor:.2f}, max_std={max_eloc_std}")
    print(f"  spin_exchange_prob={'auto' if spin_exchange_prob is None else spin_exchange_prob}")
    print(f"  global_exchange_prob={'auto' if global_exchange_prob is None else global_exchange_prob}")
    priors = scalar_prior_values(model, effective=False)
    if priors is not None:
        af = af_order_value(model)
        af_str = f", af={af:.4f}" if af is not None else ""
        print(f"  scalar_priors(raw softplus): g={priors[0]:.4f}, j={priors[1]:.4f}{af_str}")
    print(f"{'='*60}")

    print(f"Thermalizing ({thermalize_steps} steps)...")
    sampler.thermalize(model, n_steps=thermalize_steps)

    optimizer = make_optimizer(model, lr=lr, prior_lr=prior_lr)
    warmup = min(300, n_steps // 4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda s: min(1.0, (s + 1) / warmup))

    history = []
    global_best_e = float('inf')
    global_best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    final_best_e = float('inf')
    final_best_state = None
    phase_summaries = []
    t0 = time.time()
    profile_stats = {
        'phase_thermalize': 0.0,
        'sample': 0.0,
        'eloc': 0.0,
        'loss': 0.0,
        'backward': 0.0,
        'optimizer': 0.0,
        'reset_thermalize': 0.0,
        'final_eval': 0.0,
        'updates': 0,
        'skips': 0,
    } if profile else None
    nan_count = 0
    skip_count = 0

    n_phases = len(U_schedule)
    phase_step_counts = allocate_phase_steps(n_steps, phase_weights)
    global_step = 0
    n_samples = n_samples_init
    n_between = 5

    for phase, U_current in enumerate(U_schedule):
        ham = HubbardHamiltonian(nx, ny, U_current, t, n_electrons)
        u_fraction = U_current / U_target if U_target > 0 else 0.0
        if hasattr(model, "set_af_order"):
            model.set_af_order(target_af_order * u_fraction, t=t)
        if hasattr(model, "set_u_fraction"):
            model.set_u_fraction(u_fraction)
        sampler.hop_clusters = torch.tensor(
            ham._hop_clusters, dtype=torch.long, device=sampler.device
        )
        sampler.n_clusters = sampler.hop_clusters.shape[0]
        sampler.site_pairs = torch.tensor(
            ham._neighbor_pairs, dtype=torch.long, device=sampler.device
        )
        sampler.n_site_pairs = sampler.site_pairs.shape[0]
        sampler.spin_exchange_prob = (
            auto_spin_exchange_prob(U_current, ansatz)
            if spin_exchange_prob is None else spin_exchange_prob
        )
        sampler.global_exchange_prob = (
            auto_global_exchange_prob(U_current, ansatz)
            if global_exchange_prob is None else global_exchange_prob
        )
        sampler.n_flips = 1 if U_current >= 2.0 else 2
        sampler.reset_chains(init_mode_for_u(U_current, ansatz))
        t_profile = time.perf_counter()
        sampler.thermalize(model, n_steps=thermalize_steps)
        add_profile_time(profile_stats, 'phase_thermalize', t_profile)

        ema_e = None
        phase_best_e = float('inf')
        phase_best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        phase_history = []
        is_final_phase = (phase == n_phases - 1)

        phase_steps = phase_step_counts[phase]

        print(f"\n-- Phase {phase + 1}/{n_phases}: U={U_current:.3f}, steps={phase_steps} --")

        for step in range(phase_steps):
            global_step += 1
            progress = global_step / n_steps

            model.eval()
            t_profile = time.perf_counter()
            with torch.no_grad():
                samples = sampler.sample(model, n_samples, n_between=n_between)
            add_profile_time(profile_stats, 'sample', t_profile)
            model.train()

            if sampler.accept_rate < min_accept_update:
                skip_count += 1
                if profile_stats is not None:
                    profile_stats['skips'] += 1
                if spin_exchange_prob is None and U_current >= 2.0:
                    max_spin = max(0.0, 0.95 - sampler.global_exchange_prob)
                    sampler.spin_exchange_prob = min(max_spin, sampler.spin_exchange_prob + 0.05)
                sampler.reset_chains(init_mode_for_u(U_current, ansatz))
                t_profile = time.perf_counter()
                sampler.thermalize(model, n_steps=max(20, thermalize_steps // 2))
                add_profile_time(profile_stats, 'reset_thermalize', t_profile)
                if step % log_every == 0:
                    print(
                        f"Step {global_step:5d} | LOW ACC={sampler.accept_rate:.3f} "
                        "-> skip sample and reset chains"
                    )
                continue

            t_profile = time.perf_counter()
            eloc = compute_eloc(model, ham, samples)
            add_profile_time(profile_stats, 'eloc', t_profile)
            e_real = eloc.real if eloc.is_complex() else eloc
            e_mean = e_real.mean().item()
            e_std = e_real.std().item()
            e_min = e_real.min().item()
            e_max = e_real.max().item()
            doublon_mean = (
                (samples[:, 0::2] * samples[:, 1::2]).float().sum(dim=-1).mean().item()
            )

            if math.isnan(e_mean) or math.isinf(e_mean):
                nan_count += 1
                model.load_state_dict(phase_best_state)
                sampler.reset_chains(init_mode_for_u(U_current, ansatz))
                t_profile = time.perf_counter()
                sampler.thermalize(model, n_steps=max(20, thermalize_steps // 2))
                add_profile_time(profile_stats, 'reset_thermalize', t_profile)
                continue

            if (
                    e_mean < energy_floor
                    or e_mean > 80.0
                    or e_std > max_eloc_std
                    or not math.isfinite(e_std)):
                skip_count += 1
                if profile_stats is not None:
                    profile_stats['skips'] += 1
                model.load_state_dict(phase_best_state)
                sampler.reset_chains(init_mode_for_u(U_current, ansatz))
                t_profile = time.perf_counter()
                sampler.thermalize(model, n_steps=max(20, thermalize_steps // 3))
                add_profile_time(profile_stats, 'reset_thermalize', t_profile)
                if step % log_every == 0:
                    print(
                        f"Step {global_step:5d} | BAD E batch: "
                        f"E={e_mean:.4f}, std={e_std:.2f}, min={e_min:.2f}, max={e_max:.2f}, "
                        f"doublon={doublon_mean:.2f} "
                        "-> restore phase best"
                    )
                continue

            spc = sampler._spc
            n_chains = sampler.n_chains
            n_diag = spc * n_chains
            rhat = float('nan')
            ess = float('nan')
            if n_diag <= len(eloc) and spc >= 2:
                eloc_per_chain = eloc[:n_diag].reshape(spc, n_chains).t()
                rhat = compute_rhat(eloc_per_chain)
                ess = compute_ess(eloc_per_chain)

            t_profile = time.perf_counter()
            if ema_e is None:
                ema_e = e_mean
            else:
                ema_e = 0.99 * ema_e + 0.01 * e_mean

            baseline = e_real.mean().detach()
            adv = (e_real - baseline).detach()
            adv = adv / (e_real.std().detach() + 1e-6)
            adv = torch.clamp(adv, min=-5.0, max=5.0)

            if hasattr(model, "log_prob"):
                log_abs_psi = 0.5 * model.log_prob(samples)
            else:
                log_abs_psi = model.log_amp(samples)
            loss = 2.0 * (adv * log_abs_psi).mean()

            amp_reg_weight = amp_reg_init * (1.0 - progress) + amp_reg_final * progress
            if hasattr(model, "correction_log_amp"):
                reg_target = model.correction_log_amp(samples)
            else:
                reg_target = log_abs_psi
            amp_reg = amp_reg_weight * (reg_target ** 2).mean()
            loss = loss + amp_reg

            optimizer.zero_grad()
            add_profile_time(profile_stats, 'loss', t_profile)

            history.append({'step': global_step, 'phase': phase, 'U': U_current, 'energy': e_mean})
            stable_score = ema_e if ema_e is not None else e_mean

            phase_history.append(e_mean)
            rhat_ok = math.isnan(rhat) or rhat <= 1.8
            good_for_best = (
                sampler.accept_rate >= max(min_accept_update, 0.02)
                and rhat_ok
                and e_std <= max_eloc_std
            )
            if good_for_best and stable_score < phase_best_e:
                phase_best_e = stable_score
                phase_best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if good_for_best and stable_score < global_best_e:
                global_best_e = stable_score
                global_best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if is_final_phase and good_for_best and stable_score < final_best_e:
                final_best_e = stable_score
                final_best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

            t_profile = time.perf_counter()
            loss.backward()

            has_nan_grad = False
            for p in model.parameters():
                if p.grad is not None and (torch.isnan(p.grad).any() or torch.isinf(p.grad).any()):
                    has_nan_grad = True
                    break

            if has_nan_grad:
                nan_count += 1
                model.load_state_dict(phase_best_state)
                sampler.reset_chains(init_mode_for_u(U_current, ansatz))
                t_reset = time.perf_counter()
                sampler.thermalize(model, n_steps=max(20, thermalize_steps // 3))
                add_profile_time(profile_stats, 'reset_thermalize', t_reset)
                continue

            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            add_profile_time(profile_stats, 'backward', t_profile)
            t_profile = time.perf_counter()
            optimizer.step()
            scheduler.step()
            add_profile_time(profile_stats, 'optimizer', t_profile)
            if profile_stats is not None:
                profile_stats['updates'] += 1

            if sampler.accept_rate < 0.15:
                n_between = min(n_between + 3, 50)
            elif sampler.accept_rate > 0.5 and n_between > 5:
                n_between = max(n_between - 1, 5)

            if e_std / max(abs(e_mean), 1.0) > 2.0:
                n_samples = min(n_samples * 2, n_samples_max)
            elif e_std / max(abs(e_mean), 1.0) < 0.3 and n_samples > 128:
                n_samples = max(n_samples // 2, 128)

            if step % log_every == 0:
                elapsed = time.time() - t0
                rhat_str = f"{rhat:.3f}" if not math.isnan(rhat) else "  N/A"
                ess_str = f"{ess:.0f}" if not math.isnan(ess) else " N/A"
                prior_vals = scalar_prior_values(model, effective=True)
                prior_str = ""
                if prior_vals is not None:
                    af = af_order_value(model)
                    af_str = f" | af={af:.3f}" if af is not None else ""
                    prior_str = f" | g={prior_vals[0]:.3f} | j={prior_vals[1]:.3f}{af_str}"
                print(f"Step {global_step:5d} | E={ema_e:10.4f} | E/site={ema_e/n_sites:8.4f} | "
                      f"phase_best={phase_best_e:10.4f} | acc={sampler.accept_rate:.3f} | "
                      f"std={e_std:7.2f} | min={e_min:8.2f} | max={e_max:8.2f} | "
                      f"dbl={doublon_mean:4.2f} | "
                      f"R_hat={rhat_str} | ESS={ess_str} | "
                      f"ns={n_samples} | nb={n_between} | "
                      f"sx={sampler.spin_exchange_prob:.2f} | gx={sampler.global_exchange_prob:.2f} | "
                      f"gnorm={gn:.3f}{prior_str} | t={elapsed:.0f}s")

        phase_summaries.append({
            'phase': phase,
            'U': U_current,
            'best_energy': phase_best_e,
            'last_energy': phase_history[-1] if phase_history else None,
        })
        model.load_state_dict(phase_best_state)

    if final_best_state is not None:
        model.load_state_dict(final_best_state)
    else:
        model.load_state_dict(global_best_state)
        final_best_e = global_best_e

    eval_stats = None
    if eval_samples > 0:
        t_profile = time.perf_counter()
        eval_stats = evaluate_energy(
            model, nx, ny, U_target, t, n_electrons, n_up, n_down,
            ansatz, eval_samples, max(thermalize_steps, 100),
            spin_exchange_prob, global_exchange_prob,
        )
        add_profile_time(profile_stats, 'final_eval', t_profile)

    total_t = time.time() - t0
    print(f"\n  Result: Final-U Best E={final_best_e:.6f} | E/site={final_best_e/n_sites:.6f} | "
          f"Time={total_t:.0f}s | NaN={nan_count} | Skip={skip_count}")
    if eval_stats is not None:
        rhat_str = f"{eval_stats['rhat']:.3f}" if not math.isnan(eval_stats['rhat']) else "N/A"
        ess_str = f"{eval_stats['ess']:.0f}" if not math.isnan(eval_stats['ess']) else "N/A"
        print(
            f"  Final eval: E={eval_stats['energy']:.6f} | "
            f"E/site={eval_stats['energy']/n_sites:.6f} | "
            f"std={eval_stats['std']:.2f} | acc={eval_stats['accept_rate']:.3f} | "
            f"dbl={eval_stats['doublon']:.2f} | R_hat={rhat_str} | ESS={ess_str}"
        )
    if profile_stats is not None:
        timed_keys = [
            'phase_thermalize', 'sample', 'eloc', 'loss', 'backward',
            'optimizer', 'reset_thermalize', 'final_eval'
        ]
        timed_total = sum(profile_stats[k] for k in timed_keys)
        print("  Profile:")
        for key in timed_keys:
            pct = 100.0 * profile_stats[key] / max(timed_total, 1e-12)
            print(f"    {key:18s}: {profile_stats[key]:8.2f}s ({pct:5.1f}%)")
        print(
            f"    updates={profile_stats['updates']} | "
            f"profile_skips={profile_stats['skips']}"
        )
    return {
        'tag': tag,
        'best_energy': final_best_e,
        'eval_energy': eval_stats['energy'] if eval_stats is not None else None,
        'eval_stats': eval_stats,
        'prior_scan': prior_scan_stats,
        'global_best_energy': global_best_e,
        'phase_summaries': phase_summaries,
        'params': n_params,
        'history': history,
        'time': total_t,
        'profile': profile_stats,
        'nan_count': nan_count,
        'skip_count': skip_count,
    }


def main():
    parser = argparse.ArgumentParser(description="Run 4x4 Hubbard Dense vs NSA VMC.")
    parser.add_argument("--steps", type=int, default=1200,
                        help="Total VMC steps per model. Use 2000+ for longer runs.")
    parser.add_argument("--quick", action="store_true",
                        help="Short smoke/debug run: 280 steps per model.")
    parser.add_argument("--lr", type=float, default=2e-5,
                        help="Learning rate for Adam.")
    parser.add_argument("--prior-lr", type=float, default=5e-4,
                        help="Learning rate for scalar Gutzwiller/Jastrow priors.")
    parser.add_argument("--max-log-amp", type=float, default=2.0,
                        help="Per-token log-amplitude clamp.")
    parser.add_argument("--ansatz", choices=["slater", "hubbard", "direct"], default="slater",
                        help="Wavefunction ansatz for 4x4 VMC.")
    parser.add_argument("--sign-rule", choices=["learned", "learned_phase", "marshall", "marshall_learned"],
                        default="learned", help="Sign rule for DirectNet ansatz.")
    parser.add_argument("--amp-reg-init", type=float, default=1e-3,
                        help="Initial amplitude regularization weight.")
    parser.add_argument("--amp-reg-final", type=float, default=1e-4,
                        help="Final amplitude regularization weight.")
    parser.add_argument("--u-schedule", default="0,0.5,1,1.5,2,3,4",
                        help="Comma-separated U schedule.")
    parser.add_argument("--phase-weights", default=None,
                        help="Comma-separated relative step weights per U phase.")
    parser.add_argument("--max-samples", type=int, default=512,
                        help="Maximum samples per VMC step.")
    parser.add_argument("--eval-samples", type=int, default=1024,
                        help="Independent final-U samples for reporting. Use 0 to disable.")
    parser.add_argument("--thermalize", type=int, default=150,
                        help="Thermalization steps at startup and each U transition.")
    parser.add_argument("--log-every", type=int, default=100,
                        help="Print one progress line every this many optimizer steps.")
    parser.add_argument("--min-accept-update", type=float, default=0.01,
                        help="Skip optimizer updates when MCMC acceptance is below this.")
    parser.add_argument("--energy-floor-per-site", type=float, default=-1.60,
                        help="Reject batches with energy/site below this conservative floor.")
    parser.add_argument("--max-eloc-std", type=float, default=80.0,
                        help="Reject batches with local-energy std above this value.")
    parser.add_argument("--spin-exchange-prob", type=float, default=None,
                        help="Fixed probability of spin exchange moves. Omit for automatic U-dependent schedule.")
    parser.add_argument("--global-exchange-prob", type=float, default=None,
                        help="Fixed probability of global same-spin exchange moves. Omit for ansatz-dependent automatic schedule.")
    parser.add_argument("--no-prior-scan", action="store_true",
                        help="Disable Slater scalar-prior scan before training.")
    parser.add_argument("--prior-scan-af-orders", default="0.0,0.2,0.4,0.6",
                        help="Comma-separated antiferromagnetic mean-field strengths for the Slater prior scan.")
    parser.add_argument("--prior-scan-penalties", default="0.4,0.6,0.8",
                        help="Comma-separated Gutzwiller penalties for the Slater prior scan.")
    parser.add_argument("--prior-scan-jastrows", default="0.0",
                        help="Comma-separated spin-Jastrow weights for the Slater prior scan.")
    parser.add_argument("--prior-scan-samples", type=int, default=256,
                        help="Samples per candidate in the Slater prior scan.")
    parser.add_argument("--prior-scan-thermalize", type=int, default=200,
                        help="Thermalization steps per candidate in the Slater prior scan.")
    parser.add_argument("--profile", action="store_true",
                        help="Print and save timing breakdown for the 4x4 training loop.")
    parser.add_argument("--dense-only", action="store_true",
                        help="Run only the Dense baseline.")
    parser.add_argument("--nsa-only", action="store_true",
                        help="Run only the NSA model.")
    args = parser.parse_args()

    n_steps = 280 if args.quick else args.steps
    u_schedule = parse_float_list(args.u_schedule)
    phase_weights = parse_float_list(args.phase_weights) if args.phase_weights else None
    prior_scan_af_orders = parse_float_list(args.prior_scan_af_orders)
    prior_scan_penalties = parse_float_list(args.prior_scan_penalties)
    prior_scan_jastrows = parse_float_list(args.prior_scan_jastrows)

    out_dir = PROJECT_DIR / "results_4x4"
    os.makedirs(out_dir, exist_ok=True)

    results = {}

    print("=" * 60)
    print("  4x4 Hubbard Model: Dense vs NSA Sparse Attention")
    print("  U/t = 4.0, Half-filling, n_electrons = 16")
    print("  Improvements: MetropolisExchange + Stats + Dynamic + Progressive")
    print(f"  n_steps = {n_steps} | lr = {args.lr}")
    print(f"  U_schedule = {u_schedule}")
    print("=" * 60)

    if not args.nsa_only:
        results['dense'] = run_4x4_experiment(
            "Dense Attention (Baseline)",
            use_nsa=False,
            n_steps=n_steps,
            lr=args.lr,
            prior_lr=args.prior_lr,
            seed=42,
            U_schedule=u_schedule,
            phase_weights=phase_weights,
            amp_reg_init=args.amp_reg_init,
            amp_reg_final=args.amp_reg_final,
            n_samples_max=args.max_samples,
            thermalize_steps=args.thermalize,
            min_accept_update=args.min_accept_update,
            energy_floor_per_site=args.energy_floor_per_site,
            max_eloc_std=args.max_eloc_std,
            spin_exchange_prob=args.spin_exchange_prob,
            global_exchange_prob=args.global_exchange_prob,
            eval_samples=args.eval_samples,
            prior_scan=not args.no_prior_scan,
            prior_scan_af_orders=prior_scan_af_orders,
            prior_scan_penalties=prior_scan_penalties,
            prior_scan_jastrows=prior_scan_jastrows,
            prior_scan_samples=args.prior_scan_samples,
            prior_scan_thermalize=args.prior_scan_thermalize,
            max_log_amp=args.max_log_amp,
            log_every=args.log_every,
            ansatz=args.ansatz,
            sign_rule=args.sign_rule,
            profile=args.profile,
        )

    if not args.dense_only:
        results['nsa'] = run_4x4_experiment(
            "NSA Sparse Attention (SWA+CSA+HCA)",
            use_nsa=True,
            nsa_config={
                'window_size': 4,
                'compress_block_size': 8,
                'selection_block_size': 8,
                'num_selected_blocks': 2,
            },
            n_steps=n_steps,
            lr=args.lr,
            prior_lr=args.prior_lr,
            seed=42,
            U_schedule=u_schedule,
            phase_weights=phase_weights,
            amp_reg_init=args.amp_reg_init,
            amp_reg_final=args.amp_reg_final,
            n_samples_max=args.max_samples,
            thermalize_steps=args.thermalize,
            min_accept_update=args.min_accept_update,
            energy_floor_per_site=args.energy_floor_per_site,
            max_eloc_std=args.max_eloc_std,
            spin_exchange_prob=args.spin_exchange_prob,
            global_exchange_prob=args.global_exchange_prob,
            eval_samples=args.eval_samples,
            prior_scan=not args.no_prior_scan,
            prior_scan_af_orders=prior_scan_af_orders,
            prior_scan_penalties=prior_scan_penalties,
            prior_scan_jastrows=prior_scan_jastrows,
            prior_scan_samples=args.prior_scan_samples,
            prior_scan_thermalize=args.prior_scan_thermalize,
            max_log_amp=args.max_log_amp,
            log_every=args.log_every,
            ansatz=args.ansatz,
            sign_rule=args.sign_rule,
            profile=args.profile,
        )

    print(f"\n{'='*60}")
    print("  COMPARISON SUMMARY (4x4 Hubbard, U/t=4)")
    print(f"{'='*60}")
    for tag, r in results.items():
        e = r['eval_energy'] if r.get('eval_energy') is not None else r['best_energy']
        print(f"  {r['tag']:45s}: eval E={e:10.4f}, E/site={e/16:8.4f}, "
              f"train_best={r['best_energy']:10.4f}, "
              f"global_best={r['global_best_energy']:10.4f}, "
              f"params={r['params']:,}, NaN={r['nan_count']}, Skip={r['skip_count']}")

    with open(out_dir / '4x4_comparison.json', 'w') as f:
        json.dump({k: {kk: vv for kk, vv in v.items() if kk != 'history'}
                   for k, v in results.items()}, f, indent=2)

    print(f"\nResults saved to {out_dir / '4x4_comparison.json'}")


if __name__ == "__main__":
    from nsanqs.legacy_guard import require_legacy_opt_in

    require_legacy_opt_in("experiments/experiment_4x4.py")
    main()

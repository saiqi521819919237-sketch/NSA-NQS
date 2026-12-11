import json
import time
import sys
from pathlib import Path

import torch

PROJECT_DIR = Path(__file__).resolve().parents[1]
PACKAGE_PARENT = PROJECT_DIR.parent
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from nsanqs.config import Config, NSAConfig
from nsanqs.model import DirectNet
from nsanqs.train import train_exact, train_vmc
from nsanqs.verify import verify_model


def run_comparison(nx=2, ny=2, U=4.0, t=1.0, n_steps=1000, verbose=True):
    results = {}

    cfg_dense = Config(
        nx=nx, ny=ny, U=U, t=t,
        d_model=128, n_head=4, n_layer=4, d_ffn=256, dim_head=32,
        max_log_amp=10.0, sign_rule="learned",
        use_nsa=False,
        batch_size=512, n_steps=n_steps, learning_rate=5e-4,
        grad_clip=1.0, log_every=n_steps // 10, seed=42,
    )

    if verbose:
        print("=" * 60)
        print("Experiment 1: Dense Attention Baseline")
        print("=" * 60)

    model_dense, hist_dense, E_dense = train_exact(cfg_dense, use_direct=True)
    results['dense'] = {
        'energy': E_dense,
        'history': hist_dense,
        'config': str(cfg_dense),
    }
    verify_model(model_dense, cfg_dense)

    nsa_configs = [
        # For the 2x2 exact check, keep the selected branch global. Very small
        # lattices are a correctness test, not the place to stress sparsity.
        ("NSA-Global", NSAConfig(sliding_window_size=4, compress_block_size=4,
                                 selection_block_size=4, num_selected_blocks=4)),
    ]

    for name, nsa_cfg in nsa_configs:
        if verbose:
            print()
            print("=" * 60)
            print(f"Experiment: {name}")
            print("=" * 60)

        cfg_nsa = Config(
            nx=nx, ny=ny, U=U, t=t,
            d_model=128, n_head=4, n_layer=4, d_ffn=256, dim_head=32,
            max_log_amp=10.0, sign_rule="learned",
            use_nsa=True, nsa=nsa_cfg,
            batch_size=512, n_steps=n_steps, learning_rate=5e-4,
            grad_clip=1.0, log_every=n_steps // 10, seed=42,
        )

        model_nsa, hist_nsa, E_nsa = train_exact(cfg_nsa, use_direct=True)
        results[name] = {
            'energy': E_nsa,
            'history': hist_nsa,
            'config': str(cfg_nsa),
        }
        verify_model(model_nsa, cfg_nsa)

    if verbose:
        print()
        print("=" * 60)
        print("Summary")
        print("=" * 60)
        for name, res in results.items():
            print(f"  {name}: E = {res['energy']:.6f}")

    return results


if __name__ == "__main__":
    from nsanqs.legacy_guard import require_legacy_opt_in

    require_legacy_opt_in("experiments/run_experiments.py")
    results = run_comparison(nx=2, ny=2, U=4.0, t=1.0, n_steps=1000)

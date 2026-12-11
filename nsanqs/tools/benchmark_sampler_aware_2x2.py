from __future__ import annotations

import argparse
from dataclasses import asdict
import json

import torch

from nsanqs.sampler_aware.config import HamiltonianConfig, ModelConfig
from nsanqs.sampler_aware.exact_diagonalization import (
    exact_ground_state_summary, model_variational_summary, solve_sector_exact,
)
from nsanqs.sampler_aware.model import SamplerAwareNSANQS


def parse_args():
    parser = argparse.ArgumentParser(
        description="Exact 2x2 benchmark for the sampler-aware Hamiltonian"
    )
    parser.add_argument("--U", type=float, default=4.0)
    parser.add_argument("--t", type=float, default=1.0)
    parser.add_argument("--t-prime", type=float, default=0.0)
    parser.add_argument("--open-boundary", action="store_true")
    parser.add_argument("--twist-x", type=float, default=0.0)
    parser.add_argument("--twist-y", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=20260717)
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    cfg = HamiltonianConfig(
        lx=2,
        ly=2,
        U=args.U,
        t=args.t,
        t_prime=args.t_prime,
        periodic=not args.open_boundary,
        twist_x=args.twist_x,
        twist_y=args.twist_y,
    )
    solution = solve_sector_exact(cfg)
    model = SamplerAwareNSANQS(
        cfg,
        ModelConfig(
            embed_dim=16,
            num_heads=4,
            nsa_layers=1,
            rank=2,
            reference_seed=args.seed,
        ),
    )
    report = {
        "hamiltonian": asdict(cfg),
        "basis_convention": "four-state sites; fixed N_up/N_down; H[current,new] local-energy convention",
        "small_periodic_bond_convention": "distinct +/- lattice bonds are summed when they share an endpoint",
        "exact": exact_ground_state_summary(cfg, solution),
        "initialized_model": model_variational_summary(model, solution),
    }
    encoded = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    print(encoded)
    if args.output is not None:
        from pathlib import Path

        Path(args.output).write_text(encoded + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

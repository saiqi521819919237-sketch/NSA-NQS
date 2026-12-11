from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

from nsanqs.sampler_aware.json_utils import strict_json_dumps, write_strict_json

def parse_args():
    parser = argparse.ArgumentParser(
        description="Run independent sampler-aware training seeds sequentially"
    )
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--output-root", default="results_sampler_aware_multiseed")
    parser.add_argument("--allow-unqualified-runs", action="store_true")
    parser.add_argument("training_args", nargs=argparse.REMAINDER)
    return parser.parse_args()


def main():
    args = parse_args()
    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    if len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError("training seeds must be a nonempty unique list")
    training_args = list(args.training_args)
    if training_args and training_args[0] == "--":
        training_args = training_args[1:]
    forbidden = {"--seed", "--reference-seed", "--output-dir", "--resume", "--smoke"}
    collision = forbidden.intersection(training_args)
    if collision:
        raise ValueError(f"multi-seed runner owns these options: {sorted(collision)}")
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    run_paths = []
    for seed in seeds:
        output_dir = output_root / f"seed_{seed}"
        command = [
            sys.executable,
            "-m",
            "nsanqs.train_sampler_aware",
            *training_args,
            "--seed",
            str(seed),
            "--reference-seed",
            str(seed),
            "--output-dir",
            str(output_dir),
        ]
        subprocess.run(command, check=True)
        run_paths.append((seed, output_dir))

    # Import numerical runtimes only after all child training processes have
    # exited. Forking a process that already initialized OpenMP can fail on
    # restricted HPC/shared-memory environments.
    import numpy as np
    import torch

    from nsanqs.sampler_aware.exact_diagonalization import (
        model_variational_summary, sector_dimension, solve_sector_exact,
    )
    from nsanqs.sampler_aware.frozen_evaluation import load_frozen_model

    runs = []
    for seed, output_dir in run_paths:
        checkpoint_path = output_dir / "checkpoint.pt"
        model, manifest, checkpoint = load_frozen_model(
            str(checkpoint_path),
            torch.device("cpu"),
            require_optimization_qualified=not args.allow_unqualified_runs,
        )
        last = checkpoint["history"][-1]
        exact_variational = None
        if model.hcfg.n_sites <= 4 and sector_dimension(model.hcfg) <= 4096:
            exact_variational = model_variational_summary(
                model, solve_sector_exact(model.hcfg)
            )
        runs.append({
            "seed": seed,
            "reference_seed": manifest["model"]["reference_seed"],
            "output_dir": str(output_dir.resolve()),
            "completed_steps": checkpoint["completed_steps"],
            "run_status": checkpoint.get("run_status"),
            "final_stage": last["stage"],
            "final_sample_energy": last["energy"],
            "final_sample_energy_per_site": last["energy_per_site"],
            "optimizer_stability_saturated": last["optimizer_stability"][
                "optimizer_stability_saturated"
            ],
            "exact_sector_variational": exact_variational,
        })
    sample_energies = np.asarray(
        [run["final_sample_energy"] for run in runs], dtype=np.float64
    )
    exact_energies = [
        run["exact_sector_variational"]["energy"]
        for run in runs if run["exact_sector_variational"] is not None
    ]
    payload = {
        "training_seeds": seeds,
        "independent_training_runs": runs,
        "final_sample_energy_mean": float(sample_energies.mean()),
        "final_sample_energy_between_seed_standard_error": (
            float(sample_energies.std(ddof=1) / math.sqrt(len(sample_energies)))
            if len(sample_energies) >= 2 else None
        ),
        "exact_sector_variational_energy_mean": (
            float(np.mean(exact_energies)) if exact_energies else None
        ),
        "exact_sector_variational_between_seed_standard_error": (
            float(np.std(exact_energies, ddof=1) / math.sqrt(len(exact_energies)))
            if len(exact_energies) >= 2 else None
        ),
        "note": "training-seed spread is not a substitute for frozen-chain MC error",
    }
    encoded = strict_json_dumps(payload, indent=2)
    write_strict_json(output_root / "multiseed_manifest.json", payload)
    print(encoded)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
from statistics import median
import time

import torch

from nsanqs.sampler_aware.config import HamiltonianConfig, ModelConfig, SamplerConfig
from nsanqs.sampler_aware.model import SamplerAwareNSANQS
from nsanqs.sampler_aware.sampler import DelayedAcceptanceSampler


def parse_args():
    parser = argparse.ArgumentParser(
        description="Oracle-equivalent sampler cache/dedup performance benchmark"
    )
    parser.add_argument("--lx", type=int, default=4)
    parser.add_argument("--ly", type=int, default=4)
    parser.add_argument("--chains", type=int, default=16)
    parser.add_argument("--sweeps", type=int, default=12)
    parser.add_argument("--proposals-per-sweep", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--cache-size", type=int, default=256)
    parser.add_argument("--include-runs", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    requested_device = (
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    if requested_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    device = torch.device(requested_device)
    hcfg = HamiltonianConfig(lx=args.lx, ly=args.ly, U=4.0)
    mcfg = ModelConfig(embed_dim=16, num_heads=4, nsa_layers=1, rank=4)
    torch.manual_seed(20260717)
    template = SamplerAwareNSANQS(hcfg, mcfg).to(device)
    template_state = template.state_dict()

    def one_run(cache_enabled: bool, dedup_enabled: bool, repetition: int):
        model = SamplerAwareNSANQS(hcfg, mcfg).to(device)
        model.load_state_dict(template_state)
        sampler = DelayedAcceptanceSampler(
            model,
            SamplerConfig(
                num_chains=args.chains,
                warmup_sweeps=0,
                proposals_per_sweep=args.proposals_per_sweep,
                seed=700 + repetition,
                adaptive_sampling=False,
                connected_move_cache_size=args.cache_size if cache_enabled else 0,
                deduplicate_proposals=dedup_enabled,
            ),
            device,
        )
        sampler.sweep(proposals_per_sweep=args.proposals_per_sweep)
        sampler.stats.reset()
        sampler.move_cache.reset_diagnostics()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        for _ in range(args.sweeps):
            sampler.sweep(proposals_per_sweep=args.proposals_per_sweep)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        configs = sampler.current_configs().cpu()
        return {
            "elapsed_seconds": elapsed,
            "proposals_per_second": sampler.stats.proposals / elapsed,
            "configs": configs,
            "sampler": sampler.stats.as_dict(),
            "cache": sampler.move_cache.diagnostics(),
        }

    variants = {
        "baseline": (False, False),
        "cache_only": (True, False),
        "dedup_only": (False, True),
        "cache_and_dedup": (True, True),
    }
    runs = {name: [] for name in variants}
    exact_matches = {name: True for name in variants if name != "baseline"}
    for repetition in range(args.repeats):
        repetition_results = {
            name: one_run(cache_enabled, dedup_enabled, repetition)
            for name, (cache_enabled, dedup_enabled) in variants.items()
        }
        baseline_configs = repetition_results["baseline"]["configs"]
        for name, result in repetition_results.items():
            if name != "baseline":
                exact_matches[name] = exact_matches[name] and torch.equal(
                    baseline_configs, result["configs"]
                )
            result.pop("configs")
            runs[name].append(result)
    median_speeds = {
        name: median(run["proposals_per_second"] for run in variant_runs)
        for name, variant_runs in runs.items()
    }
    baseline_speed = median_speeds["baseline"]
    speedups = {
        name: speed / baseline_speed for name, speed in median_speeds.items()
    }
    dedup_marginal_speedup = (
        median_speeds["cache_and_dedup"] / median_speeds["cache_only"]
    )
    median_diagnostics = {
        name: {
            "cache_hit_rate": median(
                run["cache"]["connected_move_cache_hit_rate"]
                for run in variant_runs
            ),
            "cache_stored_moves": median(
                run["cache"]["connected_move_cache_stored_moves"]
                for run in variant_runs
            ),
            "local_candidate_unique_fraction": median(
                run["sampler"]["local_candidate_unique_fraction"]
                for run in variant_runs
            ),
            "full_candidate_unique_fraction": median(
                run["sampler"]["full_candidate_unique_fraction"]
                for run in variant_runs
            ),
        }
        for name, variant_runs in runs.items()
    }
    payload = {
        "system": {
            "lx": args.lx,
            "ly": args.ly,
            "chains": args.chains,
            "cache_size": args.cache_size,
            "device": str(device),
        },
        "sweeps": args.sweeps,
        "proposals_per_sweep": args.proposals_per_sweep,
        "repeats": args.repeats,
        "median_proposals_per_second": median_speeds,
        "speedup_over_baseline": speedups,
        "dedup_marginal_speedup_over_cache_only": dedup_marginal_speedup,
        "final_chain_configs_exactly_match": exact_matches,
        "median_diagnostics": median_diagnostics,
        "cache_default_justified": (
            exact_matches["cache_only"] and speedups["cache_only"] > 1.0
        ),
        "dedup_default_justified_on_this_workload": (
            exact_matches["cache_and_dedup"] and dedup_marginal_speedup >= 0.98
        ),
        "smw_status": (
            "not_enabled: backflow affected-row cache/inverse oracle coverage is incomplete"
        ),
    }
    if args.include_runs:
        payload["runs"] = runs
    print(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

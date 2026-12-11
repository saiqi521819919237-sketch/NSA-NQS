"""Fail-closed short benchmark for synchronous chain-sharded VMC training.

This is deliberately *not* the production stagewise driver.  It exercises the
physically critical multi-GPU path on a fixed Stage:

* one replicated wavefunction;
* disjoint persistent chains and RNG streams per rank;
* a global-energy-centered VMC force;
* explicit gradient summation and one global normalization;
* identical optimizer updates on every rank.

The tool writes no checkpoint and grants no optimization/production
qualification.  Its purpose is to reject an incorrect or unhelpful multi-GPU
design before that design is allowed into the formal trainer.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch

from nsanqs.release import release_contract
from nsanqs.sampler_aware.config import (
    HamiltonianConfig,
    ModelConfig,
    SamplerConfig,
    TrainingConfig,
)
from nsanqs.sampler_aware.distributed import (
    DistributedContext,
    any_rank_failed,
    assert_module_state_consistent,
    broadcast_module_state,
    derive_rank_seed,
    distributed_vmc_local_sum_loss,
    global_complex_mean,
    synchronize_gradients,
)
from nsanqs.sampler_aware.local_energy import ControlVariateLocalEnergy
from nsanqs.sampler_aware.model import SamplerAwareNSANQS
from nsanqs.sampler_aware.physics import random_sector_configs
from nsanqs.sampler_aware.sampler import DelayedAcceptanceSampler
from nsanqs.source_hash import source_tree_hash
from nsanqs.train_sampler_aware import set_learning_rates, set_stage


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Short multi-GPU NSA-NQS training benchmark; not a formal run"
    )
    parser.add_argument("--lx", type=int, default=2)
    parser.add_argument("--ly", type=int, default=2)
    parser.add_argument("--U", type=float, default=4.0)
    parser.add_argument("--t", type=float, default=1.0)
    parser.add_argument("--t-prime", type=float, default=0.0)
    parser.add_argument("--n-up", type=int)
    parser.add_argument("--n-down", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--global-chains", type=int, default=8)
    parser.add_argument("--global-batch-size", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--stage", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--embed-dim", type=int, default=16)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--nsa-layers", type=int, default=1)
    parser.add_argument("--rank", type=int, default=2)
    parser.add_argument("--selected-blocks", type=int, default=1)
    parser.add_argument("--residual-samples", type=int, default=4)
    parser.add_argument("--exact-local-energy", action="store_true")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--threads-per-rank", type=int, default=2)
    parser.add_argument("--distributed-timeout-seconds", type=int, default=1800)
    parser.add_argument("--output-json")
    parser.add_argument(
        "--local-rank",
        "--local_rank",
        dest="launcher_local_rank",
        type=int,
        default=None,
        help=argparse.SUPPRESS,
    )
    return parser.parse_args()


def _reduce_sum_(value: torch.Tensor, context: DistributedContext) -> None:
    if not context.enabled:
        return
    import torch.distributed as torch_dist

    payload = torch.view_as_real(value) if torch.is_complex(value) else value
    torch_dist.all_reduce(payload, op=torch_dist.ReduceOp.SUM)


def _reduce_max_(value: torch.Tensor, context: DistributedContext) -> None:
    if not context.enabled:
        return
    import torch.distributed as torch_dist

    torch_dist.all_reduce(value, op=torch_dist.ReduceOp.MAX)


def _global_scalar_sum(
    value: float,
    context: DistributedContext,
    *,
    dtype: torch.dtype = torch.float64,
) -> float:
    tensor = torch.tensor(value, dtype=dtype, device=context.device)
    _reduce_sum_(tensor, context)
    return float(tensor)


def _global_scalar_max(
    value: float,
    context: DistributedContext,
) -> float:
    tensor = torch.tensor(value, dtype=torch.float64, device=context.device)
    _reduce_max_(tensor, context)
    return float(tensor)


def _global_energy_variance(
    local_energy: torch.Tensor,
    mean: torch.Tensor,
    context: DistributedContext,
) -> float:
    squared = torch.sum(torch.abs(local_energy.detach() - mean) ** 2).double()
    count = torch.tensor(
        local_energy.numel(), dtype=torch.int64, device=local_energy.device
    )
    _reduce_sum_(squared, context)
    _reduce_sum_(count, context)
    if int(count) <= 0:
        raise RuntimeError("global energy variance has no samples")
    return float(squared / int(count))


def _optimizer(model: SamplerAwareNSANQS, cfg: TrainingConfig):
    reference_params = [model.local.reference_up, model.local.reference_down]
    reference_ids = {id(parameter) for parameter in reference_params}
    local_params = [
        parameter
        for parameter in model.local.parameters()
        if id(parameter) not in reference_ids
    ]
    nsa_params = list(model.nsa.parameters()) + [model.v_up, model.v_down]
    return torch.optim.Adam(
        [
            {
                "name": "local",
                "params": local_params,
                "lr": cfg.learning_rate_local,
            },
            {
                "name": "nsa",
                "params": nsa_params,
                "lr": cfg.learning_rate_nsa,
            },
            {
                "name": "reference",
                "params": reference_params,
                "lr": cfg.learning_rate_reference,
            },
        ]
    )


def _strict_json_write(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _raise_if_rank_failed(
    local_error: Exception | None,
    context: DistributedContext,
    *,
    phase: str,
) -> None:
    """Synchronize caught rank-local failures before the next collective.

    This helper is used only at control-flow points reached by every live rank.
    It cannot recover a process that has exited, but it prevents an ordinary
    rank-local Python/CUDA exception from making peers enter a different
    collective and hanging until the job wall time.
    """

    if not any_rank_failed(local_error is not None, context):
        return
    message = (
        None
        if local_error is None
        else f"{type(local_error).__name__}: {local_error}"
    )
    messages = context.all_gather_object(message)
    raise RuntimeError(
        f"distributed phase {phase!r} failed on at least one rank: {messages}"
    )


def _run(args: argparse.Namespace, context: DistributedContext) -> dict[str, object]:
    if args.steps <= 0:
        raise ValueError("steps must be positive")
    if args.global_chains % context.world_size:
        raise ValueError("global chains must be divisible by world size")
    if args.global_batch_size % context.world_size:
        raise ValueError("global batch size must be divisible by world size")
    local_chains = args.global_chains // context.world_size
    local_batch = args.global_batch_size // context.world_size
    if local_chains <= 0 or local_batch <= 0:
        raise ValueError("every rank must receive at least one chain and sample")

    threads = max(1, int(args.threads_per_rank))
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(min(2, threads))

    # Model creation is intentionally rank-identical.  A broadcast immediately
    # afterwards is both a guarantee and a test of the rank/device mapping.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if context.device.type == "cuda":
        torch.cuda.manual_seed(args.seed)

    hcfg = HamiltonianConfig(
        lx=args.lx,
        ly=args.ly,
        t=args.t,
        t_prime=args.t_prime,
        U=args.U,
        n_up=args.n_up,
        n_down=args.n_down,
    )
    mcfg = ModelConfig(
        embed_dim=args.embed_dim,
        nsa_layers=args.nsa_layers,
        num_heads=args.heads,
        rank=args.rank,
        selected_blocks=args.selected_blocks,
        reference_seed=args.seed,
    )
    global_scfg = SamplerConfig(
        num_chains=args.global_chains,
        warmup_sweeps=args.warmup,
        seed=args.seed,
        adaptive_sampling=False,
        mixing_recovery_enabled=False,
        post_update_rethermalization_sweeps=1,
        max_post_update_rethermalization_sweeps=1,
    )
    local_sampler_seed = derive_rank_seed(
        args.seed, rank=context.rank, purpose="sampler"
    )
    local_scfg = SamplerConfig(
        **{
            **asdict(global_scfg),
            "num_chains": local_chains,
            "seed": local_sampler_seed,
        }
    )
    tcfg = TrainingConfig(
        steps=args.steps,
        max_steps=args.steps,
        stage3_min_steps=1,
        batch_size=args.global_batch_size,
        residual_samples=args.residual_samples,
        residual_samples_min=min(4, args.residual_samples),
        residual_samples_max=max(8, args.residual_samples),
        exact_local_energy=args.exact_local_energy,
        grad_clip=args.grad_clip,
    )

    model_error: Exception | None = None
    try:
        model = SamplerAwareNSANQS(hcfg, mcfg).to(context.device)
    except Exception as error:
        model_error = error
    _raise_if_rank_failed(model_error, context, phase="local_model_creation")
    model_broadcast = broadcast_module_state(model, context)

    calibration_error: Exception | None = None
    try:
        calibration_generator = torch.Generator(device="cpu").manual_seed(
            derive_rank_seed(
                args.seed, rank=0, purpose="shared_surrogate_calibration"
            )
        )
        calibration_cpu = random_sector_configs(
            max(32, args.global_chains),
            hcfg,
            torch.device("cpu"),
            calibration_generator,
        )
        calibration = calibration_cpu.to(context.device)
    except Exception as error:
        calibration_error = error
    _raise_if_rank_failed(
        calibration_error, context, phase="local_shared_calibration"
    )
    setup_error: Exception | None = None
    try:
        sampler = DelayedAcceptanceSampler(
            model,
            local_scfg,
            context.device,
            shared_calibration_configs=calibration,
        )
        estimator = ControlVariateLocalEnergy(
            model,
            residual_samples=args.residual_samples,
            exact=args.exact_local_energy,
            seed=derive_rank_seed(
                args.seed, rank=context.rank, purpose="local_energy"
            ),
            move_cache=sampler.move_cache,
            batch_candidates=True,
        )
        optimizer = _optimizer(model, tcfg)
        set_stage(model, args.stage)
        set_learning_rates(optimizer, tcfg, args.stage)
        sampler.warmup()
        # Rank streams must not silently duplicate their entire live population.
        local_initial = sampler.current_configs().detach().cpu()
    except Exception as error:
        setup_error = error
    _raise_if_rank_failed(setup_error, context, phase="local_setup_and_warmup")

    initial_populations = context.all_gather_object(local_initial)
    duplicate_rank_pairs: list[list[int]] = []
    for left in range(context.world_size):
        for right in range(left + 1, context.world_size):
            if torch.equal(initial_populations[left], initial_populations[right]):
                duplicate_rank_pairs.append([left, right])
    if duplicate_rank_pairs:
        raise RuntimeError(
            f"rank-local initial chain populations are duplicated: "
            f"{duplicate_rank_pairs}"
        )

    rows: list[dict[str, object]] = []
    measured_step_seconds = 0.0
    for step in range(args.steps):
        if context.device.type == "cuda":
            torch.cuda.synchronize(context.device)
        step_started = time.perf_counter()

        local_error: Exception | None = None
        try:
            sample_batch = sampler.collect_with_chain_ids(local_batch)
            configs = sample_batch.configs
            local_energy = estimator.estimate(configs).detach()
            if not bool(
                torch.all(
                    torch.isfinite(local_energy.real)
                    & torch.isfinite(local_energy.imag)
                )
            ):
                raise FloatingPointError("non-finite local energy")
            if len(configs) > 1:
                unique_configs, inverse = torch.unique(
                    configs, dim=0, sorted=True, return_inverse=True
                )
                log_psi = model.log_psi_full(unique_configs).index_select(
                    0, inverse
                )
            else:
                log_psi = model.log_psi_full(configs)
            if not bool(
                torch.all(
                    torch.isfinite(log_psi.real)
                    & torch.isfinite(log_psi.imag)
                )
            ):
                raise FloatingPointError("non-finite log wavefunction")
        except Exception as error:
            local_error = error
        _raise_if_rank_failed(
            local_error, context, phase=f"step_{step + 1}_local_forward"
        )

        # Every rank has completed and validated its local work before this
        # first per-step collective.
        global_energy_mean = global_complex_mean(local_energy, context)

        local_error = None
        try:
            local_loss_sum = distributed_vmc_local_sum_loss(
                local_energy,
                log_psi,
                context,
                global_energy_mean=global_energy_mean,
            )
            if not bool(torch.isfinite(local_loss_sum)):
                raise FloatingPointError("non-finite local VMC sum loss")
        except Exception as error:
            local_error = error
        _raise_if_rank_failed(
            local_error, context, phase=f"step_{step + 1}_local_loss"
        )

        optimizer.zero_grad(set_to_none=True)
        backward_error: Exception | None = None
        try:
            local_loss_sum.backward()
        except Exception as error:
            backward_error = error
        _raise_if_rank_failed(
            backward_error, context, phase=f"step_{step + 1}_local_backward"
        )

        gradient_sync = synchronize_gradients(
            model,
            local_sample_count=len(configs),
            context=context,
        )
        update_error: Exception | None = None
        try:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), tcfg.grad_clip
            )
            if not bool(torch.isfinite(grad_norm)):
                raise FloatingPointError("non-finite synchronized gradient")
            optimizer.step()
            model.increment_parameter_version()
            sampler.rebuild_after_parameter_update(calibration)
        except Exception as error:
            update_error = error
        _raise_if_rank_failed(
            update_error, context, phase=f"step_{step + 1}_local_update"
        )

        consistency = assert_module_state_consistent(
            model, context, atol=1e-7, rtol=1e-7
        )

        local_loss_value = local_loss_sum.detach().double()
        _reduce_sum_(local_loss_value, context)
        global_loss = float(
            local_loss_value / gradient_sync.global_sample_count
        )
        variance = _global_energy_variance(
            local_energy, global_energy_mean, context
        )
        if context.device.type == "cuda":
            torch.cuda.synchronize(context.device)
        local_step_seconds = time.perf_counter() - step_started
        step_seconds = _global_scalar_max(local_step_seconds, context)
        measured_step_seconds += step_seconds
        row = {
            "step": step + 1,
            "stage": args.stage,
            "parameter_version": model.parameter_version,
            "global_energy": float(global_energy_mean.real),
            "global_energy_imag": float(global_energy_mean.imag),
            "global_variance": variance,
            "global_vmc_surrogate": global_loss,
            "global_gradient_norm": float(grad_norm),
            "global_sample_count": gradient_sync.global_sample_count,
            "step_seconds_max_rank": step_seconds,
            "max_parameter_difference": consistency.max_abs_difference,
        }
        rows.append(row)
        if context.is_primary:
            print(json.dumps(row, sort_keys=True, allow_nan=False), flush=True)

    total_local_proposals = _global_scalar_sum(
        float(sampler.stats.proposals), context
    )
    total_local_full_evals = _global_scalar_sum(
        float(sampler.stats.full_nsa_evals), context
    )
    return {
        "status": "multigpu_benchmark_pass",
        "formal_training": False,
        "optimization_qualified": False,
        "production_qualified": False,
        "experimental_contract": {
            "synchronous_chain_sharding": True,
            "global_centered_vmc_gradient": True,
            "rank_partitioned_sampler_rng": True,
            "checkpoint_resume_supported": False,
            "stage_gate_supported": False,
            "qualification_supported": False,
        },
        "release": release_contract(),
        "source_sha256": source_tree_hash(),
        "distributed": {
            "world_size": context.world_size,
            "backend": context.backend,
            "device_type": context.device.type,
            "global_chains": args.global_chains,
            "local_chains": local_chains,
            "global_batch_size": args.global_batch_size,
            "local_batch_size": local_batch,
            "seed_scheme": "NSA-NQS-DISTRIBUTED-SEED-v1",
            "model_broadcast": asdict(model_broadcast),
        },
        "physics": asdict(hcfg),
        "model": asdict(mcfg),
        "stage": args.stage,
        "steps": args.steps,
        "mean_step_seconds_max_rank": measured_step_seconds / args.steps,
        "global_samples_per_second": (
            args.global_batch_size * args.steps / measured_step_seconds
        ),
        "global_sampler_proposals": int(total_local_proposals),
        "global_full_nsa_evals": int(total_local_full_evals),
        "rows": rows,
    }


def main() -> None:
    args = parse_args()
    context = DistributedContext.from_torchrun_env(
        timeout_seconds=args.distributed_timeout_seconds
    )
    try:
        launcher_error: Exception | None = None
        if (
            args.launcher_local_rank is not None
            and args.launcher_local_rank != context.local_rank
        ):
            launcher_error = ValueError(
                "torchrun local-rank argument does not match LOCAL_RANK: "
                f"argument={args.launcher_local_rank}, "
                f"environment={context.local_rank}"
            )
        _raise_if_rank_failed(
            launcher_error, context, phase="launcher_identity"
        )
        report = _run(args, context)
        report_error: Exception | None = None
        if context.is_primary:
            try:
                if args.output_json is not None:
                    _strict_json_write(Path(args.output_json), report)
                print(
                    json.dumps(report, sort_keys=True, allow_nan=False),
                    flush=True,
                )
            except Exception as error:
                report_error = error
        _raise_if_rank_failed(
            report_error, context, phase="primary_report_write"
        )
        context.barrier()
    finally:
        context.destroy()


if __name__ == "__main__":
    main()

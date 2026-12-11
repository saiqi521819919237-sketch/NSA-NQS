"""Real two-rank training/checkpoint/resume equivalence verification.

This is a bounded integration oracle, not a production training entry point.
It combines the already verified global VMC gradient, live diagnostic control,
and rank-complete checkpoint protocols on an actual 2x2 Hubbard model.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import socket
import tempfile

import numpy as np
import torch
import torch.multiprocessing as mp

from nsanqs.release import RELEASE_ID
from nsanqs.sampler_aware.checkpointing import (
    decode_numpy_rng_state,
    encode_numpy_rng_state,
)
from nsanqs.sampler_aware.config import (
    HamiltonianConfig,
    ModelConfig,
    SamplerConfig,
)
from nsanqs.sampler_aware.distributed import (
    DistributedContext,
    assert_module_state_consistent,
    broadcast_module_state,
    derive_rank_seed,
    distributed_vmc_local_sum_loss,
    global_complex_mean,
    synchronize_gradients,
)
from nsanqs.sampler_aware.distributed_checkpoint import (
    load_rank_complete_checkpoint,
    portable_tree_sha256,
    save_rank_complete_checkpoint,
)
from nsanqs.sampler_aware.distributed_control import (
    run_global_diagnostic_control_step,
)
from nsanqs.sampler_aware.local_energy import ControlVariateLocalEnergy
from nsanqs.sampler_aware.model import SamplerAwareNSANQS
from nsanqs.sampler_aware.physics import random_sector_configs
from nsanqs.sampler_aware.sampler import DelayedAcceptanceSampler
from nsanqs.source_hash import source_tree_hash


GLOBAL_CHAINS = 8
LOCAL_CHAINS = 4
LOCAL_BATCH = 2


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as handle:
        handle.bind(("127.0.0.1", 0))
        return int(handle.getsockname()[1])


def _configs() -> tuple[
    HamiltonianConfig,
    ModelConfig,
    SamplerConfig,
]:
    return (
        HamiltonianConfig(
            lx=2,
            ly=2,
            U=4.0,
            n_up=2,
            n_down=2,
        ),
        ModelConfig(
            embed_dim=8,
            local_layers=1,
            nsa_layers=1,
            num_heads=2,
            num_kv_heads=1,
            ffn_dim=16,
            rank=2,
            selected_blocks=1,
            target_blocks_per_axis=2,
            max_block_side=2,
        ),
        SamplerConfig(
            num_chains=LOCAL_CHAINS,
            warmup_sweeps=0,
            proposals_per_sweep=1,
            seed=0,
            sweeps_between=1,
            max_sweeps_between=4,
            adaptive_sampling=True,
            mixing_recovery_enabled=False,
        ),
    )


def _shared_calibration(
    hcfg: HamiltonianConfig,
) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(
        derive_rank_seed(
            20260729,
            rank=0,
            purpose="training_roundtrip_shared_calibration",
        )
    )
    return random_sector_configs(
        32,
        hcfg,
        torch.device("cpu"),
        generator,
    )


def _build_components(
    rank: int,
    context: DistributedContext,
) -> tuple[
    SamplerAwareNSANQS,
    DelayedAcceptanceSampler,
    ControlVariateLocalEnergy,
    torch.optim.Optimizer,
    torch.Tensor,
]:
    hcfg, mcfg, scfg_template = _configs()
    torch.manual_seed(20260729)
    model = SamplerAwareNSANQS(hcfg, mcfg).to(context.device)
    broadcast_module_state(model, context)
    calibration = _shared_calibration(hcfg).to(context.device)
    scfg = SamplerConfig(
        **{
            **scfg_template.__dict__,
            "seed": derive_rank_seed(
                20260729,
                rank=rank,
                purpose="training_roundtrip_sampler",
            ),
        }
    )
    sampler = DelayedAcceptanceSampler(
        model,
        scfg,
        context.device,
        shared_calibration_configs=calibration,
    )
    estimator = ControlVariateLocalEnergy(
        model,
        residual_samples=4,
        exact=True,
        seed=derive_rank_seed(
            20260729,
            rank=rank,
            purpose="training_roundtrip_local_energy",
        ),
        audit_full_probability=0.0,
        move_cache=sampler.move_cache,
        batch_candidates=True,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1.0e-4)
    return model, sampler, estimator, optimizer, calibration


def _training_step(
    *,
    model: SamplerAwareNSANQS,
    sampler: DelayedAcceptanceSampler,
    estimator: ControlVariateLocalEnergy,
    optimizer: torch.optim.Optimizer,
    calibration: torch.Tensor,
    context: DistributedContext,
) -> dict[str, object]:
    sample_batch = sampler.collect_with_chain_ids(LOCAL_BATCH)
    configs = sample_batch.configs
    local_energy = estimator.estimate(configs).detach()
    unique_configs, inverse = torch.unique(
        configs, dim=0, sorted=True, return_inverse=True
    )
    log_psi = model.log_psi_full(unique_configs).index_select(0, inverse)
    global_energy_mean = global_complex_mean(local_energy, context)
    local_loss_sum = distributed_vmc_local_sum_loss(
        local_energy,
        log_psi,
        context,
        global_energy_mean=global_energy_mean,
    )
    optimizer.zero_grad(set_to_none=True)
    local_loss_sum.backward()
    sync = synchronize_gradients(
        model,
        local_sample_count=len(configs),
        context=context,
    )
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    if not bool(torch.isfinite(grad_norm)):
        raise FloatingPointError("non-finite synchronized gradient")
    optimizer.step()
    model.increment_parameter_version()
    sampler.rebuild_after_parameter_update(calibration)
    consistency = assert_module_state_consistent(
        model, context, atol=0.0, rtol=0.0
    )
    return {
        "parameter_version": int(model.parameter_version),
        "global_energy_real": float(global_energy_mean.real),
        "global_energy_imag": float(global_energy_mean.imag),
        "global_sample_count": int(sync.global_sample_count),
        "model_max_abs_difference": float(
            consistency.max_abs_difference
        ),
    }


def _capture_shared_state(
    model: SamplerAwareNSANQS,
    optimizer: torch.optim.Optimizer,
    history: list[dict[str, object]],
    calibration: torch.Tensor,
) -> dict[str, object]:
    return {
        "model": model.state_dict(),
        "model_parameter_version": int(model.parameter_version),
        "optimizer": optimizer.state_dict(),
        "history": history,
        "fixed_calibration_configs": calibration.detach().cpu(),
    }


def _capture_rank_state(
    sampler: DelayedAcceptanceSampler,
    estimator: ControlVariateLocalEnergy,
) -> dict[str, object]:
    return {
        "sampler": sampler.state_dict(),
        "local_energy_estimator": estimator.state_dict(),
        "rng_state": {
            "python": random.getstate(),
            "numpy": encode_numpy_rng_state(np.random.get_state()),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": (
                torch.cuda.get_rng_state(sampler.device).cpu()
                if sampler.device.type == "cuda"
                else None
            ),
        },
    }


def _restore_components(
    *,
    rank: int,
    context: DistributedContext,
    shared_state: dict[str | int, object],
    rank_state: dict[str | int, object],
) -> tuple[
    SamplerAwareNSANQS,
    DelayedAcceptanceSampler,
    ControlVariateLocalEnergy,
    torch.optim.Optimizer,
    torch.Tensor,
]:
    model, sampler, estimator, optimizer, _ = _build_components(
        rank, context
    )
    model.load_state_dict(shared_state["model"])
    model.parameter_version = int(
        shared_state["model_parameter_version"]
    )
    optimizer.load_state_dict(shared_state["optimizer"])
    sampler.load_state_dict(rank_state["sampler"])
    estimator.load_state_dict(rank_state["local_energy_estimator"])
    calibration = shared_state["fixed_calibration_configs"].to(
        context.device
    )
    rng_state = rank_state["rng_state"]
    random.setstate(rng_state["python"])
    np.random.set_state(decode_numpy_rng_state(rng_state["numpy"]))
    torch.set_rng_state(rng_state["torch_cpu"].cpu())
    if context.device.type == "cuda":
        torch.cuda.set_rng_state(
            rng_state["torch_cuda"].cpu(), device=context.device
        )
    assert_module_state_consistent(model, context, atol=0.0, rtol=0.0)
    return model, sampler, estimator, optimizer, calibration


def _branch_identity(
    model: SamplerAwareNSANQS,
    optimizer: torch.optim.Optimizer,
    sampler: DelayedAcceptanceSampler,
    estimator: ControlVariateLocalEnergy,
) -> dict[str, str]:
    return {
        "model": portable_tree_sha256(
            {
                "state": model.state_dict(),
                "parameter_version": model.parameter_version,
            }
        ),
        "optimizer": portable_tree_sha256(optimizer.state_dict()),
        "sampler": portable_tree_sha256(sampler.state_dict()),
        "local_energy_estimator": portable_tree_sha256(
            estimator.state_dict()
        ),
    }


def _worker(
    rank: int,
    world_size: int,
    port: int,
    checkpoint_path: str,
    result_path: str,
    device_kind: str,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    context = DistributedContext.from_torchrun_env(
        device=(
            f"cuda:{rank}" if device_kind == "cuda" else "cpu"
        ),
        timeout_seconds=180,
    )
    try:
        source_sha256 = source_tree_hash()
        random.seed(20260729 + rank)
        np.random.seed(20260729 + rank)
        torch.manual_seed(20260729 + rank)
        model, sampler, estimator, optimizer, calibration = (
            _build_components(rank, context)
        )
        history = [
            _training_step(
                model=model,
                sampler=sampler,
                estimator=estimator,
                optimizer=optimizer,
                calibration=calibration,
                context=context,
            )
        ]
        probe = run_global_diagnostic_control_step(
            sampler,
            context,
            global_chains=GLOBAL_CHAINS,
            local_chain_start=rank * LOCAL_CHAINS,
            num_sweeps=8,
            min_draws=8,
        )
        history[0]["global_probe_adaptation"] = probe["adaptation"]

        save_report = save_rank_complete_checkpoint(
            checkpoint_path,
            context=context,
            shared_state=_capture_shared_state(
                model, optimizer, history, calibration
            ),
            rank_state=_capture_rank_state(sampler, estimator),
            global_chains=GLOBAL_CHAINS,
            local_chain_start=rank * LOCAL_CHAINS,
            local_chain_count=LOCAL_CHAINS,
            completed_steps=1,
            model_parameter_version=model.parameter_version,
            release_id=RELEASE_ID,
            source_sha256=source_sha256,
            save_reason="coordinated_safe_exit_roundtrip",
            metadata=(
                {
                    "purpose": "real_training_resume_equivalence",
                    "global_batch_size": LOCAL_BATCH * world_size,
                }
                if context.is_primary
                else None
            ),
        )

        uninterrupted_row = _training_step(
            model=model,
            sampler=sampler,
            estimator=estimator,
            optimizer=optimizer,
            calibration=calibration,
            context=context,
        )
        uninterrupted_identity = _branch_identity(
            model, optimizer, sampler, estimator
        )

        loaded = load_rank_complete_checkpoint(
            checkpoint_path,
            context=context,
            expected_release_id=RELEASE_ID,
            expected_source_sha256=source_sha256,
            expected_global_chains=GLOBAL_CHAINS,
            expected_local_chain_start=rank * LOCAL_CHAINS,
            expected_local_chain_count=LOCAL_CHAINS,
            expected_sha256=save_report.sha256,
        )
        (
            resumed_model,
            resumed_sampler,
            resumed_estimator,
            resumed_optimizer,
            resumed_calibration,
        ) = _restore_components(
            rank=rank,
            context=context,
            shared_state=loaded.shared_state,
            rank_state=loaded.rank_state,
        )
        resumed_row = _training_step(
            model=resumed_model,
            sampler=resumed_sampler,
            estimator=resumed_estimator,
            optimizer=resumed_optimizer,
            calibration=resumed_calibration,
            context=context,
        )
        resumed_identity = _branch_identity(
            resumed_model,
            resumed_optimizer,
            resumed_sampler,
            resumed_estimator,
        )
        assert resumed_row == uninterrupted_row
        assert resumed_identity == uninterrupted_identity
        identities = context.all_gather_object(resumed_identity)
        assert identities[0]["model"] == identities[1]["model"]
        assert identities[0]["optimizer"] == identities[1]["optimizer"]
        assert identities[0]["sampler"] != identities[1]["sampler"]
        assert (
            identities[0]["local_energy_estimator"]
            != identities[1]["local_energy_estimator"]
        )

        if context.is_primary:
            Path(result_path).write_text(
                json.dumps(
                    {
                        "status": "PASS",
                        "device_kind": device_kind,
                        "backend": context.backend,
                        "world_size": world_size,
                        "global_chains": GLOBAL_CHAINS,
                        "checkpoint_sha256": save_report.sha256,
                        "source_sha256": source_sha256,
                        "shared_state_identity_sha256": (
                            save_report.shared_state_identity_sha256
                        ),
                        "save_reason": save_report.save_reason,
                        "completed_steps_at_checkpoint": (
                            loaded.completed_steps
                        ),
                        "model_parameter_version_at_checkpoint": (
                            loaded.model_parameter_version
                        ),
                        "uninterrupted_vs_resumed_exact": True,
                        "rank_local_sampler_streams_distinct": True,
                        "rank_local_estimator_streams_distinct": True,
                    },
                    sort_keys=True,
                    allow_nan=False,
                ),
                encoding="utf-8",
            )
    finally:
        context.destroy()


def main() -> None:
    if not __debug__:
        raise RuntimeError(
            "distributed training roundtrip verification forbids optimized "
            "Python"
        )
    device_kind = os.environ.get(
        "NSA_NQS_DISTRIBUTED_VERIFY_DEVICE", "cpu"
    ).strip().lower()
    if device_kind not in {"cpu", "cuda"}:
        raise ValueError(
            "NSA_NQS_DISTRIBUTED_VERIFY_DEVICE must be cpu or cuda"
        )
    if device_kind == "cuda" and torch.cuda.device_count() < 2:
        raise RuntimeError(
            "CUDA roundtrip verification requires at least two visible GPUs"
        )
    with tempfile.TemporaryDirectory(
        prefix="nsanqs-distributed-training-roundtrip-"
    ) as temporary:
        checkpoint_path = Path(temporary) / "checkpoint.pt"
        result_path = Path(temporary) / "result.json"
        mp.spawn(
            _worker,
            args=(
                2,
                _free_local_port(),
                str(checkpoint_path),
                str(result_path),
                device_kind,
            ),
            nprocs=2,
            join=True,
        )
        result = json.loads(result_path.read_text(encoding="utf-8"))
    assert result["status"] == "PASS"
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    print("distributed real training checkpoint roundtrip: PASS")


if __name__ == "__main__":
    main()

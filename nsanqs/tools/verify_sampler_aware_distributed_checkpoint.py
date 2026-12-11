"""CPU/Gloo round-trip tests for the rank-complete checkpoint protocol."""

from __future__ import annotations

import json
import hashlib
import os
from pathlib import Path
import socket
import tempfile

import torch
import torch.multiprocessing as mp

from nsanqs.sampler_aware.distributed import (
    any_rank_failed,
    DistributedContext,
    DistributedContractError,
)
from nsanqs.sampler_aware.distributed_checkpoint import (
    DISTRIBUTED_CHECKPOINT_PROTOCOL,
    load_rank_complete_checkpoint,
    portable_tree_sha256,
    save_rank_complete_checkpoint,
)


RELEASE = "NSA-NQS-DISTRIBUTED-CHECKPOINT-TEST"
SOURCE_SHA256 = "ab" * 32


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as handle:
        handle.bind(("127.0.0.1", 0))
        return int(handle.getsockname()[1])


def _coordinated_raise_if_error(
    context: DistributedContext,
    error: Exception | None,
    *,
    phase: str,
) -> None:
    if not any_rank_failed(error is not None, context):
        return
    messages = context.all_gather_object(
        None if error is None else f"{type(error).__name__}: {error}"
    )
    raise DistributedContractError(f"{phase} failed: {messages}")


def _worker(
    rank: int,
    world_size: int,
    port: int,
    checkpoint_path: str,
    result_path: str,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    context = DistributedContext.from_torchrun_env(
        device="cpu", timeout_seconds=120
    )
    try:
        local_chains = 2
        local_start = rank * local_chains
        generator = torch.Generator(device="cpu").manual_seed(8000 + rank)
        _ = torch.rand(3, generator=generator)
        saved_generator_state = generator.get_state().clone()

        shared_template = {
            "model": {
                "weight": torch.tensor(
                    [1.25, -0.75], dtype=torch.float64
                )
            },
            "optimizer": {
                "state": {0: {"step": 7}},
                "param_groups": [{"lr": 1.0e-3}],
            },
            "history": [{"step": 7, "energy": -3.5}],
            "controllers": {"stage": 2, "lr_scale": 0.5},
        }
        shared_identity = portable_tree_sha256(shared_template)
        shared_state = shared_template
        rank_state = {
            "sampler": {
                "configs": torch.tensor(
                    [
                        [rank, rank + 1, rank + 2],
                        [rank + 3, rank + 4, rank + 5],
                    ],
                    dtype=torch.int64,
                ),
                "cache_parameter_version": [7, 7],
                "generator_state": saved_generator_state,
            },
            "local_energy_estimator": {
                "seed_rank": 100 + rank,
                "connected_terms": 1000 + rank,
            },
            "rng_state": {
                "torch_cpu": saved_generator_state,
                "python_seed_identity": 200 + rank,
            },
        }
        report = save_rank_complete_checkpoint(
            checkpoint_path,
            context=context,
            shared_state=shared_state,
            rank_state=rank_state,
            global_chains=4,
            local_chain_start=local_start,
            local_chain_count=local_chains,
            completed_steps=7,
            model_parameter_version=7,
            release_id=RELEASE,
            source_sha256=SOURCE_SHA256,
            save_reason="roundtrip_generation_1",
            metadata=(
                {
                    "purpose": "distributed-checkpoint-roundtrip",
                    "global_batch_size": 4,
                }
                if rank == 0
                else None
            ),
        )
        loaded = load_rank_complete_checkpoint(
            checkpoint_path,
            context=context,
            expected_release_id=RELEASE,
            expected_source_sha256=SOURCE_SHA256,
            expected_global_chains=4,
            expected_local_chain_start=local_start,
            expected_local_chain_count=local_chains,
            expected_sha256=report.sha256,
        )
        roundtrip_error: Exception | None = None
        try:
            assert report.world_size == 2
            assert report.global_chains == 4
            assert len(report.sha256) == 64
            assert report.shared_state_identity_sha256 == shared_identity
            assert report.save_reason == "roundtrip_generation_1"
            assert not report.replaced_existing
            assert loaded.sha256 == report.sha256
            assert loaded.world_size == 2
            assert loaded.completed_steps == 7
            assert loaded.model_parameter_version == 7
            assert loaded.shared_state_identity_sha256 == shared_identity
            assert loaded.save_reason == "roundtrip_generation_1"
            assert loaded.metadata["global_batch_size"] == 4
            torch.testing.assert_close(
                loaded.shared_state["model"]["weight"],
                torch.tensor([1.25, -0.75], dtype=torch.float64),
            )
            restored_sampler = loaded.rank_state["sampler"]
            expected_configs = rank_state["sampler"]["configs"]
            torch.testing.assert_close(
                restored_sampler["configs"], expected_configs
            )
            assert (
                loaded.rank_state["local_energy_estimator"]["seed_rank"]
                == 100 + rank
            )

            # Stored RNG state must reproduce the exact next random draw.
            expected_generator = torch.Generator(device="cpu")
            expected_generator.set_state(saved_generator_state)
            expected_next = torch.rand(5, generator=expected_generator)
            restored_generator = torch.Generator(device="cpu")
            restored_generator.set_state(
                loaded.rank_state["rng_state"]["torch_cpu"]
            )
            restored_next = torch.rand(5, generator=restored_generator)
            torch.testing.assert_close(restored_next, expected_next)
        except Exception as error:
            roundtrip_error = error
        _coordinated_raise_if_error(
            context, roundtrip_error, phase="generation-1-roundtrip"
        )

        wrong_hash_detected = False
        try:
            load_rank_complete_checkpoint(
                checkpoint_path,
                context=context,
                expected_release_id=RELEASE,
                expected_source_sha256=SOURCE_SHA256,
                expected_global_chains=4,
                expected_local_chain_start=local_start,
                expected_local_chain_count=local_chains,
                expected_sha256="00" * 32,
            )
        except DistributedContractError:
            wrong_hash_detected = True
        assert wrong_hash_detected

        wrong_topology_detected = False
        try:
            load_rank_complete_checkpoint(
                checkpoint_path,
                context=context,
                expected_release_id=RELEASE,
                expected_source_sha256=SOURCE_SHA256,
                expected_global_chains=6,
                expected_local_chain_start=rank * 3,
                expected_local_chain_count=3,
                expected_sha256=report.sha256,
            )
        except DistributedContractError:
            wrong_topology_detected = True
        assert wrong_topology_detected

        invalid_expected_type_detected = False
        try:
            load_rank_complete_checkpoint(
                checkpoint_path,
                context=context,
                expected_release_id=RELEASE,
                expected_source_sha256=SOURCE_SHA256,
                expected_global_chains=4.0,
                expected_local_chain_start=local_start,
                expected_local_chain_count=local_chains,
                expected_sha256=report.sha256,
            )
        except DistributedContractError:
            invalid_expected_type_detected = True
        assert invalid_expected_type_detected

        replace_refusal_detected = False
        try:
            save_rank_complete_checkpoint(
                checkpoint_path,
                context=context,
                shared_state=shared_state,
                rank_state=rank_state,
                global_chains=4,
                local_chain_start=local_start,
                local_chain_count=local_chains,
                completed_steps=7,
                model_parameter_version=7,
                release_id=RELEASE,
                source_sha256=SOURCE_SHA256,
                save_reason="replacement_must_fail",
                metadata=(
                    {"purpose": "replacement-must-fail"}
                    if rank == 0
                    else None
                ),
            )
        except DistributedContractError:
            replace_refusal_detected = True
        assert replace_refusal_detected

        divergent_shared_identity_detected = False
        try:
            save_rank_complete_checkpoint(
                f"{checkpoint_path}.divergent-shared",
                context=context,
                shared_state=(
                    shared_state
                    if rank == 0
                    else {
                        **shared_template,
                        "model": {
                            "weight": torch.tensor(
                                [1.25, -0.70], dtype=torch.float64
                            )
                        },
                    }
                ),
                rank_state=rank_state,
                global_chains=4,
                local_chain_start=local_start,
                local_chain_count=local_chains,
                completed_steps=7,
                model_parameter_version=7,
                release_id=RELEASE,
                source_sha256=SOURCE_SHA256,
                save_reason="divergent_shared_identity_must_fail",
                metadata=(
                    {"purpose": "divergent-shared-identity"}
                    if rank == 0
                    else None
                ),
            )
        except DistributedContractError:
            divergent_shared_identity_detected = True
        assert divergent_shared_identity_detected

        rank_local_snapshot_failure_detected = False
        invalid_rank_state = (
            rank_state
            if rank == 0
            else {"unsupported_value": {1, 2, 3}}
        )
        try:
            save_rank_complete_checkpoint(
                f"{checkpoint_path}.invalid-rank-state",
                context=context,
                shared_state=shared_state,
                rank_state=invalid_rank_state,
                global_chains=4,
                local_chain_start=local_start,
                local_chain_count=local_chains,
                completed_steps=7,
                model_parameter_version=7,
                release_id=RELEASE,
                source_sha256=SOURCE_SHA256,
                save_reason="rank_local_snapshot_must_fail",
                metadata=(
                    {"purpose": "rank-local-snapshot-failure"}
                    if rank == 0
                    else None
                ),
            )
        except DistributedContractError:
            rank_local_snapshot_failure_detected = True
        assert rank_local_snapshot_failure_detected

        replacement_shared_template = {
            **shared_template,
            "history": [{"step": 8, "energy": -3.75}],
        }
        replacement_shared_identity = portable_tree_sha256(
            replacement_shared_template
        )
        replacement_report = save_rank_complete_checkpoint(
            checkpoint_path,
            context=context,
            shared_state=replacement_shared_template,
            rank_state=rank_state,
            global_chains=4,
            local_chain_start=local_start,
            local_chain_count=local_chains,
            completed_steps=8,
            model_parameter_version=8,
            release_id=RELEASE,
            source_sha256=SOURCE_SHA256,
            save_reason="roundtrip_generation_2",
            metadata=(
                {
                    "purpose": "distributed-checkpoint-replacement",
                    "global_batch_size": 4,
                }
                if rank == 0
                else None
            ),
            allow_replace=True,
        )
        replacement_loaded = load_rank_complete_checkpoint(
            checkpoint_path,
            context=context,
            expected_release_id=RELEASE,
            expected_source_sha256=SOURCE_SHA256,
            expected_global_chains=4,
            expected_local_chain_start=local_start,
            expected_local_chain_count=local_chains,
            expected_sha256=replacement_report.sha256,
        )
        replacement_error: Exception | None = None
        try:
            assert replacement_report.replaced_existing
            assert replacement_report.sha256 != report.sha256
            assert replacement_loaded.completed_steps == 8
            assert replacement_loaded.model_parameter_version == 8
            assert (
                replacement_loaded.shared_state_identity_sha256
                == replacement_shared_identity
            )
        except Exception as error:
            replacement_error = error
        _coordinated_raise_if_error(
            context,
            replacement_error,
            phase="generation-2-roundtrip",
        )

        stale_generation_hash_detected = False
        try:
            load_rank_complete_checkpoint(
                checkpoint_path,
                context=context,
                expected_release_id=RELEASE,
                expected_source_sha256=SOURCE_SHA256,
                expected_global_chains=4,
                expected_local_chain_start=local_start,
                expected_local_chain_count=local_chains,
                expected_sha256=report.sha256,
            )
        except DistributedContractError:
            stale_generation_hash_detected = True
        assert stale_generation_hash_detected

        malformed_path = f"{checkpoint_path}.malformed-envelope"
        malformed_sha256: str | None = None
        malformed_write_error: Exception | None = None
        if context.is_primary:
            try:
                malformed = torch.load(
                    checkpoint_path,
                    map_location="cpu",
                    weights_only=True,
                )
                malformed["rank_states"][1]["world_size"] = 3
                torch.save(malformed, malformed_path)
                malformed_sha256 = hashlib.sha256(
                    Path(malformed_path).read_bytes()
                ).hexdigest()
            except Exception as error:
                malformed_write_error = error
        _coordinated_raise_if_error(
            context,
            malformed_write_error,
            phase="malformed-envelope-fixture",
        )
        malformed_sha256 = context.broadcast_object(
            malformed_sha256, source_rank=0
        )
        assert isinstance(malformed_sha256, str)
        malformed_envelope_detected = False
        try:
            load_rank_complete_checkpoint(
                malformed_path,
                context=context,
                expected_release_id=RELEASE,
                expected_source_sha256=SOURCE_SHA256,
                expected_global_chains=4,
                expected_local_chain_start=local_start,
                expected_local_chain_count=local_chains,
                expected_sha256=malformed_sha256,
            )
        except DistributedContractError:
            malformed_envelope_detected = True
        assert malformed_envelope_detected

        corrupt_path = f"{checkpoint_path}.truncated"
        corrupt_sha256: str | None = None
        corrupt_write_error: Exception | None = None
        if context.is_primary:
            try:
                payload = Path(checkpoint_path).read_bytes()
                truncated = payload[: max(1, len(payload) // 3)]
                Path(corrupt_path).write_bytes(truncated)
                corrupt_sha256 = hashlib.sha256(truncated).hexdigest()
            except Exception as error:
                corrupt_write_error = error
        _coordinated_raise_if_error(
            context,
            corrupt_write_error,
            phase="truncated-checkpoint-fixture",
        )
        corrupt_sha256 = context.broadcast_object(
            corrupt_sha256, source_rank=0
        )
        assert isinstance(corrupt_sha256, str)
        truncated_checkpoint_detected = False
        try:
            load_rank_complete_checkpoint(
                corrupt_path,
                context=context,
                expected_release_id=RELEASE,
                expected_source_sha256=SOURCE_SHA256,
                expected_global_chains=4,
                expected_local_chain_start=local_start,
                expected_local_chain_count=local_chains,
                expected_sha256=corrupt_sha256,
            )
        except DistributedContractError:
            truncated_checkpoint_detected = True
        assert truncated_checkpoint_detected

        if context.is_primary:
            result = {
                "status": "PASS",
                "protocol": DISTRIBUTED_CHECKPOINT_PROTOCOL,
                "world_size": world_size,
                "global_chains": 4,
                "generation_1_sha256": report.sha256,
                "generation_2_sha256": replacement_report.sha256,
                "rank_states_round_trip": True,
                "rng_continuation_verified": True,
                "wrong_hash_detected": True,
                "wrong_topology_detected": True,
                "invalid_expected_type_detected": True,
                "replacement_refusal_detected": True,
                "divergent_shared_identity_detected": True,
                "rank_local_snapshot_failure_detected": True,
                "replacement_round_trip_verified": True,
                "stale_generation_hash_detected": True,
                "malformed_envelope_detected": True,
                "truncated_checkpoint_detected": True,
            }
            result_write_error: Exception | None = None
            try:
                Path(result_path).write_text(
                    json.dumps(result, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
            except Exception as error:
                result_write_error = error
        else:
            result_write_error = None
        _coordinated_raise_if_error(
            context, result_write_error, phase="result-write"
        )
        context.barrier()
    finally:
        context.destroy()


def _verify_single_process(checkpoint_path: Path) -> None:
    context = DistributedContext(
        enabled=False,
        rank=0,
        local_rank=0,
        world_size=1,
        backend=None,
        device=torch.device("cpu"),
    )
    shared_state = {
        "model": {"weight": torch.tensor([2.0], dtype=torch.float64)},
        "optimizer": {"step": 3},
    }
    shared_identity = portable_tree_sha256(shared_state)
    rank_state = {
        "sampler": {"configs": torch.tensor([[0, 1, 2]])},
        "rng_state": {"torch_cpu": torch.get_rng_state()},
    }
    report = save_rank_complete_checkpoint(
        checkpoint_path,
        context=context,
        shared_state=shared_state,
        rank_state=rank_state,
        global_chains=1,
        local_chain_start=0,
        local_chain_count=1,
        completed_steps=3,
        model_parameter_version=3,
        release_id=RELEASE,
        source_sha256=SOURCE_SHA256,
        save_reason="single_process_roundtrip",
    )
    loaded = load_rank_complete_checkpoint(
        checkpoint_path,
        context=context,
        expected_release_id=RELEASE,
        expected_source_sha256=SOURCE_SHA256,
        expected_global_chains=1,
        expected_local_chain_start=0,
        expected_local_chain_count=1,
        expected_sha256=report.sha256,
    )
    assert loaded.world_size == 1
    assert loaded.local_chain_start == 0
    assert loaded.local_chain_count == 1
    torch.testing.assert_close(
        loaded.rank_state["sampler"]["configs"],
        rank_state["sampler"]["configs"],
    )
    nonfinite_rejected = False
    try:
        portable_tree_sha256({"not_finite": float("nan")})
    except ValueError:
        nonfinite_rejected = True
    assert nonfinite_rejected


def _competing_single_writer(
    contender: int,
    checkpoint_path: str,
    result_root: str,
    start_barrier: object,
) -> None:
    context = DistributedContext(
        enabled=False,
        rank=0,
        local_rank=0,
        world_size=1,
        backend=None,
        device=torch.device("cpu"),
    )
    shared_state = {
        "model": {
            "weight": torch.tensor(
                [float(contender + 1)], dtype=torch.float64
            )
        }
    }
    rank_state = {
        "sampler": {"configs": torch.tensor([[contender]])},
        "rng_state": {"torch_cpu": torch.get_rng_state()},
    }
    start_barrier.wait()
    result: dict[str, object]
    try:
        report = save_rank_complete_checkpoint(
            checkpoint_path,
            context=context,
            shared_state=shared_state,
            rank_state=rank_state,
            global_chains=1,
            local_chain_start=0,
            local_chain_count=1,
            completed_steps=contender,
            model_parameter_version=contender,
            release_id=RELEASE,
            source_sha256=SOURCE_SHA256,
            save_reason=f"competing_writer_{contender}",
        )
    except DistributedContractError as error:
        result = {
            "contender": contender,
            "status": "REFUSED",
            "error_type": type(error).__name__,
        }
    else:
        result = {
            "contender": contender,
            "status": "COMMITTED",
            "sha256": report.sha256,
        }
    Path(result_root, f"contender-{contender}.json").write_text(
        json.dumps(result, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _verify_atomic_no_replace_race(root: Path) -> None:
    checkpoint_path = root / "no-replace-race.pt"
    result_root = root / "no-replace-race-results"
    result_root.mkdir()
    start_barrier = mp.get_context("spawn").Barrier(2)
    mp.spawn(
        _competing_single_writer,
        args=(
            str(checkpoint_path),
            str(result_root),
            start_barrier,
        ),
        nprocs=2,
        join=True,
    )
    results = [
        json.loads(
            (result_root / f"contender-{contender}.json").read_text(
                encoding="utf-8"
            )
        )
        for contender in range(2)
    ]
    committed = [item for item in results if item["status"] == "COMMITTED"]
    refused = [item for item in results if item["status"] == "REFUSED"]
    assert len(committed) == 1
    assert len(refused) == 1
    actual_sha256 = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    assert actual_sha256 == committed[0]["sha256"]

    winner = int(committed[0]["contender"])
    context = DistributedContext(
        enabled=False,
        rank=0,
        local_rank=0,
        world_size=1,
        backend=None,
        device=torch.device("cpu"),
    )
    loaded = load_rank_complete_checkpoint(
        checkpoint_path,
        context=context,
        expected_release_id=RELEASE,
        expected_source_sha256=SOURCE_SHA256,
        expected_global_chains=1,
        expected_local_chain_start=0,
        expected_local_chain_count=1,
        expected_sha256=actual_sha256,
    )
    torch.testing.assert_close(
        loaded.shared_state["model"]["weight"],
        torch.tensor([float(winner + 1)], dtype=torch.float64),
    )


def main() -> None:
    if not __debug__:
        raise RuntimeError(
            "distributed checkpoint verification forbids optimized Python"
        )
    with tempfile.TemporaryDirectory(
        prefix="nsanqs-dist-checkpoint-"
    ) as temporary:
        root = Path(temporary)
        checkpoint_path = root / "rank-complete.pt"
        result_path = root / "result.json"
        mp.spawn(
            _worker,
            args=(
                2,
                _free_local_port(),
                str(checkpoint_path),
                str(result_path),
            ),
            nprocs=2,
            join=True,
        )
        _verify_single_process(root / "single-process.pt")
        _verify_atomic_no_replace_race(root)
        result = json.loads(result_path.read_text(encoding="utf-8"))
        result["single_process_round_trip"] = True
        result["atomic_no_replace_race"] = True
    assert result["status"] == "PASS"
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    print("distributed rank-complete checkpoint verification: PASS")


if __name__ == "__main__":
    main()

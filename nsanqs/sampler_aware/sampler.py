from __future__ import annotations

from dataclasses import dataclass, field
import math
from statistics import median
from typing import Callable

import torch

from .adaptation import (
    AdaptiveSweepController,
    ParameterDriftDiagnostics,
    compute_parameter_drift,
)
from .config import SamplerConfig
from .model import SamplerAwareNSANQS, support_safe_log_density
from .physics import (
    ConnectedMoveCache, SectorValidator, SiteStateCodec,
    diverse_sector_configs, random_sector_configs,
)
from .profiling import StepCostLedger, measured
from .proposals import ProposalMixture
from .statistics import diagnose_chain_traces


def diagnose_raw_chain_traces(
    raw_traces: dict[str, torch.Tensor],
    min_draws: int = 32,
) -> dict[str, dict[str, object]]:
    """Diagnose gathered CPU/GPU trace tensors with the production estimator.

    Distributed callers may concatenate each observable along the chain axis
    before calling this helper.  Conversion to NumPy happens only here so the
    raw tensors remain directly gatherable while diagnostics continue to use
    the same implementation as the single-process path.
    """

    return diagnose_chain_traces(
        {
            name: values.detach().cpu().numpy()
            for name, values in raw_traces.items()
        },
        min_draws=min_draws,
    )


def recovery_hard_sweep_limit(
    base_max_sweeps: int,
    check_interval_sweeps: int,
    patience: int,
) -> int:
    """Return a strict recovery ceiling with bounded tail-streak grace.

    A recovery that first becomes healthy at the configured base ceiling needs
    ``patience - 1`` additional checks to prove that health is sustained.  The
    grace never changes the ESS/R-hat thresholds or the required streak.
    """

    if base_max_sweeps <= 0 or check_interval_sweeps <= 0 or patience <= 0:
        raise ValueError("recovery limits, intervals, and patience must be positive")
    return base_max_sweeps + (patience - 1) * check_interval_sweeps


def tempered_stage1_log_ratio(
    beta: torch.Tensor,
    surrogate_delta: torch.Tensor,
    proposal_log_ratio: torch.Tensor,
) -> torch.Tensor:
    """Tempered surrogate ratio with an untempered proposal correction."""

    return beta * surrogate_delta + proposal_log_ratio


def tempered_stage2_log_ratio(
    beta: torch.Tensor,
    surrogate_delta: torch.Tensor,
    target_delta: torch.Tensor,
) -> torch.Tensor:
    """Exact residual correction completing the tempered target ratio."""

    return beta * (target_delta - surrogate_delta)


def replica_exchange_log_ratio(
    beta_left: float,
    beta_right: float,
    log_density_left: torch.Tensor,
    log_density_right: torch.Tensor,
) -> torch.Tensor:
    """Exact log ratio for swapping two fixed-temperature replica states."""

    return (beta_left - beta_right) * (
        log_density_right - log_density_left
    )


@dataclass
class ChainCache:
    config: torch.Tensor
    parameter_version: int
    log_psi_local: torch.Tensor
    log_psi_full: torch.Tensor
    log_pi_surrogate: torch.Tensor


@dataclass(frozen=True)
class ChainSampleBatch:
    configs: torch.Tensor
    chain_ids: torch.Tensor


@dataclass
class SamplerDiagnostics:
    num_chains: int
    proposals: int = 0
    self_loops: int = 0
    stage1_pass: int = 0
    stage2_accept: int = 0
    full_nsa_evals: int = 0
    chain_resets: int = 0
    local_candidate_configs: int = 0
    unique_local_candidate_configs: int = 0
    full_candidate_configs: int = 0
    unique_full_candidate_configs: int = 0
    proposals_by_chain: list[int] = field(init=False)
    self_loops_by_chain: list[int] = field(init=False)
    stage1_pass_by_chain: list[int] = field(init=False)
    stage2_accept_by_chain: list[int] = field(init=False)
    full_nsa_evals_by_chain: list[int] = field(init=False)
    chain_resets_by_chain: list[int] = field(init=False)
    kernel_proposals: dict[str, int] = field(init=False)
    kernel_self_loops: dict[str, int] = field(init=False)
    kernel_stage1_pass: dict[str, int] = field(init=False)
    kernel_stage2_accept: dict[str, int] = field(init=False)

    def __post_init__(self):
        if self.num_chains <= 0:
            raise ValueError("num_chains must be positive")
        self._reset_chain_counters()
        self._reset_kernel_counters()

    def _reset_chain_counters(self):
        self.proposals_by_chain = [0] * self.num_chains
        self.self_loops_by_chain = [0] * self.num_chains
        self.stage1_pass_by_chain = [0] * self.num_chains
        self.stage2_accept_by_chain = [0] * self.num_chains
        self.full_nsa_evals_by_chain = [0] * self.num_chains
        self.chain_resets_by_chain = [0] * self.num_chains

    def _reset_kernel_counters(self):
        self.kernel_proposals = {}
        self.kernel_self_loops = {}
        self.kernel_stage1_pass = {}
        self.kernel_stage2_accept = {}

    def reset(self):
        self.proposals = 0
        self.self_loops = 0
        self.stage1_pass = 0
        self.stage2_accept = 0
        self.full_nsa_evals = 0
        self.chain_resets = 0
        self.local_candidate_configs = 0
        self.unique_local_candidate_configs = 0
        self.full_candidate_configs = 0
        self.unique_full_candidate_configs = 0
        self._reset_chain_counters()
        self._reset_kernel_counters()

    @staticmethod
    def _increment(counter: dict[str, int], name: str, amount: int = 1):
        counter[name] = counter.get(name, 0) + amount

    def record_proposal(
        self, chain_id: int, self_loop: bool, kernel_name: str = "unspecified"
    ):
        self.proposals += 1
        self.proposals_by_chain[chain_id] += 1
        self._increment(self.kernel_proposals, kernel_name)
        if self_loop:
            self.self_loops += 1
            self.self_loops_by_chain[chain_id] += 1
            self._increment(self.kernel_self_loops, kernel_name)

    def record_stage1_pass(
        self, chain_ids: list[int], kernel_names: list[str] | None = None
    ):
        if kernel_names is not None and len(kernel_names) != len(chain_ids):
            raise ValueError("kernel names must align with stage-1 chain ids")
        self.stage1_pass += len(chain_ids)
        for index, chain_id in enumerate(chain_ids):
            self.stage1_pass_by_chain[chain_id] += 1
            self.full_nsa_evals_by_chain[chain_id] += 1
            self._increment(
                self.kernel_stage1_pass,
                "unspecified" if kernel_names is None else kernel_names[index],
            )

    def record_stage2_accept(
        self, chain_ids: list[int], kernel_names: list[str] | None = None
    ):
        if kernel_names is not None and len(kernel_names) != len(chain_ids):
            raise ValueError("kernel names must align with stage-2 chain ids")
        self.stage2_accept += len(chain_ids)
        for index, chain_id in enumerate(chain_ids):
            self.stage2_accept_by_chain[chain_id] += 1
            self._increment(
                self.kernel_stage2_accept,
                "unspecified" if kernel_names is None else kernel_names[index],
            )

    def record_chain_resets(self, chain_ids: list[int]):
        self.chain_resets += len(chain_ids)
        for chain_id in chain_ids:
            self.chain_resets_by_chain[chain_id] += 1

    def record_candidate_batch(self, stage: str, raw: int, unique: int):
        if not (0 <= unique <= raw):
            raise ValueError("unique candidate count must lie in [0, raw]")
        if stage == "local":
            self.local_candidate_configs += raw
            self.unique_local_candidate_configs += unique
        elif stage == "full":
            self.full_candidate_configs += raw
            self.unique_full_candidate_configs += unique
            self.full_nsa_evals += unique
        else:
            raise ValueError(f"unknown candidate stage: {stage}")

    def snapshot(self) -> dict[str, list[int]]:
        return {
            "proposals": self.proposals_by_chain.copy(),
            "self_loops": self.self_loops_by_chain.copy(),
            "stage1_pass": self.stage1_pass_by_chain.copy(),
            "stage2_accept": self.stage2_accept_by_chain.copy(),
            "full_nsa_evals": self.full_nsa_evals_by_chain.copy(),
        }

    @staticmethod
    def _rate(numerator: int, denominator: int) -> float | None:
        return numerator / denominator if denominator > 0 else None

    def interval_as_dict(self, start: dict[str, list[int]]) -> dict[str, object]:
        current = self.snapshot()
        delta = {
            key: [now - old for now, old in zip(current[key], start[key])]
            for key in current
        }
        per_chain = []
        overall_rates = []
        chains_without_legal_proposals = []
        chains_without_accepts = []
        for chain_id in range(self.num_chains):
            effective = delta["proposals"][chain_id] - delta["self_loops"][chain_id]
            overall = self._rate(delta["stage2_accept"][chain_id], effective)
            if effective == 0:
                chains_without_legal_proposals.append(chain_id)
            else:
                overall_rates.append(overall)
                if delta["stage2_accept"][chain_id] == 0:
                    chains_without_accepts.append(chain_id)
            per_chain.append({
                "chain_id": chain_id,
                "proposals": delta["proposals"][chain_id],
                "self_loops": delta["self_loops"][chain_id],
                "stage1_acceptance": self._rate(delta["stage1_pass"][chain_id], effective),
                "stage2_given_stage1": self._rate(
                    delta["stage2_accept"][chain_id], delta["stage1_pass"][chain_id]
                ),
                "overall_acceptance": overall,
                "full_nsa_requests": delta["full_nsa_evals"][chain_id],
            })
        return {
            "per_chain": per_chain,
            "overall_acceptance_min": min(overall_rates) if overall_rates else None,
            "overall_acceptance_median": median(overall_rates) if overall_rates else None,
            "overall_acceptance_max": max(overall_rates) if overall_rates else None,
            "chains_without_legal_proposals": chains_without_legal_proposals,
            "chains_without_accepts": chains_without_accepts,
        }

    def as_dict(self):
        effective = max(self.proposals - self.self_loops, 1)
        interval = self.interval_as_dict({
            "proposals": [0] * self.num_chains,
            "self_loops": [0] * self.num_chains,
            "stage1_pass": [0] * self.num_chains,
            "stage2_accept": [0] * self.num_chains,
            "full_nsa_evals": [0] * self.num_chains,
        })
        kernel_names = sorted(
            set(self.kernel_proposals)
            | set(self.kernel_self_loops)
            | set(self.kernel_stage1_pass)
            | set(self.kernel_stage2_accept)
        )
        proposal_kernels = {}
        for name in kernel_names:
            proposals = self.kernel_proposals.get(name, 0)
            self_loops = self.kernel_self_loops.get(name, 0)
            effective_kernel_proposals = proposals - self_loops
            stage1_pass = self.kernel_stage1_pass.get(name, 0)
            stage2_accept = self.kernel_stage2_accept.get(name, 0)
            proposal_kernels[name] = {
                "proposals": proposals,
                "self_loops": self_loops,
                "stage1_acceptance": self._rate(
                    stage1_pass, effective_kernel_proposals
                ),
                "stage2_given_stage1": self._rate(stage2_accept, stage1_pass),
                "overall_acceptance": self._rate(
                    stage2_accept, effective_kernel_proposals
                ),
            }
        return {
            "proposals": self.proposals,
            "self_loops": self.self_loops,
            "stage1_acceptance": self.stage1_pass / effective,
            "stage2_given_stage1": self.stage2_accept / max(self.stage1_pass, 1),
            "overall_acceptance": self.stage2_accept / effective,
            "expensive_stage_call_rate": self.full_nsa_evals / effective,
            "full_nsa_evals": self.full_nsa_evals,
            "full_nsa_requests": self.stage1_pass,
            "chain_resets": self.chain_resets,
            "chain_resets_by_chain": self.chain_resets_by_chain.copy(),
            "local_candidate_configs": self.local_candidate_configs,
            "unique_local_candidate_configs": self.unique_local_candidate_configs,
            "local_candidate_unique_fraction": (
                self.unique_local_candidate_configs / self.local_candidate_configs
                if self.local_candidate_configs else 1.0
            ),
            "full_candidate_configs": self.full_candidate_configs,
            "unique_full_candidate_configs": self.unique_full_candidate_configs,
            "full_candidate_unique_fraction": (
                self.unique_full_candidate_configs / self.full_candidate_configs
                if self.full_candidate_configs else 1.0
            ),
            "chain_acceptance_min": interval["overall_acceptance_min"],
            "chain_acceptance_median": interval["overall_acceptance_median"],
            "chain_acceptance_max": interval["overall_acceptance_max"],
            "chains_without_legal_proposals": interval["chains_without_legal_proposals"],
            "chains_without_accepts": interval["chains_without_accepts"],
            "proposal_kernels": proposal_kernels,
        }

    def state_dict(self) -> dict[str, object]:
        return {
            "proposals": self.proposals,
            "self_loops": self.self_loops,
            "stage1_pass": self.stage1_pass,
            "stage2_accept": self.stage2_accept,
            "full_nsa_evals": self.full_nsa_evals,
            "chain_resets": self.chain_resets,
            "local_candidate_configs": self.local_candidate_configs,
            "unique_local_candidate_configs": self.unique_local_candidate_configs,
            "full_candidate_configs": self.full_candidate_configs,
            "unique_full_candidate_configs": self.unique_full_candidate_configs,
            "proposals_by_chain": self.proposals_by_chain.copy(),
            "self_loops_by_chain": self.self_loops_by_chain.copy(),
            "stage1_pass_by_chain": self.stage1_pass_by_chain.copy(),
            "stage2_accept_by_chain": self.stage2_accept_by_chain.copy(),
            "full_nsa_evals_by_chain": self.full_nsa_evals_by_chain.copy(),
            "chain_resets_by_chain": self.chain_resets_by_chain.copy(),
            "kernel_proposals": self.kernel_proposals.copy(),
            "kernel_self_loops": self.kernel_self_loops.copy(),
            "kernel_stage1_pass": self.kernel_stage1_pass.copy(),
            "kernel_stage2_accept": self.kernel_stage2_accept.copy(),
        }

    def load_state_dict(self, state: dict[str, object]):
        required_scalars = (
            "proposals", "self_loops", "stage1_pass", "stage2_accept",
            "full_nsa_evals", "chain_resets",
        )
        optional_scalars = (
            "local_candidate_configs", "unique_local_candidate_configs",
            "full_candidate_configs", "unique_full_candidate_configs",
        )
        for name in required_scalars:
            setattr(self, name, int(state[name]))
        # Schema-v2 checkpoints written before proposal deduplication did not
        # carry these performance-only counters.  Their absence must not alter
        # the restored Markov state or prevent an exact resume.
        for name in optional_scalars:
            setattr(self, name, int(state.get(name, 0)))
        for name in (
            "proposals_by_chain", "self_loops_by_chain", "stage1_pass_by_chain",
            "stage2_accept_by_chain", "full_nsa_evals_by_chain",
            "chain_resets_by_chain",
        ):
            values = [int(value) for value in state[name]]
            if len(values) != self.num_chains:
                raise ValueError(f"restored {name} has wrong chain count")
            setattr(self, name, values)
        for name in (
            "kernel_proposals", "kernel_self_loops",
            "kernel_stage1_pass", "kernel_stage2_accept",
        ):
            values = state.get(name, {})
            setattr(self, name, {
                str(key): int(value) for key, value in values.items()
            })


class DelayedAcceptanceSampler:
    """Persistent, support-safe delayed-acceptance sampler.

    The current implementation intentionally uses full recomputation as the
    correctness oracle. Candidate caches are committed atomically only after
    stage 2 accepts, so rejection cannot corrupt a live chain.
    """

    def __init__(
        self,
        model: SamplerAwareNSANQS,
        cfg: SamplerConfig,
        device: torch.device,
        shared_calibration_configs: torch.Tensor | None = None,
    ):
        self.model, self.cfg, self.device = model, cfg, device
        self.generator = torch.Generator(device=device.type).manual_seed(cfg.seed)
        self.sweep_controller = AdaptiveSweepController(
            enabled=cfg.adaptive_sampling,
            initial_sweeps=cfg.sweeps_between,
            min_sweeps=1,
            max_sweeps=cfg.max_sweeps_between,
            target_ess_fraction=cfg.target_probe_ess_fraction,
            target_rhat=cfg.target_probe_rhat,
            decrease_patience=cfg.adaptation_decrease_patience,
            drift_tolerance=cfg.post_update_drift_tolerance,
            reweighting_ess_threshold=cfg.post_update_reweighting_ess_threshold,
        )
        self.move_cache = ConnectedMoveCache(
            model.geometry, max_entries=cfg.connected_move_cache_size
        )
        self.proposal_mixture = ProposalMixture(
            model.geometry,
            self.move_cache,
            hop_weight=cfg.proposal_hop_weight,
            spin_exchange_weight=cfg.proposal_spin_exchange_weight,
            pair_weight=cfg.proposal_pair_weight,
            translation_weight=cfg.proposal_translation_weight,
        )
        self._collection_chain_offset = 0
        if shared_calibration_configs is None:
            calibration = random_sector_configs(
                max(32, cfg.num_chains),
                model.hcfg,
                device,
                self.generator,
            )
        else:
            calibration = shared_calibration_configs.to(device=device)
        model.calibrate_surrogate_floor(calibration, cfg.surrogate_floor_relative_log)
        if cfg.diverse_initialization:
            initial, self.initialization_sources = diverse_sector_configs(
                cfg.num_chains, model.hcfg, device, self.generator
            )
        else:
            initial = random_sector_configs(
                cfg.num_chains, model.hcfg, device, self.generator
            )
            self.initialization_sources = ["random_sector"] * cfg.num_chains
        self.caches, reset_chain_ids = self._build_caches_with_retries(initial)
        for chain_id in reset_chain_ids:
            self.initialization_sources[chain_id] += "_support_retry"
        self.stats = SamplerDiagnostics(cfg.num_chains)

    @torch.no_grad()
    def _evaluate(self, configs: torch.Tensor):
        local, full, _ = self.model.forward_components(configs)
        surrogate = support_safe_log_density(local, self.model.fixed_surrogate_log_floor)
        return local, full, surrogate

    @torch.no_grad()
    def _build_caches_with_retries(
        self, configs: torch.Tensor
    ) -> tuple[list[ChainCache], list[int]]:
        local, full, surrogate = self._evaluate(configs)
        caches = []
        reset_chain_ids = []
        for i in range(len(configs)):
            attempts = 0
            while not bool(torch.isfinite(full[i].real)):
                replacement = random_sector_configs(1, self.model.hcfg, self.device, self.generator)
                li, fi, si = self._evaluate(replacement)
                configs[i], local[i], full[i], surrogate[i] = replacement[0], li[0], fi[0], si[0]
                attempts += 1
                if attempts >= 100:
                    raise RuntimeError("could not initialize a nonzero full-amplitude chain")
            if attempts > 0:
                reset_chain_ids.append(i)
            caches.append(ChainCache(
                configs[i].clone(), self.model.parameter_version,
                local[i].clone(), full[i].clone(), surrogate[i].clone(),
            ))
        return caches, reset_chain_ids

    def _assert_valid(self):
        if any(cache.parameter_version != self.model.parameter_version for cache in self.caches):
            raise RuntimeError("stale chain cache after parameter update")

    @torch.no_grad()
    def _forward_local_candidates(self, configs: torch.Tensor):
        raw = len(configs)
        if self.cfg.deduplicate_proposals and raw > 1:
            unique_configs, inverse = torch.unique(
                configs, dim=0, sorted=True, return_inverse=True
            )
            unique_state = self.model.forward_local(unique_configs)
            state = unique_state.index_select(inverse)
            unique = len(unique_configs)
        else:
            state = self.model.forward_local(configs)
            unique = raw
        self.stats.record_candidate_batch("local", raw, unique)
        return state

    @torch.no_grad()
    def _complete_full_candidates(self, state):
        raw = len(state.config)
        if self.cfg.deduplicate_proposals and raw > 1:
            unique_configs, inverse = torch.unique(
                state.config, dim=0, sorted=True, return_inverse=True
            )
            if len(unique_configs) < raw:
                first_indices = torch.stack([
                    torch.nonzero(inverse == index, as_tuple=False).flatten()[0]
                    for index in range(len(unique_configs))
                ])
                unique_state = state.index_select(first_indices)
                unique_full, auxiliary = self.model.complete_with_nsa(unique_state)
                full = unique_full.index_select(0, inverse)
                unique = len(unique_configs)
            else:
                full, auxiliary = self.model.complete_with_nsa(state)
                unique = raw
        else:
            full, auxiliary = self.model.complete_with_nsa(state)
            unique = raw
        self.stats.record_candidate_batch("full", raw, unique)
        return full, auxiliary

    @torch.no_grad()
    def state_dict(self) -> dict[str, object]:
        return {
            "configs": self.current_configs().detach().cpu(),
            "chain_cache": {
                "parameter_versions": [
                    cache.parameter_version for cache in self.caches
                ],
                "log_psi_local": torch.stack([
                    cache.log_psi_local for cache in self.caches
                ]).detach().cpu(),
                "log_psi_full": torch.stack([
                    cache.log_psi_full for cache in self.caches
                ]).detach().cpu(),
                "log_pi_surrogate": torch.stack([
                    cache.log_pi_surrogate for cache in self.caches
                ]).detach().cpu(),
            },
            "generator_state": self.generator.get_state(),
            "collection_chain_offset": self._collection_chain_offset,
            "stats": self.stats.state_dict(),
            "sweep_controller": self.sweep_controller.state_dict(),
            "proposal_mixture": self.proposal_mixture.as_dict(),
            "initialization_sources": self.initialization_sources.copy(),
            "parameter_version": self.model.parameter_version,
        }

    @torch.no_grad()
    def load_state_dict(self, state: dict[str, object]):
        if int(state["parameter_version"]) != self.model.parameter_version:
            raise ValueError("sampler/model parameter versions differ during restore")
        configs = state["configs"].to(self.device)
        if len(configs) != self.cfg.num_chains:
            raise ValueError("restored sampler has wrong chain count")
        SectorValidator.validate(
            configs, self.model.hcfg.n_up, self.model.hcfg.n_down
        )
        saved_cache = state.get("chain_cache")
        if saved_cache is None:
            # Backward compatibility for early schema-v2 checkpoints.  This
            # preserves the target distribution, but cannot promise bitwise
            # continuation because batched recomputation may round differently
            # from the live per-candidate cache that produced the checkpoint.
            self.caches, reset_chain_ids = self._build_caches_with_retries(
                configs.clone()
            )
            if reset_chain_ids:
                raise RuntimeError(
                    "sampler restore encountered target-support resets"
                )
        else:
            versions = [
                int(value) for value in saved_cache["parameter_versions"]
            ]
            local = saved_cache["log_psi_local"].to(self.device)
            full = saved_cache["log_psi_full"].to(self.device)
            surrogate = saved_cache["log_pi_surrogate"].to(self.device)
            if not (
                len(versions) == len(local) == len(full) == len(surrogate)
                == self.cfg.num_chains
            ):
                raise ValueError("restored chain cache has wrong chain count")
            if any(
                version != self.model.parameter_version for version in versions
            ):
                raise ValueError(
                    "restored chain cache has stale parameter versions"
                )
            if not bool(torch.all(torch.isfinite(full.real))):
                raise ValueError(
                    "restored chain cache contains zero/nonfinite target amplitudes"
                )
            if not bool(torch.all(torch.isfinite(surrogate))):
                raise ValueError(
                    "restored chain cache contains nonfinite surrogate density"
                )
            self.caches = [
                ChainCache(
                    configs[index].clone(),
                    versions[index],
                    local[index].clone(),
                    full[index].clone(),
                    surrogate[index].clone(),
                )
                for index in range(self.cfg.num_chains)
            ]
        self.generator.set_state(state["generator_state"].cpu())
        self._collection_chain_offset = int(state["collection_chain_offset"])
        self.stats.load_state_dict(state["stats"])
        self.sweep_controller.load_state_dict(state["sweep_controller"])
        saved_mixture = state.get("proposal_mixture")
        if saved_mixture is not None and saved_mixture != self.proposal_mixture.as_dict():
            raise ValueError("restored proposal mixture differs from sampler config")
        initialization_sources = state.get("initialization_sources")
        if initialization_sources is None:
            self.initialization_sources = ["checkpoint_unspecified"] * self.cfg.num_chains
        else:
            if len(initialization_sources) != self.cfg.num_chains:
                raise ValueError("restored initialization provenance has wrong chain count")
            self.initialization_sources = [str(value) for value in initialization_sources]

    @torch.no_grad()
    def _trace_observable_snapshot_from_caches(
        self, caches: list[ChainCache]
    ) -> dict[str, torch.Tensor]:
        if len(caches) != self.cfg.num_chains:
            raise ValueError("observable snapshot requires one cache per chain")
        configs = torch.stack([cache.config for cache in caches])
        up, down = SiteStateCodec.decode(configs)
        parity = torch.where(
            self.model.geometry.coords.to(self.device).sum(dim=1).remainder(2) == 0,
            torch.ones(self.model.hcfg.n_sites, device=self.device),
            -torch.ones(self.model.hcfg.n_sites, device=self.device),
        )
        return {
            "log_probability": 2.0 * torch.stack(
                [cache.log_psi_full.real for cache in caches]
            ),
            "doublon_count": (up * down).sum(dim=1).float(),
            "staggered_spin": ((up - down).float() * parity).sum(dim=1),
        }

    @torch.no_grad()
    def _trace_observable_snapshot(self) -> dict[str, torch.Tensor]:
        return self._trace_observable_snapshot_from_caches(self.caches)

    @staticmethod
    def _append_trace(
        destination: dict[str, list[torch.Tensor]] | None,
        snapshot: dict[str, torch.Tensor],
    ):
        if destination is None:
            return
        for name, values in snapshot.items():
            destination.setdefault(name, []).append(values.detach().cpu())

    @torch.no_grad()
    def sweep(
        self,
        proposals_per_sweep: int | None = None,
        trace_observables: dict[str, list[torch.Tensor]] | None = None,
        cost_ledger: StepCostLedger | None = None,
    ):
        with measured(cost_ledger, "sampling_total"):
            return self._sweep_impl(
                proposals_per_sweep=proposals_per_sweep,
                trace_observables=trace_observables,
                cost_ledger=cost_ledger,
            )

    @torch.no_grad()
    def _sweep_impl(
        self,
        proposals_per_sweep: int | None = None,
        trace_observables: dict[str, list[torch.Tensor]] | None = None,
        cost_ledger: StepCostLedger | None = None,
    ):
        self._assert_valid()
        repeats = proposals_per_sweep or self.cfg.proposals_per_sweep or self.model.hcfg.n_sites
        for _ in range(repeats):
            proposals = []
            active_chain_ids = []
            active_kernel_names = []
            log_q_forward, log_q_reverse = [], []
            for chain_id, cache in enumerate(self.caches):
                proposal = self.proposal_mixture.propose(
                    cache.config, self.generator
                )
                self.stats.record_proposal(
                    chain_id,
                    self_loop=proposal.is_self_loop,
                    kernel_name=proposal.selected_kernel,
                )
                if proposal.is_self_loop:
                    continue
                proposals.append(proposal.new_config)
                active_chain_ids.append(chain_id)
                active_kernel_names.append(proposal.selected_kernel)
                log_q_forward.append(proposal.log_q_forward)
                log_q_reverse.append(proposal.log_q_reverse)
            if not proposals:
                self._append_trace(trace_observables, self._trace_observable_snapshot())
                continue

            candidate_configs = torch.stack(proposals)
            with measured(cost_ledger, "sampler_local_stage"):
                candidate_state = self._forward_local_candidates(candidate_configs)
            candidate_local = candidate_state.log_psi_local
            candidate_surrogate = support_safe_log_density(
                candidate_local, self.model.fixed_surrogate_log_floor
            )
            old_surrogate = torch.stack([self.caches[i].log_pi_surrogate for i in active_chain_ids])
            q_correction = torch.tensor(log_q_reverse, device=self.device) - torch.tensor(
                log_q_forward, device=self.device
            )
            log_alpha1 = torch.minimum(
                torch.zeros_like(candidate_surrogate), candidate_surrogate - old_surrogate + q_correction
            )
            log_u1 = torch.rand(len(proposals), generator=self.generator, device=self.device).log()
            passed = log_u1 < log_alpha1
            passed_chain_ids = [
                active_chain_ids[index]
                for index in torch.nonzero(passed, as_tuple=False).flatten().tolist()
            ]
            passed_kernel_names = [
                active_kernel_names[index]
                for index in torch.nonzero(passed, as_tuple=False).flatten().tolist()
            ]
            self.stats.record_stage1_pass(
                passed_chain_ids, passed_kernel_names
            )
            if not torch.any(passed):
                self._append_trace(trace_observables, self._trace_observable_snapshot())
                continue

            passed_idx = torch.nonzero(passed, as_tuple=False).flatten()
            passed_state = candidate_state.index_select(passed_idx)
            with measured(cost_ledger, "sampler_nsa_stage"):
                full_new, _ = self._complete_full_candidates(passed_state)
            full_old = torch.stack([self.caches[active_chain_ids[int(i)]].log_psi_full for i in passed_idx])
            surrogate_delta = candidate_surrogate[passed_idx] - old_surrogate[passed_idx]
            full_delta = 2.0 * (full_new.real - full_old.real)
            log_alpha2 = torch.minimum(torch.zeros_like(full_delta), full_delta - surrogate_delta)
            log_u2 = torch.rand(len(passed_idx), generator=self.generator, device=self.device).log()
            accepted = log_u2 < log_alpha2
            accepted_chain_ids = [
                active_chain_ids[int(passed_idx[index])]
                for index in torch.nonzero(accepted, as_tuple=False).flatten().tolist()
            ]
            accepted_kernel_names = [
                active_kernel_names[int(passed_idx[index])]
                for index in torch.nonzero(accepted, as_tuple=False).flatten().tolist()
            ]
            self.stats.record_stage2_accept(
                accepted_chain_ids, accepted_kernel_names
            )
            for j, is_accepted in enumerate(accepted.tolist()):
                if not is_accepted:
                    continue
                pidx = int(passed_idx[j])
                chain_id = active_chain_ids[pidx]
                self.caches[chain_id] = ChainCache(
                    candidate_configs[pidx].clone(), self.model.parameter_version,
                    candidate_local[pidx].clone(), full_new[j].clone(),
                    candidate_surrogate[pidx].clone(),
                )
            self._append_trace(trace_observables, self._trace_observable_snapshot())

    @torch.no_grad()
    def _parallel_tempering_sweep(
        self,
        replica_caches: list[list[ChainCache]],
        betas: tuple[float, ...],
        counters: dict[str, object],
        *,
        sweep_index: int,
        cost_ledger: StepCostLedger | None = None,
    ) -> None:
        """Advance a replica-exchange ensemble by one complete sweep.

        The delayed-acceptance factorisation at inverse temperature ``beta`` is

        ``alpha1 = beta * delta_surrogate + log(q_reverse/q_forward)``
        ``alpha2 = beta * (delta_target - delta_surrogate)``.

        The proposal correction is intentionally *not* multiplied by beta.
        Their sum is the exact tempered Metropolis-Hastings log ratio.
        """

        num_replicas = len(betas)
        repeats = self.cfg.proposals_per_sweep or self.model.hcfg.n_sites
        for _ in range(repeats):
            proposals = []
            active_slots: list[tuple[int, int]] = []
            active_kernel_names = []
            log_q_forward = []
            log_q_reverse = []
            active_betas = []
            for chain_id, row in enumerate(replica_caches):
                for replica_id, cache in enumerate(row):
                    proposal = self.proposal_mixture.propose(
                        cache.config, self.generator
                    )
                    counters["proposals"][chain_id][replica_id] += 1
                    if replica_id == 0:
                        self.stats.record_proposal(
                            chain_id,
                            self_loop=proposal.is_self_loop,
                            kernel_name=proposal.selected_kernel,
                        )
                    if proposal.is_self_loop:
                        counters["self_loops"][chain_id][replica_id] += 1
                        continue
                    proposals.append(proposal.new_config)
                    active_slots.append((chain_id, replica_id))
                    active_kernel_names.append(proposal.selected_kernel)
                    log_q_forward.append(proposal.log_q_forward)
                    log_q_reverse.append(proposal.log_q_reverse)
                    active_betas.append(betas[replica_id])
            if not proposals:
                continue

            candidate_configs = torch.stack(proposals)
            with measured(cost_ledger, "sampler_local_stage"):
                candidate_state = self.model.forward_local(candidate_configs)
            candidate_local = candidate_state.log_psi_local
            candidate_surrogate = support_safe_log_density(
                candidate_local, self.model.fixed_surrogate_log_floor
            )
            old_surrogate = torch.stack([
                replica_caches[chain_id][replica_id].log_pi_surrogate
                for chain_id, replica_id in active_slots
            ])
            beta_tensor = torch.tensor(
                active_betas,
                device=self.device,
                dtype=candidate_surrogate.dtype,
            )
            q_correction = torch.tensor(
                log_q_reverse,
                device=self.device,
                dtype=candidate_surrogate.dtype,
            ) - torch.tensor(
                log_q_forward,
                device=self.device,
                dtype=candidate_surrogate.dtype,
            )
            stage1_log_ratio = tempered_stage1_log_ratio(
                beta_tensor,
                candidate_surrogate - old_surrogate,
                q_correction,
            )
            log_alpha1 = torch.minimum(
                torch.zeros_like(candidate_surrogate), stage1_log_ratio
            )
            passed = (
                torch.rand(
                    len(proposals), generator=self.generator, device=self.device
                ).log()
                < log_alpha1
            )
            passed_indices = torch.nonzero(
                passed, as_tuple=False
            ).flatten()
            cold_active = sum(replica_id == 0 for _, replica_id in active_slots)
            if cold_active:
                self.stats.record_candidate_batch(
                    "local", cold_active, cold_active
                )
            cold_stage1_ids = []
            cold_stage1_kernels = []
            for proposal_index in passed_indices.tolist():
                chain_id, replica_id = active_slots[proposal_index]
                counters["stage1_pass"][chain_id][replica_id] += 1
                if replica_id == 0:
                    cold_stage1_ids.append(chain_id)
                    cold_stage1_kernels.append(
                        active_kernel_names[proposal_index]
                    )
            if cold_stage1_ids:
                self.stats.record_stage1_pass(
                    cold_stage1_ids, cold_stage1_kernels
                )
                self.stats.record_candidate_batch(
                    "full", len(cold_stage1_ids), len(cold_stage1_ids)
                )
            if len(passed_indices) == 0:
                continue

            passed_state = candidate_state.index_select(passed_indices)
            with measured(cost_ledger, "sampler_nsa_stage"):
                full_new, _ = self.model.complete_with_nsa(passed_state)
            full_old = torch.stack([
                replica_caches[active_slots[index][0]][active_slots[index][1]].log_psi_full
                for index in passed_indices.tolist()
            ])
            passed_beta = beta_tensor.index_select(0, passed_indices)
            surrogate_delta = (
                candidate_surrogate.index_select(0, passed_indices)
                - old_surrogate.index_select(0, passed_indices)
            )
            full_delta = 2.0 * (full_new.real - full_old.real)
            stage2_log_ratio = tempered_stage2_log_ratio(
                passed_beta,
                surrogate_delta,
                full_delta,
            )
            log_alpha2 = torch.minimum(
                torch.zeros_like(full_delta), stage2_log_ratio
            )
            accepted = (
                torch.rand(
                    len(passed_indices),
                    generator=self.generator,
                    device=self.device,
                ).log()
                < log_alpha2
            )
            cold_accept_ids = []
            cold_accept_kernels = []
            for passed_position, is_accepted in enumerate(accepted.tolist()):
                if not is_accepted:
                    continue
                proposal_index = int(passed_indices[passed_position])
                chain_id, replica_id = active_slots[proposal_index]
                counters["stage2_accept"][chain_id][replica_id] += 1
                replica_caches[chain_id][replica_id] = ChainCache(
                    candidate_configs[proposal_index].clone(),
                    self.model.parameter_version,
                    candidate_local[proposal_index].clone(),
                    full_new[passed_position].clone(),
                    candidate_surrogate[proposal_index].clone(),
                )
                if replica_id == 0:
                    cold_accept_ids.append(chain_id)
                    cold_accept_kernels.append(
                        active_kernel_names[proposal_index]
                    )
            if cold_accept_ids:
                self.stats.record_stage2_accept(
                    cold_accept_ids, cold_accept_kernels
                )

        if (
            sweep_index % self.cfg.parallel_tempering_swap_interval_sweeps
            != 0
        ):
            return
        parity = (
            sweep_index // self.cfg.parallel_tempering_swap_interval_sweeps
        ) % 2
        for chain_id, row in enumerate(replica_caches):
            for left in range(parity, num_replicas - 1, 2):
                right = left + 1
                counters["swap_attempts"][left] += 1
                log_pi_left = 2.0 * row[left].log_psi_full.real
                log_pi_right = 2.0 * row[right].log_psi_full.real
                log_alpha = torch.minimum(
                    torch.zeros((), device=self.device),
                    replica_exchange_log_ratio(
                        betas[left],
                        betas[right],
                        log_pi_left,
                        log_pi_right,
                    ),
                )
                if bool(
                    torch.rand(
                        (), generator=self.generator, device=self.device
                    ).log()
                    < log_alpha
                ):
                    row[left], row[right] = row[right], row[left]
                    counters["origins"][chain_id][left], counters["origins"][chain_id][right] = (
                        counters["origins"][chain_id][right],
                        counters["origins"][chain_id][left],
                    )
                    counters["swap_accepts"][left] += 1
            cold_origin = counters["origins"][chain_id][0]
            counters["cold_origin_visits"][cold_origin] += 1

    @staticmethod
    def _parallel_tempering_acceptance(
        counters: dict[str, object], num_chains: int
    ) -> dict[str, object]:
        per_chain = []
        rates = []
        no_legal = []
        no_accepts = []
        for chain_id in range(num_chains):
            proposals = counters["proposals"][chain_id][0]
            self_loops = counters["self_loops"][chain_id][0]
            stage1 = counters["stage1_pass"][chain_id][0]
            stage2 = counters["stage2_accept"][chain_id][0]
            effective = proposals - self_loops
            overall = stage2 / effective if effective else None
            if effective == 0:
                no_legal.append(chain_id)
            else:
                rates.append(overall)
                if stage2 == 0:
                    no_accepts.append(chain_id)
            per_chain.append({
                "chain_id": chain_id,
                "proposals": proposals,
                "self_loops": self_loops,
                "stage1_acceptance": stage1 / effective if effective else None,
                "stage2_given_stage1": stage2 / stage1 if stage1 else None,
                "overall_acceptance": overall,
                "full_nsa_requests": stage1,
            })
        return {
            "per_chain": per_chain,
            "overall_acceptance_min": min(rates) if rates else None,
            "overall_acceptance_median": median(rates) if rates else None,
            "overall_acceptance_max": max(rates) if rates else None,
            "chains_without_legal_proposals": no_legal,
            "chains_without_accepts": no_accepts,
        }

    @torch.no_grad()
    def warmup(
        self,
        sweeps: int | None = None,
        cost_ledger: StepCostLedger | None = None,
    ):
        for _ in range(self.cfg.warmup_sweeps if sweeps is None else sweeps):
            self.sweep(cost_ledger=cost_ledger)

    @torch.no_grad()
    def current_configs(self) -> torch.Tensor:
        self._assert_valid()
        return torch.stack([cache.config for cache in self.caches])

    @torch.no_grad()
    def collect_with_chain_ids(
        self,
        num_samples: int,
        sweeps_between: int | None = None,
        cost_ledger: StepCostLedger | None = None,
    ) -> ChainSampleBatch:
        if num_samples <= 0:
            raise ValueError("num_samples must be positive")
        transition_sweeps = (
            self.sweep_controller.current_sweeps
            if sweeps_between is None else sweeps_between
        )
        if transition_sweeps <= 0:
            raise ValueError("sweeps_between must be positive")
        samples, chain_ids = [], []
        collected = 0
        while collected < num_samples:
            for _ in range(transition_sweeps):
                self.sweep(cost_ledger=cost_ledger)
            take = min(num_samples - collected, self.cfg.num_chains)
            selected = (
                torch.arange(take, device=self.device, dtype=torch.long)
                + self._collection_chain_offset
            ).remainder(self.cfg.num_chains)
            samples.append(self.current_configs().index_select(0, selected).clone())
            chain_ids.append(selected)
            self._collection_chain_offset = int(
                (self._collection_chain_offset + take) % self.cfg.num_chains
            )
            collected += take
        return ChainSampleBatch(
            configs=torch.cat(samples, dim=0),
            chain_ids=torch.cat(chain_ids, dim=0),
        )

    @torch.no_grad()
    def collect(
        self, num_samples: int, sweeps_between: int | None = None
    ) -> torch.Tensor:
        return self.collect_with_chain_ids(num_samples, sweeps_between).configs

    def adapt_from_probe(self, probe: dict[str, object]) -> dict[str, object]:
        return self.sweep_controller.observe_probe(probe)

    @torch.no_grad()
    def run_diagnostic_probe(
        self,
        num_sweeps: int,
        min_draws: int = 32,
        cost_ledger: StepCostLedger | None = None,
        return_raw_traces: bool = False,
    ) -> dict[str, object]:
        """Advance live chains under fixed parameters and diagnose their traces.

        A draw is recorded after each proposal round for every chain. The probe
        never combines traces across optimizer updates, because those traces do
        not share a stationary target distribution.  When explicitly
        requested, ``_raw_chain_traces`` contains non-JSON-safe CPU tensors for
        temporary cross-rank gathering; the default report remains unchanged.
        """

        if num_sweeps <= 0:
            raise ValueError("diagnostic num_sweeps must be positive")
        self._assert_valid()
        parameter_version = self.model.parameter_version
        target_identity = (
            self.model.diagnostic_target_identity()
            if return_raw_traces
            else None
        )
        start = self.stats.snapshot()
        raw_trace: dict[str, list[torch.Tensor]] = {}
        for _ in range(num_sweeps):
            self.sweep(
                trace_observables=raw_trace,
                cost_ledger=cost_ledger,
            )
        if self.model.parameter_version != parameter_version:
            raise RuntimeError("model parameters changed during a fixed-target diagnostic probe")
        if (
            return_raw_traces
            and self.model.diagnostic_target_identity() != target_identity
        ):
            raise RuntimeError(
                "wavefunction target identity changed during a fixed-target "
                "diagnostic probe"
            )
        raw_traces = {
            name: torch.stack(draws, dim=1)
            for name, draws in raw_trace.items()
        }
        draws_per_chain = next(iter(raw_traces.values())).shape[1]
        report = {
            "parameter_version": parameter_version,
            "sweeps": num_sweeps,
            "draws_per_chain": draws_per_chain,
            "proposal_rounds_per_sweep": draws_per_chain / num_sweeps,
            "trace_unit": "one_proposal_round_per_chain",
            "minimum_draws_required": min_draws,
            "observables": diagnose_raw_chain_traces(
                raw_traces, min_draws=min_draws
            ),
            "acceptance": self.stats.interval_as_dict(start),
        }
        if return_raw_traces:
            report["_raw_target_identity"] = target_identity
            report["_raw_chain_traces"] = raw_traces
            end = self.stats.snapshot()
            report["_raw_acceptance_counts"] = {
                key: [
                    now - old
                    for now, old in zip(end[key], start[key])
                ]
                for key in end
            }
        return report

    @staticmethod
    def _fixed_target_quality(
        observables: dict[str, dict[str, object]],
        *,
        target_ess_fraction: float,
        target_rhat: float,
    ) -> dict[str, object]:
        """Evaluate sweep-boundary traces without hiding missing evidence."""

        unavailable = []
        ess_fractions = []
        rhats = []
        for name, row in observables.items():
            if not bool(row.get("estimate_available", False)):
                unavailable.append(f"{name}:{row.get('status', 'unavailable')}")
                continue
            chains = row.get("chains")
            draws = row.get("draws_per_chain")
            ess = row.get("ess")
            rhat = row.get("split_rhat")
            if not all(
                isinstance(value, (int, float))
                for value in (chains, draws, ess, rhat)
            ):
                unavailable.append(f"{name}:malformed")
                continue
            total = float(chains) * float(draws)
            if (
                total <= 0
                or not math.isfinite(float(ess))
                or not math.isfinite(float(rhat))
            ):
                unavailable.append(f"{name}:empty_or_nonfinite")
                continue
            ess_fractions.append(min(1.0, max(0.0, float(ess) / total)))
            rhats.append(float(rhat))
        worst_ess = min(ess_fractions) if ess_fractions else None
        worst_rhat = max(rhats) if rhats else None
        passed = bool(
            not unavailable
            and worst_ess is not None
            and worst_ess >= target_ess_fraction
            and worst_rhat is not None
            and worst_rhat <= target_rhat
        )
        return {
            "passed": passed,
            "target_ess_fraction": target_ess_fraction,
            "target_rhat": target_rhat,
            "worst_ess_fraction": worst_ess,
            "worst_split_rhat": worst_rhat,
            "unavailable_observables": unavailable,
        }

    @torch.no_grad()
    def run_fixed_target_convergence(
        self,
        *,
        window_sweeps: int | None = None,
        max_sweeps: int | None = None,
        check_interval_sweeps: int | None = None,
        patience: int | None = None,
        cost_ledger: StepCostLedger | None = None,
        trace_diagnostics: Callable[
            [dict[str, torch.Tensor], int],
            dict[str, dict[str, object]],
        ] | None = None,
        sweep_error_guard: Callable[
            [Exception | None, str], None
        ] | None = None,
    ) -> dict[str, object]:
        """Thermalize live chains until sweep-boundary diagnostics converge.

        The model is frozen for the whole recovery.  A rolling window drops
        the initial transient instead of allowing early biased states to
        poison every later R-hat estimate.  The routine is deliberately
        bounded and returns a fail-closed report when the budget is exhausted.
        """

        window = (
            self.cfg.mixing_recovery_window_sweeps
            if window_sweeps is None else int(window_sweeps)
        )
        maximum = (
            self.cfg.mixing_recovery_max_sweeps
            if max_sweeps is None else int(max_sweeps)
        )
        check_interval = (
            self.cfg.mixing_recovery_check_interval_sweeps
            if check_interval_sweeps is None else int(check_interval_sweeps)
        )
        required_streak = (
            self.cfg.mixing_recovery_patience
            if patience is None else int(patience)
        )
        if window < 8 or maximum < window:
            raise ValueError(
                "fixed-target convergence requires 8 <= window <= max_sweeps"
            )
        if check_interval <= 0 or required_streak <= 0:
            raise ValueError("check interval and patience must be positive")
        hard_maximum = recovery_hard_sweep_limit(
            maximum, check_interval, required_streak
        )

        self._assert_valid()
        parameter_version = self.model.parameter_version
        start = self.stats.snapshot()
        retained: dict[str, list[torch.Tensor]] = {}
        checks = []
        consecutive_good = 0
        completed = 0
        latest_observables: dict[str, dict[str, object]] = {}
        latest_quality = {
            "passed": False,
            "target_ess_fraction": self.cfg.target_probe_ess_fraction,
            "target_rhat": self.cfg.target_probe_rhat,
            "worst_ess_fraction": None,
            "worst_split_rhat": None,
            "unavailable_observables": ["insufficient_retained_sweeps"],
        }

        while completed < hard_maximum and consecutive_good < required_streak:
            sweep_error: Exception | None = None
            try:
                self.sweep(cost_ledger=cost_ledger)
            except Exception as error:
                sweep_error = error
            if sweep_error_guard is not None:
                sweep_error_guard(
                    sweep_error,
                    f"single_temperature_sweep_{completed + 1}",
                )
            if sweep_error is not None:
                raise sweep_error
            completed += 1
            snapshot = self._trace_observable_snapshot()
            for name, values in snapshot.items():
                retained.setdefault(name, []).append(values.detach().cpu())
                if len(retained[name]) > window:
                    del retained[name][0]

            should_check = bool(
                completed >= window
                and (
                    completed == window
                    or (completed - window) % check_interval == 0
                    or completed == maximum
                    or completed == hard_maximum
                )
            )
            if not should_check:
                continue
            raw_traces = {
                name: torch.stack(draws, dim=1)
                for name, draws in retained.items()
            }
            latest_observables = (
                trace_diagnostics(raw_traces, window)
                if trace_diagnostics is not None
                else diagnose_raw_chain_traces(
                    raw_traces, min_draws=window
                )
            )
            latest_quality = self._fixed_target_quality(
                latest_observables,
                target_ess_fraction=self.cfg.target_probe_ess_fraction,
                target_rhat=self.cfg.target_probe_rhat,
            )
            consecutive_good = (
                consecutive_good + 1 if latest_quality["passed"] else 0
            )
            checks.append({
                "sweeps_completed": completed,
                "consecutive_good_checks": consecutive_good,
                **latest_quality,
            })

        if self.model.parameter_version != parameter_version:
            raise RuntimeError(
                "model parameters changed during fixed-target convergence recovery"
            )
        converged = consecutive_good >= required_streak
        return {
            "parameter_version": parameter_version,
            "sweeps": completed,
            "draws_per_chain": min(completed, window),
            "proposal_rounds_per_sweep": float(
                self.cfg.proposals_per_sweep or self.model.hcfg.n_sites
            ),
            "ess_fraction_scale": 1.0,
            "trace_unit": "one_complete_sweep_per_chain",
            "minimum_draws_required": window,
            "observables": latest_observables,
            "acceptance": self.stats.interval_as_dict(start),
            "recovery": {
                "mode": "single_temperature",
                "converged": converged,
                "window_sweeps": window,
                "max_sweeps": maximum,
                "hard_max_sweeps_with_grace": hard_maximum,
                "grace_sweeps": hard_maximum - maximum,
                "check_interval_sweeps": check_interval,
                "required_consecutive_good_checks": required_streak,
                "completed_sweeps": completed,
                "checks": checks,
                "final_quality": latest_quality,
            },
        }

    @torch.no_grad()
    def run_parallel_tempering_convergence(
        self,
        *,
        betas: tuple[float, ...] | None = None,
        window_sweeps: int | None = None,
        max_sweeps: int | None = None,
        check_interval_sweeps: int | None = None,
        patience: int | None = None,
        cost_ledger: StepCostLedger | None = None,
        trace_diagnostics: Callable[
            [dict[str, torch.Tensor], int],
            dict[str, dict[str, object]],
        ] | None = None,
        sweep_error_guard: Callable[
            [Exception | None, str], None
        ] | None = None,
    ) -> dict[str, object]:
        """Use replica exchange as a bounded fixed-target recovery fallback.

        Only the beta=1 replica is committed back to the live sampler and only
        beta=1 traces are eligible for training diagnostics.  Hot replicas are
        transport variables; they never enter a VMC gradient batch.
        """

        beta_values = tuple(
            float(beta)
            for beta in (
                self.cfg.parallel_tempering_betas if betas is None else betas
            )
        )
        if (
            len(beta_values) < 2
            or beta_values[0] != 1.0
            or any(not 0.0 < beta <= 1.0 for beta in beta_values)
            or any(
                left <= right
                for left, right in zip(beta_values, beta_values[1:])
            )
        ):
            raise ValueError(
                "parallel-tempering betas must start at 1 and strictly decrease in (0, 1]"
            )
        window = (
            self.cfg.mixing_recovery_window_sweeps
            if window_sweeps is None else int(window_sweeps)
        )
        maximum = (
            self.cfg.mixing_recovery_max_sweeps
            if max_sweeps is None else int(max_sweeps)
        )
        check_interval = (
            self.cfg.mixing_recovery_check_interval_sweeps
            if check_interval_sweeps is None else int(check_interval_sweeps)
        )
        required_streak = (
            self.cfg.mixing_recovery_patience
            if patience is None else int(patience)
        )
        if window < 8 or maximum < window:
            raise ValueError(
                "parallel-tempering convergence requires 8 <= window <= max_sweeps"
            )
        if check_interval <= 0 or required_streak <= 0:
            raise ValueError("check interval and patience must be positive")
        hard_maximum = recovery_hard_sweep_limit(
            maximum, check_interval, required_streak
        )

        self._assert_valid()
        parameter_version = self.model.parameter_version
        num_replicas = len(beta_values)
        initialization_error: Exception | None = None
        try:
            replica_columns = [self.caches.copy()]
            hot_support_retries = 0
            for _ in range(1, num_replicas):
                hot_configs = random_sector_configs(
                    self.cfg.num_chains,
                    self.model.hcfg,
                    self.device,
                    self.generator,
                )
                hot_caches, reset_chain_ids = (
                    self._build_caches_with_retries(hot_configs)
                )
                hot_support_retries += len(reset_chain_ids)
                replica_columns.append(hot_caches)
            replica_caches = [
                [
                    replica_columns[replica][chain]
                    for replica in range(num_replicas)
                ]
                for chain in range(self.cfg.num_chains)
            ]
            counters: dict[str, object] = {
                name: [
                    [0] * num_replicas
                    for _ in range(self.cfg.num_chains)
                ]
                for name in (
                    "proposals",
                    "self_loops",
                    "stage1_pass",
                    "stage2_accept",
                )
            }
            counters.update({
                "swap_attempts": [0] * (num_replicas - 1),
                "swap_accepts": [0] * (num_replicas - 1),
                "origins": [
                    list(range(num_replicas))
                    for _ in range(self.cfg.num_chains)
                ],
                "cold_origin_visits": [0] * num_replicas,
            })
        except Exception as error:
            initialization_error = error
        if sweep_error_guard is not None:
            sweep_error_guard(
                initialization_error,
                "parallel_tempering_initialization",
            )
        if initialization_error is not None:
            raise initialization_error

        retained: dict[str, list[torch.Tensor]] = {}
        checks = []
        consecutive_good = 0
        completed = 0
        latest_observables: dict[str, dict[str, object]] = {}
        latest_quality = {
            "passed": False,
            "target_ess_fraction": self.cfg.target_probe_ess_fraction,
            "target_rhat": self.cfg.target_probe_rhat,
            "worst_ess_fraction": None,
            "worst_split_rhat": None,
            "unavailable_observables": ["insufficient_retained_sweeps"],
        }
        while completed < hard_maximum and consecutive_good < required_streak:
            sweep_error: Exception | None = None
            try:
                with measured(cost_ledger, "sampling_total"):
                    self._parallel_tempering_sweep(
                        replica_caches,
                        beta_values,
                        counters,
                        sweep_index=completed + 1,
                        cost_ledger=cost_ledger,
                    )
            except Exception as error:
                sweep_error = error
            if sweep_error_guard is not None:
                sweep_error_guard(
                    sweep_error,
                    f"parallel_tempering_sweep_{completed + 1}",
                )
            if sweep_error is not None:
                raise sweep_error
            completed += 1
            cold_caches = [row[0] for row in replica_caches]
            snapshot = self._trace_observable_snapshot_from_caches(cold_caches)
            for name, values in snapshot.items():
                retained.setdefault(name, []).append(values.detach().cpu())
                if len(retained[name]) > window:
                    del retained[name][0]
            should_check = bool(
                completed >= window
                and (
                    completed == window
                    or (completed - window) % check_interval == 0
                    or completed == maximum
                    or completed == hard_maximum
                )
            )
            if not should_check:
                continue
            raw_traces = {
                name: torch.stack(draws, dim=1)
                for name, draws in retained.items()
            }
            latest_observables = (
                trace_diagnostics(raw_traces, window)
                if trace_diagnostics is not None
                else diagnose_raw_chain_traces(
                    raw_traces, min_draws=window
                )
            )
            latest_quality = self._fixed_target_quality(
                latest_observables,
                target_ess_fraction=self.cfg.target_probe_ess_fraction,
                target_rhat=self.cfg.target_probe_rhat,
            )
            consecutive_good = (
                consecutive_good + 1 if latest_quality["passed"] else 0
            )
            checks.append({
                "sweeps_completed": completed,
                "consecutive_good_checks": consecutive_good,
                **latest_quality,
            })

        if self.model.parameter_version != parameter_version:
            raise RuntimeError(
                "model parameters changed during parallel-tempering recovery"
            )
        self.caches = [row[0] for row in replica_caches]
        swap_rows = []
        for index, (left, right) in enumerate(
            zip(beta_values, beta_values[1:])
        ):
            attempts = counters["swap_attempts"][index]
            accepts = counters["swap_accepts"][index]
            swap_rows.append({
                "left_beta": left,
                "right_beta": right,
                "attempts": attempts,
                "accepts": accepts,
                "acceptance": accepts / attempts if attempts else None,
            })
        total_cold_visits = sum(counters["cold_origin_visits"])
        cold_origin_fractions = [
            visits / total_cold_visits if total_cold_visits else 0.0
            for visits in counters["cold_origin_visits"]
        ]
        converged = consecutive_good >= required_streak
        return {
            "parameter_version": parameter_version,
            "sweeps": completed,
            "draws_per_chain": min(completed, window),
            "proposal_rounds_per_sweep": float(
                self.cfg.proposals_per_sweep or self.model.hcfg.n_sites
            ),
            "ess_fraction_scale": 1.0,
            "trace_unit": "one_beta1_complete_sweep_per_chain",
            "minimum_draws_required": window,
            "observables": latest_observables,
            "acceptance": self._parallel_tempering_acceptance(
                counters, self.cfg.num_chains
            ),
            "recovery": {
                "mode": "parallel_tempering",
                "converged": converged,
                "betas": list(beta_values),
                "window_sweeps": window,
                "max_sweeps": maximum,
                "hard_max_sweeps_with_grace": hard_maximum,
                "grace_sweeps": hard_maximum - maximum,
                "check_interval_sweeps": check_interval,
                "required_consecutive_good_checks": required_streak,
                "completed_sweeps": completed,
                "checks": checks,
                "final_quality": latest_quality,
                "swap_pairs": swap_rows,
                "cold_state_origin_fractions": cold_origin_fractions,
                "hot_support_retries": hot_support_retries,
            },
        }

    @torch.no_grad()
    def rebuild_after_parameter_update(
        self, calibration_configs: torch.Tensor
    ) -> dict[str, object]:
        expected_old_version = self.model.parameter_version - 1
        if any(c.parameter_version != expected_old_version for c in self.caches):
            raise RuntimeError("cache version did not advance exactly once with optimizer step")
        configs = torch.stack([c.config for c in self.caches]).clone()
        old_log_psi = torch.stack([c.log_psi_full for c in self.caches]).detach().cpu().numpy()
        self.model.calibrate_surrogate_floor(
            calibration_configs, self.cfg.surrogate_floor_relative_log
        )
        self.caches, reset_chain_ids = self._build_caches_with_retries(configs)
        if reset_chain_ids:
            drift = ParameterDriftDiagnostics(
                sample_count=len(self.caches),
                median_log_density_shift=None,
                centered_abs_p50=None,
                centered_abs_p90=None,
                centered_abs_max=None,
                reweighting_ess_fraction=None,
                finite=False,
                status="support_reset_prevents_paired_drift_measurement",
            )
        else:
            new_log_psi = torch.stack(
                [c.log_psi_full for c in self.caches]
            ).detach().cpu().numpy()
            drift = compute_parameter_drift(old_log_psi, new_log_psi)
        self.stats.record_chain_resets(reset_chain_ids)
        rejuvenation_sweeps, reason = self.sweep_controller.choose_rejuvenation_sweeps(
            drift,
            reset_chain_ids=reset_chain_ids,
            mild_rethermalization_sweeps=(
                self.cfg.post_update_rethermalization_sweeps
            ),
            max_rethermalization_sweeps=(
                self.cfg.max_post_update_rethermalization_sweeps
            ),
        )
        self.warmup(rejuvenation_sweeps)
        return {
            "parameter_version": self.model.parameter_version,
            "persistent_configs_retained": self.cfg.num_chains - len(reset_chain_ids),
            "reset_chain_ids": reset_chain_ids,
            "rejuvenation_sweeps": rejuvenation_sweeps,
            "reason": reason,
            "parameter_drift": drift.as_dict(),
        }

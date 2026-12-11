from __future__ import annotations

import hashlib
import itertools
import json
import math
import copy
from pathlib import Path
import tempfile
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from nsanqs.release import (
    CHECKPOINT_SCHEMA_VERSION,
    PREFLIGHT_REPORT_SCHEMA_VERSION,
    RELEASE_ID,
)
from nsanqs.paired_evidence import (
    build_paired_nsa_evidence,
    rebuild_paired_nsa_evidence,
    validate_stage2_evidence_for_resume,
)

from nsanqs.sampler_aware.adaptation import (
    AdaptiveResidualController, AdaptiveSweepController, compute_parameter_drift,
)
from nsanqs.sampler_aware.config import (
    HamiltonianConfig, ModelConfig, SamplerConfig, TrainingConfig,
)
from nsanqs.sampler_aware.checkpointing import (
    decode_numpy_rng_state,
    encode_numpy_rng_state,
    load_sampler_checkpoint,
    load_sampler_checkpoint_with_sha256,
)
from nsanqs.sampler_aware.exact_diagonalization import (
    exact_ground_state_summary,
    model_variational_summary,
    sector_dimension,
    solve_sector_exact,
)
from nsanqs.sampler_aware.distributed_diagnostics import (
    acceptance_from_raw_chain_counts,
)
from nsanqs.sampler_aware.frozen_evaluation import (
    ablate_nsa_residual,
    combine_frozen_evaluations,
    evaluate_frozen_seed,
    qualify_frozen_evaluation,
    validate_formal_frozen_policy,
)
from nsanqs.sampler_aware.local_energy import ControlVariateLocalEnergy
from nsanqs.sampler_aware.model import SamplerAwareNSANQS, stable_logdet
from nsanqs.sampler_aware.optimization import (
    OptimizerStabilityController, energy_batch_diagnostics,
    optimizer_gradient_group_diagnostics,
    optimizer_parameter_update_diagnostics,
    snapshot_optimizer_parameter_groups,
    vmc_gradient_vector,
    vmc_surrogate_loss,
)
from nsanqs.sampler_aware.profiling import StepCostLedger
from nsanqs.sampler_aware.provenance import validate_preflight_report
from nsanqs.sampler_aware.qualification import (
    NumericalEventLedger,
    StochasticGradientAuditController,
    compute_time_to_target,
    double_replica_variance,
    summarize_gradient_audit,
)
from nsanqs.sampler_aware.physics import (
    DOWN, UP, ConnectedMoveCache, LatticeGeometry, SectorValidator,
    SiteStateCodec, connected_moves, diverse_sector_configs,
    exact_fermion_hopping_sign, random_sector_configs,
)
from nsanqs.sampler_aware.proposals import ProposalMixture, SpinExchangeKernel
from nsanqs.sampler_aware.sampler import (
    DelayedAcceptanceSampler,
    SamplerDiagnostics,
    recovery_hard_sweep_limit,
    replica_exchange_log_ratio,
    tempered_stage1_log_ratio,
    tempered_stage2_log_ratio,
)
from nsanqs.sampler_aware.statistics import diagnose_chain_observable
from nsanqs.train_sampler_aware import (
    apply_external_stage2_evidence_to_gate,
    build_run_status, evaluate_stage1_gate, evaluate_stage2_gate,
    gate_requires_sampler_recovery,
    stage2_initialization_diagnostics, summarize_rows,
)
from nsanqs.tools.evaluate_frozen_sampler_aware import parse_evaluation_seeds


def enumerate_sector(cfg: HamiltonianConfig, device):
    configs = []
    for up_sites in itertools.combinations(range(cfg.n_sites), cfg.n_up):
        for down_sites in itertools.combinations(range(cfg.n_sites), cfg.n_down):
            up = torch.zeros(cfg.n_sites, dtype=torch.long, device=device)
            down = torch.zeros_like(up)
            up[list(up_sites)] = 1
            down[list(down_sites)] = 1
            configs.append(SiteStateCodec.encode(up, down))
    return torch.stack(configs)


def explicit_operator_sign(config, spin, source, target):
    up, down = SiteStateCodec.decode(config)
    occupation = torch.stack((up, down), -1).reshape(-1).tolist()
    source_orb = 2 * source + (0 if spin == UP else 1)
    target_orb = 2 * target + (0 if spin == UP else 1)
    sign = -1 if sum(occupation[:source_orb]) % 2 else 1
    occupation[source_orb] = 0
    sign *= -1 if sum(occupation[:target_orb]) % 2 else 1
    return sign


def test_fermion_sign(model, configs):
    for config in configs:
        _, terms = connected_moves(config, model.geometry)
        for term in terms:
            actual = exact_fermion_hopping_sign(config, term.spin, term.source, term.target)
            expected = explicit_operator_sign(config, term.spin, term.source, term.target)
            assert actual == expected


@torch.no_grad()
def perturb_nsa(model):
    generator = torch.Generator(device=next(model.parameters()).device.type).manual_seed(91)
    for head in (model.nsa.u_up, model.nsa.u_down, model.nsa.corr):
        head.weight.copy_(0.01 * torch.randn(
            head.weight.shape, generator=generator, device=head.weight.device
        ))
        head.bias.zero_()


@torch.no_grad()
def test_delayed_acceptance_balance(model, configs):
    model.calibrate_surrogate_floor(configs, -40.0)
    log_local, log_full, _ = model.forward_components(configs)
    log_sur = torch.logaddexp(2 * log_local.real, model.fixed_surrogate_log_floor)
    index = {tuple(c.tolist()): i for i, c in enumerate(configs)}
    max_relative = 0.0
    for i, config in enumerate(configs):
        _, terms = connected_moves(config, model.geometry)
        for term in terms:
            j = index[tuple(term.new_config.tolist())]
            _, reverse = connected_moves(term.new_config, model.geometry)
            ds = float(log_sur[j] - log_sur[i])
            dq = math.log(len(terms)) - math.log(len(reverse))
            df = float(2 * (log_full[j].real - log_full[i].real))
            a_xy = math.exp(min(0.0, ds + dq) + min(0.0, df - ds))
            a_yx = math.exp(min(0.0, -ds - dq) + min(0.0, -df + ds))
            log_flux_xy = float(2 * log_full[i].real) - math.log(len(terms)) + math.log(a_xy)
            log_flux_yx = float(2 * log_full[j].real) - math.log(len(reverse)) + math.log(a_yx)
            relative = abs(math.expm1(log_flux_xy - log_flux_yx))
            max_relative = max(max_relative, relative)
    assert max_relative < 2e-5, max_relative


@dataclass
class _TabulatedLocalState:
    config: torch.Tensor
    log_psi_local: torch.Tensor

    def index_select(self, indices: torch.Tensor):
        return _TabulatedLocalState(
            self.config.index_select(0, indices),
            self.log_psi_local.index_select(0, indices),
        )


class _TabulatedWavefunction(nn.Module):
    """Independent finite-state target for testing the production sampler."""

    def __init__(self, hcfg, configs, local_log, full_log, fixed_floor=-4.0):
        super().__init__()
        self.hcfg = hcfg
        self.geometry = LatticeGeometry(hcfg)
        self.parameter_version = 0
        self.dummy = nn.Parameter(torch.zeros(()), requires_grad=False)
        self.register_buffer("fixed_surrogate_log_floor", torch.tensor(fixed_floor))
        self._fixed_floor = float(fixed_floor)
        self._index = {tuple(row.tolist()): i for i, row in enumerate(configs)}
        self.register_buffer("_local_log", local_log)
        self.register_buffer("_full_log", full_log)

    def _indices(self, configs):
        return torch.tensor(
            [self._index[tuple(row.tolist())] for row in configs.detach().cpu()],
            dtype=torch.long,
            device=configs.device,
        )

    def forward_local(self, configs):
        if configs.ndim == 1:
            configs = configs.unsqueeze(0)
        indices = self._indices(configs)
        return _TabulatedLocalState(configs, self._local_log.index_select(0, indices))

    def complete_with_nsa(self, state):
        indices = self._indices(state.config)
        return self._full_log.index_select(0, indices), {}

    def forward_components(self, configs):
        state = self.forward_local(configs)
        full, auxiliary = self.complete_with_nsa(state)
        return state.log_psi_local, full, auxiliary

    def calibrate_surrogate_floor(self, _configs, _relative_log_floor):
        self.fixed_surrogate_log_floor.fill_(self._fixed_floor)


@torch.no_grad()
def test_delayed_acceptance_empirical_stationarity_and_floor():
    device = torch.device("cpu")
    hcfg = HamiltonianConfig(lx=2, ly=2, U=4.0)
    configs = enumerate_sector(hcfg, device)
    up, down = SiteStateCodec.decode(configs)
    doublon = (up * down).sum(dim=1).double()
    index_phase = torch.arange(len(configs), dtype=torch.double)
    unnormalized = torch.exp(-0.35 * doublon + 0.08 * torch.cos(index_phase))
    floor_index = int(torch.argmax(doublon))
    unnormalized[floor_index] *= 3.0
    target_probability = unnormalized / unnormalized.sum()
    full_real = 0.5 * target_probability.log().float()
    local_real = -2.0 + 0.05 * torch.sin(index_phase).float()
    local_real[floor_index] = -torch.inf
    local_log = torch.complex(local_real, torch.zeros_like(local_real))
    full_log = torch.complex(full_real, torch.zeros_like(full_real))
    model = _TabulatedWavefunction(hcfg, configs, local_log, full_log)
    sampler = DelayedAcceptanceSampler(
        model,
        SamplerConfig(
            num_chains=32,
            warmup_sweeps=0,
            proposals_per_sweep=1,
            adaptive_sampling=False,
            proposal_hop_weight=0.55,
            proposal_spin_exchange_weight=0.20,
            proposal_pair_weight=0.15,
            proposal_translation_weight=0.10,
            seed=271828,
        ),
        device,
    )
    fixed_floor_before = sampler.model.fixed_surrogate_log_floor.clone()
    sampler.warmup(400)
    counts = torch.zeros(len(configs), dtype=torch.long)
    for _ in range(2400):
        sampler.sweep(proposals_per_sweep=1)
        indices = model._indices(sampler.current_configs()).cpu()
        counts.scatter_add_(0, indices, torch.ones_like(indices))
    empirical = counts.double() / counts.sum()
    total_variation = 0.5 * torch.sum((empirical - target_probability).abs())
    exact_doublon = torch.sum(target_probability * doublon)
    empirical_doublon = torch.sum(empirical * doublon)
    assert float(total_variation) < 0.055, float(total_variation)
    assert abs(float(empirical_doublon - exact_doublon)) < 0.06
    assert counts[floor_index] > 100, int(counts[floor_index])
    assert abs(float(empirical[floor_index] - target_probability[floor_index])) < 0.015
    assert torch.equal(fixed_floor_before, sampler.model.fixed_surrogate_log_floor)
    kernel_diagnostics = sampler.stats.as_dict()["proposal_kernels"]
    assert set(kernel_diagnostics) == {
        "hamiltonian_hop", "spin_exchange", "doublon_hole_pair",
        "lattice_translation",
    }
    assert all(
        diagnostics["proposals"] > 0
        for diagnostics in kernel_diagnostics.values()
    )


@torch.no_grad()
def test_diverse_initialization_and_proposal_mixture():
    device = torch.device("cpu")
    sector_cases = (
        HamiltonianConfig(lx=2, ly=2, n_up=2, n_down=2),
        HamiltonianConfig(lx=3, ly=2, n_up=4, n_down=2),
        HamiltonianConfig(lx=3, ly=2, n_up=2, n_down=4),
        HamiltonianConfig(
            lx=3, ly=2, n_up=5, n_down=5, periodic=False
        ),
        HamiltonianConfig(lx=3, ly=2, n_up=0, n_down=2),
        HamiltonianConfig(lx=3, ly=2, n_up=2, n_down=0),
        HamiltonianConfig(lx=3, ly=2, n_up=0, n_down=0),
    )
    for case_index, hcfg in enumerate(sector_cases):
        generator = torch.Generator().manual_seed(6100 + case_index)
        starts, labels = diverse_sector_configs(25, hcfg, device, generator)
        SectorValidator.validate(starts, hcfg.n_up, hcfg.n_down)
        up, down = SiteStateCodec.decode(starts)
        assert torch.all(up.sum(dim=1) == hcfg.n_up)
        assert torch.all(down.sum(dim=1) == hcfg.n_down)
        assert len(set(labels)) == 5
        # The deterministic modes must span the feasible doublon extremes.
        doublons = (up * down).sum(dim=1)
        minimum = max(0, hcfg.n_up + hcfg.n_down - hcfg.n_sites)
        maximum = min(hcfg.n_up, hcfg.n_down)
        assert int(doublons.min()) == minimum
        assert int(doublons.max()) == maximum

    hcfg = HamiltonianConfig(lx=2, ly=2, n_up=2, n_down=2)
    geometry = LatticeGeometry(hcfg)
    configs = enumerate_sector(hcfg, device)
    move_cache = ConnectedMoveCache(geometry, max_entries=128)
    mixture = ProposalMixture(
        geometry,
        move_cache,
        hop_weight=0.55,
        spin_exchange_weight=0.20,
        pair_weight=0.15,
        translation_weight=0.10,
    )
    for source in configs:
        row_sum = 0.0
        for target in configs:
            probability = mixture.transition_probability(source, target)
            assert probability >= 0
            row_sum += probability
            if probability > 0:
                reverse = mixture.transition_probability(target, source)
                assert reverse > 0
        assert math.isclose(row_sum, 1.0, abs_tol=1e-12), row_sum

    generator = torch.Generator().manual_seed(98765)
    source = configs[7]
    sampled_kernels = set()
    for _ in range(500):
        proposal = mixture.propose(source, generator)
        sampled_kernels.add(proposal.selected_kernel)
        SectorValidator.validate(proposal.new_config, hcfg.n_up, hcfg.n_down)
        forward = mixture.transition_probability(source, proposal.new_config)
        reverse = mixture.transition_probability(proposal.new_config, source)
        assert math.isclose(proposal.log_q_forward, math.log(forward), abs_tol=1e-14)
        assert math.isclose(proposal.log_q_reverse, math.log(reverse), abs_tol=1e-14)
    assert sampled_kernels == set(mixture.as_dict())

    vacuum_cfg = HamiltonianConfig(lx=2, ly=2, n_up=0, n_down=0)
    vacuum_geometry = LatticeGeometry(vacuum_cfg)
    vacuum = enumerate_sector(vacuum_cfg, device)[0]
    vacuum_mixture = ProposalMixture(
        vacuum_geometry,
        ConnectedMoveCache(vacuum_geometry),
        hop_weight=0.55,
        spin_exchange_weight=0.20,
        pair_weight=0.15,
        translation_weight=0.10,
    )
    assert vacuum_mixture.transition_probability(vacuum, vacuum) == 1.0
    vacuum_proposal = vacuum_mixture.propose(
        vacuum, torch.Generator().manual_seed(777)
    )
    assert vacuum_proposal.is_self_loop
    assert torch.equal(vacuum_proposal.new_config, vacuum)

    neel, _ = diverse_sector_configs(
        4, hcfg, device, torch.Generator().manual_seed(1234)
    )
    zero_doublon = None
    for config in neel:
        up, down = SiteStateCodec.decode(config)
        if int((up * down).sum()) == 0:
            zero_doublon = config
            break
    assert zero_doublon is not None
    spin_transitions = SpinExchangeKernel().primitive_transitions(zero_doublon)
    assert spin_transitions
    for candidate in spin_transitions:
        up, down = SiteStateCodec.decode(candidate)
        assert int((up * down).sum()) == 0
        SectorValidator.validate(candidate, hcfg.n_up, hcfg.n_down)


def test_physics_convention_matrix():
    cases = (
        HamiltonianConfig(
            lx=2, ly=1, n_up=1, n_down=1, U=0.0,
            periodic=True, twist_x=0.31,
        ),
        HamiltonianConfig(
            lx=2, ly=2, n_up=2, n_down=2, U=4.0,
            periodic=True, twist_x=0.2, twist_y=-0.1,
        ),
        HamiltonianConfig(
            lx=4, ly=2, n_up=1, n_down=1, U=-4.0,
            t_prime=-0.2, periodic=False,
        ),
    )
    for hcfg in cases:
        configs = enumerate_sector(hcfg, torch.device("cpu"))
        geometry = LatticeGeometry(hcfg)
        index = {tuple(config.tolist()): i for i, config in enumerate(configs)}
        matrix = torch.zeros((len(configs), len(configs)), dtype=torch.complex128)
        for row, config in enumerate(configs):
            diagonal, terms = connected_moves(config, geometry)
            matrix[row, row] += diagonal
            for term in terms:
                expected_sign = explicit_operator_sign(
                    config, term.spin, term.source, term.target
                )
                actual_sign = exact_fermion_hopping_sign(
                    config, term.spin, term.source, term.target
                )
                assert actual_sign == expected_sign
                matrix[row, index[tuple(term.new_config.tolist())]] += term.value
        assert torch.allclose(matrix, matrix.mH, atol=1e-11, rtol=1e-11)


def _translate_sites(values, geometry, dx, dy):
    translated = torch.empty_like(values)
    for source in range(geometry.n_sites):
        x, y = source % geometry.lx, source // geometry.lx
        target = geometry.site((x + dx) % geometry.lx, (y + dy) % geometry.ly)
        translated[:, target] = values[:, source]
    return translated


@torch.no_grad()
def test_geo_nsa_routing_and_symmetry_audit():
    with torch.random.fork_rng():
        torch.manual_seed(6006)
        hcfg = HamiltonianConfig(lx=8, ly=8, U=4.0, periodic=True)
        model = SamplerAwareNSANQS(
            hcfg,
            ModelConfig(
                embed_dim=8,
                num_heads=2,
                ffn_dim=16,
                nsa_layers=1,
                rank=2,
                selected_blocks=2,
            ),
        )
        generator = torch.Generator().manual_seed(7007)
        configs = random_sector_configs(
            2, hcfg, torch.device("cpu"), generator
        )
        dx, dy = 2, 0  # one full 2x2 block on the default 8x8 partition
        translated_configs = _translate_sites(configs, model.geometry, dx, dy)
        state = model.forward_local(configs)
        translated_state = model.forward_local(translated_configs)
        local_equivariance_error = float((
            translated_state.local_h
            - _translate_sites(state.local_h, model.geometry, dx, dy)
        ).abs().max())
        nsa_h, _, _, _ = model.nsa(state.local_h)
        translated_nsa_h, _, _, _ = model.nsa(translated_state.local_h)
        nsa_equivariance_error = float((
            translated_nsa_h
            - _translate_sites(nsa_h, model.geometry, dx, dy)
        ).abs().max())
        diagnostics = model.route_diagnostics()
        assert local_equivariance_error < 2e-6, local_equivariance_error
        assert nsa_equivariance_error < 2e-6, nsa_equivariance_error
        assert 0.0 <= diagnostics["route_entropy"] <= 1.0
        assert 0.0 < diagnostics["selected_block_coverage"] <= 1.0
        for layer in model.nsa.layers:
            assert layer.last_routes is not None
            assert int(layer.last_routes.min()) >= 0
            assert int(layer.last_routes.max()) < len(model.geometry.blocks)

        orbit = torch.cat([
            _translate_sites(configs[:1], model.geometry, shift_x, shift_y)
            for shift_x, shift_y in ((0, 0), (2, 0), (0, 2), (2, 2))
        ])
        orbit_log_psi = model.log_psi_full(orbit)
        finite = torch.isfinite(orbit_log_psi.real)
        assert bool(torch.all(finite))
        orbit_logabs_spread = float(
            orbit_log_psi.real.max() - orbit_log_psi.real.min()
        )
        return {
            "local_block_translation_max_abs_error": local_equivariance_error,
            "nsa_block_translation_max_abs_error": nsa_equivariance_error,
            "initial_full_logabs_orbit_spread_audit_only": orbit_logabs_spread,
            **diagnostics,
            "note": (
                "full-wavefunction orbit spread is an audit, not a zero-tolerance "
                "assertion, because a partially occupied degenerate free-Fermi "
                "reference need not be a translation eigenvector"
            ),
        }


@torch.no_grad()
def test_local_energy_unbiased(model, configs):
    chosen = max(configs, key=lambda c: len(connected_moves(c, model.geometry)[1]))
    exact_estimator = ControlVariateLocalEnergy(model, exact=True, seed=1)
    exact = exact_estimator.estimate(chosen.unsqueeze(0))[0]
    stochastic = ControlVariateLocalEnergy(
        model, residual_samples=4, exact=False, seed=2,
        audit_full_probability=0.0,
    )
    estimates = torch.stack([stochastic.estimate(chosen.unsqueeze(0))[0] for _ in range(160)])
    error = estimates.mean() - exact
    standard_error_real = estimates.real.std(unbiased=True) / math.sqrt(len(estimates))
    standard_error_imag = estimates.imag.std(unbiased=True) / math.sqrt(len(estimates))
    assert float(error.real.abs()) <= 6.0 * float(standard_error_real) + 2e-3, (
        error.real, standard_error_real
    )
    assert float(error.imag.abs()) <= 6.0 * float(standard_error_imag) + 2e-3, (
        error.imag, standard_error_imag
    )

    audited = ControlVariateLocalEnergy(
        model, residual_samples=4, exact=False, seed=5,
        audit_full_probability=1.0,
    )
    counter_start = audited.counter_snapshot()
    audited.estimate(configs[:8])
    interval = audited.interval_diagnostics(counter_start, sample_count=8)
    audit = audited.audit_summary_since()
    assert audit["audit_count"] == 8
    assert audit["audit_error_real_se"] is not None
    assert audit["audit_error_imag_se"] is not None
    assert audited.num_audit_full_ratios > 0
    assert interval["step_audits"] == 8
    assert 0.0 <= interval["step_exact_fallback_fraction"] <= 1.0
    recent = audited.recent_audit_report(max_records=8)
    assert recent["audit_records_in_window"] == 8
    assert 0 <= recent["usable_stochastic_audits"] <= 8


@torch.no_grad()
def test_local_energy_variance_scaling():
    with torch.random.fork_rng():
        torch.manual_seed(9182)
        hcfg = HamiltonianConfig(lx=4, ly=4, U=4.0, t_prime=-0.2)
        model = SamplerAwareNSANQS(
            hcfg,
            ModelConfig(embed_dim=16, num_heads=4, nsa_layers=1, rank=2),
        )
        perturb_nsa(model)
        generator = torch.Generator().manual_seed(44)
        calibration = random_sector_configs(
            64, hcfg, torch.device("cpu"), generator
        )
        model.calibrate_surrogate_floor(calibration, -40.0)
        config = calibration[0]
        assert len(connected_moves(config, model.geometry)[1]) > 48
        variances = []
        sample_counts = (8, 16, 32, 48)
        for residual_samples in sample_counts:
            estimator = ControlVariateLocalEnergy(
                model,
                residual_samples=residual_samples,
                exact=False,
                seed=2026,
                local_reference_min_logabs_margin=1e6,
                audit_full_probability=0.0,
            )
            estimates = torch.stack([
                estimator.estimate(config.unsqueeze(0))[0]
                for _ in range(300)
            ])
            variance = estimates.real.var(unbiased=True) + estimates.imag.var(unbiased=True)
            variances.append(float(variance))
            assert estimator.num_exact_fallbacks == 0
        assert all(
            later < earlier
            for earlier, later in zip(variances, variances[1:])
        ), variances
        slope = float(np.polyfit(
            np.log(np.asarray(sample_counts, dtype=np.float64)),
            np.log(np.asarray(variances, dtype=np.float64)),
            deg=1,
        )[0])
        assert -1.9 < slope < -0.7, (slope, variances)


@torch.no_grad()
def test_batched_local_energy_equivalence():
    with torch.random.fork_rng():
        torch.manual_seed(919)
        hcfg = HamiltonianConfig(lx=4, ly=4, U=4.0, t_prime=-0.2)
        model = SamplerAwareNSANQS(
            hcfg,
            ModelConfig(embed_dim=16, num_heads=4, nsa_layers=1, rank=2),
        )
        perturb_nsa(model)
        generator = torch.Generator().manual_seed(8)
        configs = random_sector_configs(
            16, hcfg, torch.device("cpu"), generator
        )
        model.calibrate_surrogate_floor(configs, -40.0)
        common = dict(
            residual_samples=8,
            seed=55,
            local_reference_min_logabs_margin=1e6,
            audit_full_probability=1.0,
        )
        sequential = ControlVariateLocalEnergy(
            model, batch_candidates=False, **common
        )
        batched = ControlVariateLocalEnergy(
            model, batch_candidates=True, **common
        )
        sequential_values = sequential.estimate(configs[:8])
        ledger = StepCostLedger(torch.device("cpu"))
        batched_values = batched.estimate(configs[:8], cost_ledger=ledger)
        assert torch.equal(sequential_values, batched_values)
        assert sequential.counter_snapshot() == batched.counter_snapshot()
        assert torch.equal(
            sequential.generator.get_state(), batched.generator.get_state()
        )
        assert torch.equal(
            sequential.audit_generator.get_state(),
            batched.audit_generator.get_state(),
        )
        assert sequential.audit_records == batched.audit_records
        costs = ledger.as_dict()
        assert costs["seconds"]["local_energy_total"] > 0
        assert costs["seconds"]["local_energy_baseline"] > 0
        assert costs["seconds"]["local_energy_residual"] > 0

        exact_sequential = ControlVariateLocalEnergy(
            model, exact=True, batch_candidates=False
        )
        exact_batched = ControlVariateLocalEnergy(
            model, exact=True, batch_candidates=True
        )
        assert torch.equal(
            exact_sequential.estimate(configs[:8]),
            exact_batched.estimate(configs[:8]),
        )
        assert (
            exact_sequential.counter_snapshot()
            == exact_batched.counter_snapshot()
        )


@torch.no_grad()
def test_split_full_matches_direct_determinant(model, configs):
    state = model.forward_local(configs)
    split_full, auxiliary = model.complete_with_nsa(state)
    _, _, _, c_nsa = model.nsa(state.local_h)
    # The oracle starts from the exact same production matrices and only
    # upcasts the determinant linear algebra.  This avoids comparing against a
    # second network forward while detecting both low-rank and c64 CUDA errors.
    direct_full = (
        state.c_local + c_nsa
        + stable_logdet(auxiliary["m_full_up"].to(torch.complex128))
        + stable_logdet(auxiliary["m_full_down"].to(torch.complex128))
        + state.basis
    )
    finite = torch.isfinite(split_full.real) & torch.isfinite(direct_full.real)
    assert torch.any(finite)
    relative_wavefunction = torch.exp(
        split_full[finite].to(torch.complex128) - direct_full[finite]
    )
    amplitude_error = (relative_wavefunction.abs() - 1.0).abs()
    phase_error = torch.angle(relative_wavefunction).abs()
    diagnostics = {
        "max_amplitude_error": float(amplitude_error.max()),
        "max_phase_error": float(phase_error.max()),
        "count_amplitude_over_3e-5": int((amplitude_error > 3e-5).sum()),
        "count_phase_over_3e-5": int((phase_error > 3e-5).sum()),
        "fallback_up": int(auxiliary["direct_fallback_up"].sum()),
        "fallback_down": int(auxiliary["direct_fallback_down"].sum()),
    }
    assert diagnostics["max_amplitude_error"] <= 3e-5, diagnostics
    assert diagnostics["max_phase_error"] <= 3e-5, diagnostics


@torch.no_grad()
def test_expensive_call_counter(model, device):
    sampler = DelayedAcceptanceSampler(
        model, SamplerConfig(num_chains=4, warmup_sweeps=0, seed=44), device
    )
    sampler.stats.reset()
    nsa_config_evals = 0

    def count_configs(_module, inputs, _output):
        nonlocal nsa_config_evals
        nsa_config_evals += len(inputs[0])

    hook = model.nsa.register_forward_hook(count_configs)
    sampler.sweep(proposals_per_sweep=1)
    hook.remove()
    assert nsa_config_evals == sampler.stats.full_nsa_evals


def test_chain_statistics():
    generator = np.random.default_rng(20260717)
    iid = generator.normal(size=(4, 4096))
    iid_diagnostics = diagnose_chain_observable(iid, min_draws=32)
    assert iid_diagnostics.status == "ok"
    assert 0.8 <= iid_diagnostics.iact <= 1.4, iid_diagnostics
    assert iid_diagnostics.ess >= 0.7 * iid.size, iid_diagnostics
    assert iid_diagnostics.split_rhat < 1.02, iid_diagnostics

    shifted_diagnostics = diagnose_chain_observable(iid + 1e9, min_draws=32)
    assert shifted_diagnostics.status == "ok"
    assert math.isclose(
        shifted_diagnostics.iact, iid_diagnostics.iact, rel_tol=2e-3
    ), (iid_diagnostics, shifted_diagnostics)
    assert math.isclose(
        shifted_diagnostics.split_rhat, iid_diagnostics.split_rhat, rel_tol=2e-3
    ), (iid_diagnostics, shifted_diagnostics)

    phi = 0.8
    ar1 = np.empty((4, 5000), dtype=np.float64)
    noise = generator.normal(scale=math.sqrt(1.0 - phi * phi), size=ar1.shape)
    ar1[:, 0] = noise[:, 0]
    for draw in range(1, ar1.shape[1]):
        ar1[:, draw] = phi * ar1[:, draw - 1] + noise[:, draw]
    ar1 = ar1[:, 1000:]
    ar1_diagnostics = diagnose_chain_observable(ar1, min_draws=32)
    assert ar1_diagnostics.status == "ok"
    assert 5.0 <= ar1_diagnostics.iact <= 15.0, ar1_diagnostics
    assert ar1_diagnostics.ess < 0.25 * ar1.size, ar1_diagnostics
    assert ar1_diagnostics.split_rhat < 1.03, ar1_diagnostics

    separated = generator.normal(size=(4, 1024)) + np.array([-4.0, -4.0, 4.0, 4.0])[:, None]
    separated_diagnostics = diagnose_chain_observable(separated, min_draws=32)
    assert separated_diagnostics.status == "ok"
    assert separated_diagnostics.split_rhat > 1.1, separated_diagnostics
    assert separated_diagnostics.ess <= 2 * separated.shape[0], separated_diagnostics

    constant = diagnose_chain_observable(np.ones((4, 64)), min_draws=32)
    assert constant.status == "constant_trace"
    assert constant.ess is None and constant.split_rhat is None

    stuck = np.repeat(np.arange(4, dtype=np.float64)[:, None], 64, axis=1)
    stuck_diagnostics = diagnose_chain_observable(stuck, min_draws=32)
    assert stuck_diagnostics.status == "chains_stuck_at_different_values"
    assert not stuck_diagnostics.estimate_available

    short = diagnose_chain_observable(iid[:, :16], min_draws=32)
    assert short.status == "insufficient_draws"
    assert short.ess is None and short.split_rhat is None

    nonfinite = iid[:, :64].copy()
    nonfinite[0, 0] = np.nan
    nonfinite_diagnostics = diagnose_chain_observable(nonfinite, min_draws=32)
    assert nonfinite_diagnostics.status == "nonfinite_trace"


def test_tempering_ratios_and_bounded_recovery(model, device):
    assert recovery_hard_sweep_limit(128, 16, 3) == 160
    assert recovery_hard_sweep_limit(8, 1, 1) == 8
    assert TrainingConfig(
        steps=1200, max_steps=1400, stage3_min_steps=200
    ).absolute_max_steps == 1600
    beta = torch.tensor([1.0, 0.7, 0.25], device=device)
    surrogate_delta = torch.tensor([0.4, -0.2, 1.1], device=device)
    target_delta = torch.tensor([-0.1, 0.8, 0.3], device=device)
    proposal_log_ratio = torch.tensor([0.3, -0.4, 0.2], device=device)
    stage1 = tempered_stage1_log_ratio(
        beta, surrogate_delta, proposal_log_ratio
    )
    stage2 = tempered_stage2_log_ratio(
        beta, surrogate_delta, target_delta
    )
    assert torch.allclose(
        stage1 + stage2,
        beta * target_delta + proposal_log_ratio,
        atol=1e-7,
        rtol=1e-7,
    )
    # Reversing both temperatures and states must negate the exchange ratio.
    left_log_density = torch.tensor(-3.0, device=device)
    right_log_density = torch.tensor(2.0, device=device)
    forward = replica_exchange_log_ratio(
        1.0, 0.5, left_log_density, right_log_density
    )
    reverse = replica_exchange_log_ratio(
        1.0, 0.5, right_log_density, left_log_density
    )
    assert torch.allclose(forward, -reverse)

    sampler = DelayedAcceptanceSampler(
        model,
        SamplerConfig(
            num_chains=4,
            warmup_sweeps=0,
            seed=2026,
            target_probe_ess_fraction=1e-6,
            target_probe_rhat=10.0,
            mixing_recovery_window_sweeps=8,
            mixing_recovery_max_sweeps=8,
            mixing_recovery_check_interval_sweeps=1,
            mixing_recovery_patience=1,
            parallel_tempering_betas=(1.0, 0.5),
        ),
        device,
    )
    report = sampler.run_parallel_tempering_convergence()
    assert report["recovery"]["mode"] == "parallel_tempering"
    assert report["recovery"]["completed_sweeps"] == 8
    assert report["trace_unit"] == "one_beta1_complete_sweep_per_chain"
    assert len(report["acceptance"]["per_chain"]) == 4
    assert len(report["recovery"]["swap_pairs"]) == 1
    assert report["recovery"]["swap_pairs"][0]["attempts"] > 0
    SectorValidator.validate(
        sampler.current_configs(), model.hcfg.n_up, model.hcfg.n_down
    )

    synthetic = _synthetic_probe(
        ess_fraction=0.10, rhat=1.01, rounds_per_sweep=16
    )
    synthetic["ess_fraction_scale"] = 1.0
    no_round_rescaling = _make_controller(initial=1).observe_probe(synthetic)
    assert no_round_rescaling["reason"] == "mixing_target_not_met"
    assert math.isclose(
        no_round_rescaling["worst_sweep_scale_ess_fraction"], 0.10
    )


def _synthetic_probe(
    *, ess_fraction=0.5, rhat=1.01, available=True, rounds_per_sweep=1
):
    row = {
        "chains": 4,
        "draws_per_chain": 100,
        "ess": 400.0 * ess_fraction,
        "split_rhat": rhat,
        "estimate_available": available,
        "status": "ok" if available else "insufficient_draws",
    }
    return {
        "proposal_rounds_per_sweep": rounds_per_sweep,
        "observables": {"test_observable": row},
    }


def _make_controller(initial=1, maximum=8, patience=2, enabled=True):
    return AdaptiveSweepController(
        enabled=enabled,
        initial_sweeps=initial,
        min_sweeps=1,
        max_sweeps=maximum,
        target_ess_fraction=0.30,
        target_rhat=1.05,
        decrease_patience=patience,
        drift_tolerance=0.5,
        reweighting_ess_threshold=0.8,
    )


def test_parameter_drift_and_adaptive_controller():
    old = np.asarray([0.0, 1.0, -2.0, 3.0], dtype=np.complex128)
    normalization_only = compute_parameter_drift(old, old + (500.0 + 2.0j))
    assert normalization_only.status == "ok"
    assert normalization_only.centered_abs_max < 1e-12
    assert math.isclose(normalization_only.reweighting_ess_fraction, 1.0)

    changed = compute_parameter_drift(
        old, old + np.asarray([0.0, 0.0, 2.0, 2.0])
    )
    assert changed.centered_abs_p90 > 1.0
    assert changed.reweighting_ess_fraction < 0.6
    nonfinite = compute_parameter_drift(old, old + np.asarray([0.0, np.nan, 0.0, 0.0]))
    assert not nonfinite.finite

    controller = _make_controller(initial=1)
    severe = controller.observe_probe(_synthetic_probe(ess_fraction=0.05, rhat=1.3))
    assert severe["reason"] == "severe_mixing_failure"
    assert severe["next_sweeps_between"] == 2
    unavailable = controller.observe_probe(_synthetic_probe(available=False))
    assert unavailable["next_sweeps_between"] == 3

    sweep_scaled = _make_controller(initial=1)
    sweep_scaled_report = sweep_scaled.observe_probe(
        _synthetic_probe(ess_fraction=0.10, rhat=1.01, rounds_per_sweep=8)
    )
    assert sweep_scaled_report["reason"] == "good_mixing_waiting_for_hysteresis"
    assert math.isclose(
        sweep_scaled_report["worst_sweep_scale_ess_fraction"], 0.8
    )

    decreasing = _make_controller(initial=3, patience=2)
    first_good = decreasing.observe_probe(_synthetic_probe())
    second_good = decreasing.observe_probe(_synthetic_probe())
    assert first_good["next_sweeps_between"] == 3
    assert second_good["next_sweeps_between"] == 2

    saturated = _make_controller(initial=2, maximum=2)
    reports = [
        saturated.observe_probe(_synthetic_probe(ess_fraction=0.01, rhat=1.5))
        for _ in range(3)
    ]
    assert reports[-1]["saturated_bad_probe_streak"] == 3
    assert reports[-1]["saturated_unresolved"]

    disabled = _make_controller(initial=2, maximum=4, enabled=False)
    disabled_report = disabled.observe_probe(
        _synthetic_probe(ess_fraction=0.01, rhat=2.0)
    )
    assert disabled_report["next_sweeps_between"] == 2


def test_adaptive_residual_controller():
    parameters = dict(
        enabled=True,
        initial_samples=16,
        min_samples=4,
        max_samples=64,
        allowed_noise_fraction=0.25,
        absolute_noise_tolerance=1e-3,
        min_audits=8,
        audit_window=16,
        decrease_patience=2,
        exact_threshold_fraction=0.5,
    )
    controller = AdaptiveResidualController(**parameters)
    insufficient = controller.observe(
        {
            "usable_stochastic_audits": 7,
            "noise_constant_estimate": 100.0,
            "exact_energy_real_variance": 10.0,
        },
        typical_connected_terms=200,
    )
    assert insufficient["reason"] == "insufficient_residual_audits"
    high = controller.observe(
        {
            "usable_stochastic_audits": 16,
            "noise_constant_estimate": 160.0,
            "exact_energy_real_variance": 10.0,
        },
        typical_connected_terms=200,
    )
    assert high["reason"] == "residual_noise_high_increase_k"
    assert controller.current_samples == 64
    low_report = {
        "usable_stochastic_audits": 16,
        "noise_constant_estimate": 0.1,
        "exact_energy_real_variance": 10.0,
    }
    waiting = controller.observe(low_report, typical_connected_terms=200)
    assert waiting["reason"] == "low_residual_noise_waiting_for_hysteresis"
    decreased = controller.observe(low_report, typical_connected_terms=200)
    assert decreased["reason"] == "sustained_low_residual_noise_decrease_k"
    assert controller.current_samples == 32

    restored = AdaptiveResidualController(**parameters)
    restored.load_state_dict(controller.state_dict())
    assert restored.state_dict() == controller.state_dict()

    exact = AdaptiveResidualController(**parameters)
    exact_report = exact.observe(
        {
            "usable_stochastic_audits": 16,
            "noise_constant_estimate": 1000.0,
            "exact_energy_real_variance": 1.0,
        },
        typical_connected_terms=40,
    )
    assert exact_report["reason"] == "required_k_exceeds_exact_cost_threshold"
    assert exact.force_exact


def _healthy_gate_probe(parameter_version=7):
    observable = {
        "chains": 4,
        "draws_per_chain": 100,
        "ess": 400.0,
        "split_rhat": 1.01,
        "estimate_available": True,
        "status": "ok",
    }
    return {
        "parameter_version": parameter_version,
        "proposal_rounds_per_sweep": 1,
        "observables": {"energy_proxy": observable},
        "acceptance": {
            "per_chain": [
                {"chain_id": chain, "overall_acceptance": 0.5}
                for chain in range(4)
            ]
        },
    }


def _stage_rows(stage, energy_center, variance_center, count=20):
    return [
        {
            "stage": stage,
            "energy": energy_center + (0.01 if index % 2 else -0.01),
            "variance": variance_center + (0.005 if index % 2 else -0.005),
            "route_entropy": 0.5,
            "selected_block_coverage": 0.5,
        }
        for index in range(count)
    ]


class _GateAuditStub:
    def audit_summary_since(self, _snapshot):
        return {
            "audit_count": 10,
            "audit_error_real_mean": 0.0,
            "audit_error_real_se": 0.01,
            "audit_error_imag_mean": 0.0,
            "audit_error_imag_se": 0.01,
        }


def test_physics_stage_gates():
    sampler_cfg = SamplerConfig(num_chains=4)
    training_cfg = TrainingConfig(
        steps=100,
        batch_size=4,
        stage_gate_window=20,
        stage1_max_variance_per_site=1.0,
        min_stage_gate_audits=10,
    )
    sampler = SimpleNamespace(stats=SimpleNamespace(
        chain_resets=0,
        proposals=1000,
        self_loops=0,
        full_nsa_evals=400,
    ))
    stage1_history = _stage_rows(1, -10.0, 0.5)
    stage1_gate = evaluate_stage1_gate(
        stage1_history,
        sampler,
        0,
        _healthy_gate_probe(),
        0,
        7,
        16,
        sampler_cfg,
        training_cfg,
    )
    assert stage1_gate["passed"], stage1_gate

    trending = _stage_rows(1, -10.0, 0.5)
    for index, row in enumerate(trending):
        row["energy"] = -10.0 - 0.1 * index
    trending_gate = evaluate_stage1_gate(
        trending, sampler, 0, _healthy_gate_probe(), 0, 7, 16,
        sampler_cfg, training_cfg,
    )
    assert not trending_gate["passed"]
    assert "energy_stable" in trending_gate["blocking_criteria"]

    stale_gate = evaluate_stage1_gate(
        stage1_history, sampler, 0, _healthy_gate_probe(parameter_version=6),
        0, 7, 16, sampler_cfg, training_cfg,
    )
    assert not stale_gate["passed"]
    assert "stale_parameter_version" in stale_gate["unavailable_sampler_evidence"]

    stage1_reference = summarize_rows(stage1_history)
    stage2_start = {"proposals": 0, "self_loops": 0, "full_nsa_evals": 0}
    regressing_variance = _stage_rows(2, -11.0, 2.0)
    unsafe_stage2 = evaluate_stage2_gate(
        stage1_reference,
        regressing_variance,
        sampler,
        stage2_start,
        _GateAuditStub(),
        {},
        _healthy_gate_probe(),
        0,
        7,
        0,
        True,
        sampler_cfg,
        training_cfg,
    )
    assert unsafe_stage2["improvement_ok"]
    assert not unsafe_stage2["no_significant_regression"]
    assert not unsafe_stage2["passed"]

    improving = _stage_rows(2, -11.0, 0.4)
    safe_stage2 = evaluate_stage2_gate(
        stage1_reference,
        improving,
        sampler,
        stage2_start,
        _GateAuditStub(),
        {},
        _healthy_gate_probe(),
        0,
        7,
        0,
        True,
        sampler_cfg,
        training_cfg,
    )
    assert safe_stage2["passed"], safe_stage2
    incomplete_exact = evaluate_stage2_gate(
        stage1_reference,
        improving,
        sampler,
        stage2_start,
        _GateAuditStub(),
        {},
        _healthy_gate_probe(),
        0,
        7,
        0,
        False,
        sampler_cfg,
        training_cfg,
    )
    assert not incomplete_exact["passed"]
    assert "exact_window_completed" in incomplete_exact["blocking_criteria"]

    missing_variance = _stage_rows(1, -10.0, 0.5)
    for row in missing_variance:
        row["variance"] = None
        row["physical_variance_available"] = False
    missing_variance_gate = evaluate_stage1_gate(
        missing_variance,
        sampler,
        0,
        _healthy_gate_probe(),
        0,
        7,
        16,
        sampler_cfg,
        training_cfg,
    )
    assert not missing_variance_gate["passed"]
    assert "physical_variance_evidence" in (
        missing_variance_gate["blocking_criteria"]
    )


def test_production_run_qualification():
    assert gate_requires_sampler_recovery({
        "passed": False,
        "blocking_criteria": ["energy_stable", "sampler_health_ok"],
    })
    assert not gate_requires_sampler_recovery({
        "passed": False,
        "blocking_criteria": ["energy_stable"],
    })
    training_cfg = TrainingConfig(stage3_min_steps=1)
    final_variance = {
        "physical_variance_available": True,
        "physical_variance_estimate": 0.2,
    }
    final_energy = {"energy": -10.0, "energy_standard_error": 0.1}
    healthy_history = [{
        "stage": 3,
        "batch_energy_finite": True,
        "optimizer_stability": {"optimizer_stability_saturated": False},
        "residual_adaptation": {"saturated_unresolved": False},
        "stochastic_gradient_authorized": False,
    }]
    passed_gate = {"passed": True}
    qualified = build_run_status(
        completed_steps=200,
        target_steps=200,
        current_stage=3,
        training_cfg=training_cfg,
        latest_stage1_gate=passed_gate,
        latest_stage2_gate=passed_gate,
        history=healthy_history,
        preflight_verified=True,
        final_sampler_health={"sampler_health_ok": True},
        final_sampling_adaptation={"saturated_unresolved": False},
        final_fixed_target_energy=final_energy,
        final_physical_variance=final_variance,
    )
    assert qualified["optimization_qualified"]
    assert not qualified["production_qualified"]
    assert qualified["production_blocking_reasons"] == [
        "formal_frozen_evaluation_pending"
    ]
    assert qualified["blocking_reasons"] == []

    short_stage3 = build_run_status(
        completed_steps=200,
        target_steps=200,
        current_stage=3,
        training_cfg=TrainingConfig(stage3_min_steps=2),
        latest_stage1_gate=passed_gate,
        latest_stage2_gate=passed_gate,
        history=healthy_history,
        preflight_verified=True,
        final_sampler_health={"sampler_health_ok": True},
        final_sampling_adaptation={"saturated_unresolved": False},
        final_fixed_target_energy=final_energy,
        final_physical_variance=final_variance,
    )
    assert not short_stage3["optimization_qualified"]
    assert "stage3_min_steps_not_completed" in short_stage3["blocking_reasons"]

    missing_final_probe = build_run_status(
        completed_steps=200,
        target_steps=200,
        current_stage=3,
        training_cfg=training_cfg,
        latest_stage1_gate=passed_gate,
        latest_stage2_gate=passed_gate,
        history=healthy_history,
        preflight_verified=True,
        final_fixed_target_energy=final_energy,
        final_physical_variance=final_variance,
    )
    assert not missing_final_probe["optimization_qualified"]
    assert "final_fixed_target_sampler_health_not_verified" in (
        missing_final_probe["blocking_reasons"]
    )

    unhealthy_sampler = build_run_status(
        completed_steps=200,
        target_steps=200,
        current_stage=3,
        training_cfg=training_cfg,
        latest_stage1_gate=passed_gate,
        latest_stage2_gate=passed_gate,
        history=healthy_history,
        preflight_verified=True,
        final_sampler_health={"sampler_health_ok": False},
        final_sampling_adaptation={"saturated_unresolved": True},
        final_fixed_target_energy=final_energy,
        final_physical_variance=final_variance,
    )
    assert not unhealthy_sampler["optimization_qualified"]
    assert "final_fixed_target_sampler_health_failed" in (
        unhealthy_sampler["blocking_reasons"]
    )
    assert "final_adaptive_sampling_saturated_unresolved" in (
        unhealthy_sampler["blocking_reasons"]
    )

    missing_variance = build_run_status(
        completed_steps=200,
        target_steps=200,
        current_stage=3,
        training_cfg=training_cfg,
        latest_stage1_gate=passed_gate,
        latest_stage2_gate=passed_gate,
        history=healthy_history,
        preflight_verified=True,
        final_sampler_health={"sampler_health_ok": True},
        final_fixed_target_energy=final_energy,
    )
    assert not missing_variance["optimization_qualified"]
    assert "final_physical_variance_not_measured" in (
        missing_variance["blocking_reasons"]
    )

    stochastic_history = [
        {**healthy_history[0], "stochastic_gradient_authorized": True}
    ]
    missing_gradient_audit = build_run_status(
        completed_steps=200,
        target_steps=200,
        current_stage=3,
        training_cfg=training_cfg,
        latest_stage1_gate=passed_gate,
        latest_stage2_gate=passed_gate,
        history=stochastic_history,
        preflight_verified=True,
        final_sampler_health={"sampler_health_ok": True},
        final_fixed_target_energy=final_energy,
        final_physical_variance=final_variance,
    )
    assert "stochastic_gradient_audit_failed_or_missing" in (
        missing_gradient_audit["blocking_reasons"]
    )
    audited_history = [{
        **stochastic_history[0],
        "step": 10,
        "stage": 3,
        "residual_samples": 32,
        "gradient_audit_controller": {
            "required": True,
            "last_audit_step": 10,
            "max_age_steps": 20,
            "last_report": {
                "passed": True,
                "stage": 3,
                "residual_samples": 32,
            },
        },
    }]
    audited = build_run_status(
        completed_steps=200,
        target_steps=200,
        current_stage=3,
        training_cfg=training_cfg,
        latest_stage1_gate=passed_gate,
        latest_stage2_gate=passed_gate,
        history=audited_history,
        preflight_verified=True,
        final_sampler_health={"sampler_health_ok": True},
        final_fixed_target_energy=final_energy,
        final_physical_variance=final_variance,
        gradient_audit_state={"last_report": {"passed": False}},
    )
    assert audited["optimization_qualified"], audited
    assert not audited["production_qualified"]
    assert audited["stochastic_gradient_evidence"][
        "all_authorized_steps_audited"
    ]


def test_formal_frozen_evaluation_qualification():
    assert parse_evaluation_seeds("101,202,303") == [101, 202, 303]
    try:
        parse_evaluation_seeds("101,101,303")
    except ValueError as error:
        assert "unique RNG streams" in str(error)
    else:
        raise AssertionError("duplicate CLI evaluation seeds must be rejected")
    try:
        parse_evaluation_seeds("101,4294967397,8589934693")
    except ValueError as error:
        assert "collision-safe range" in str(error)
    else:
        raise AssertionError("aliased CPU RNG seeds must be rejected")
    formal_policy = {
        "min_seed_count": 3,
        "min_retained_draws": 256,
        "min_ess_fraction": 0.30,
        "max_split_rhat": 1.05,
        "min_chain_acceptance": 0.05,
        "max_chain_acceptance": 0.95,
        "max_abs_imaginary_energy": 1e-4,
        "imaginary_energy_confidence_sigma": 3.0,
        "max_imaginary_energy_standard_error": 5e-3,
    }
    validate_formal_frozen_policy(**formal_policy)
    for weakened in (
        {"max_imaginary_energy_standard_error": 1.0},
        {"imaginary_energy_confidence_sigma": 4.0},
        {"min_ess_fraction": 0.1},
        {"max_split_rhat": float("nan")},
    ):
        try:
            validate_formal_frozen_policy(**{**formal_policy, **weakened})
        except ValueError:
            pass
        else:
            raise AssertionError(
                f"weakened formal frozen policy must fail: {weakened}"
            )
    diagnostic_row = {
        "estimate_available": True,
        "chains": 4,
        "draws_per_chain": 256,
        "ess": 512.0,
        "split_rhat": 1.01,
    }
    diagnostics = {
        name: dict(diagnostic_row)
        for name in (
            "energy_real",
            "energy_imag",
            "log_probability",
            "doublon_count",
            "staggered_spin",
        )
    }
    sampler = {
        "chain_acceptance_min": 0.2,
        "chain_acceptance_max": 0.6,
        "chains_without_legal_proposals": [],
        "chains_without_accepts": [],
    }
    reports = [{
        "seed": seed,
        "retained_draws_per_chain": 256,
        "trainable_parameters_unchanged": True,
        "target_wavefunction_unchanged": True,
        "fixed_target_convergence_verified": True,
        "imaginary_energy_mean": 1e-3,
        "imaginary_energy_estimator_variance": 5.12e-4,
        "imaginary_energy_ess": 512.0,
        "imaginary_energy_mc_standard_error": 1e-3,
        "physical_variance_available": True,
        "physical_variance_estimate": 0.2,
        "diagnostics": diagnostics,
        "sampler": sampler,
    } for seed in (101, 202, 303)]
    combined = {
        "independent_seed_count": 3,
        "retained_draws_per_chain": 256,
        "energy": -10.0,
        "energy_mc_standard_error": 0.02,
        "physical_variance_available": True,
        "physical_variance_estimate": 0.2,
        "imaginary_energy_mean": 1e-3,
        "imaginary_energy_estimator_variance": 5.12e-4,
        "imaginary_energy_ess": 512.0,
        "imaginary_energy_mc_standard_error": 1e-3,
        "diagnostics": diagnostics,
    }
    qualified = qualify_frozen_evaluation(
        reports,
        combined,
        optimization_qualified=True,
        source_identity_verified=True,
        min_seed_count=3,
        min_retained_draws=256,
        min_ess_fraction=0.3,
        max_split_rhat=1.05,
        min_chain_acceptance=0.05,
        max_chain_acceptance=0.95,
        max_abs_imaginary_energy=1e-4,
        imaginary_energy_confidence_sigma=3.0,
    )
    assert qualified["production_qualified"], qualified
    duplicated_reports = [dict(reports[0]), dict(reports[0]), dict(reports[2])]
    duplicated = qualify_frozen_evaluation(
        duplicated_reports,
        combined,
        optimization_qualified=True,
        source_identity_verified=True,
        min_seed_count=3,
        min_retained_draws=256,
        min_ess_fraction=0.3,
        max_split_rhat=1.05,
        min_chain_acceptance=0.05,
        max_chain_acceptance=0.95,
        max_abs_imaginary_energy=1e-4,
    )
    assert not duplicated["production_qualified"]
    assert "evaluation_seed_identity_invalid" in duplicated["blocking_reasons"]
    aliased_reports = [
        {**reports[0], "seed": 101},
        {**reports[1], "seed": 101 + 2**32},
        {**reports[2], "seed": 101 + 2 * 2**32},
    ]
    aliased = qualify_frozen_evaluation(
        aliased_reports,
        combined,
        optimization_qualified=True,
        source_identity_verified=True,
        min_seed_count=3,
        min_retained_draws=256,
        min_ess_fraction=0.3,
        max_split_rhat=1.05,
        min_chain_acceptance=0.05,
        max_chain_acceptance=0.95,
        max_abs_imaginary_energy=1e-4,
    )
    assert not aliased["production_qualified"]
    assert "evaluation_seed_identity_invalid" in aliased["blocking_reasons"]
    failed = qualify_frozen_evaluation(
        reports,
        {**combined, "diagnostics": {
            **diagnostics,
            "energy_real": {**diagnostic_row, "split_rhat": 1.2},
        }},
        optimization_qualified=True,
        source_identity_verified=True,
        min_seed_count=3,
        min_retained_draws=256,
        min_ess_fraction=0.3,
        max_split_rhat=1.05,
        min_chain_acceptance=0.05,
        max_chain_acceptance=0.95,
        max_abs_imaginary_energy=1e-4,
        imaginary_energy_confidence_sigma=3.0,
    )
    assert not failed["production_qualified"]
    assert "combined:energy_real:split_rhat_above_threshold" in (
        failed["blocking_reasons"]
    )
    imaginary_failed_reports = [dict(row) for row in reports]
    imaginary_failed_reports[0]["imaginary_energy_mean"] = 3.11e-3
    imaginary_failed = qualify_frozen_evaluation(
        imaginary_failed_reports,
        combined,
        optimization_qualified=True,
        source_identity_verified=True,
        min_seed_count=3,
        min_retained_draws=256,
        min_ess_fraction=0.3,
        max_split_rhat=1.05,
        min_chain_acceptance=0.05,
        max_chain_acceptance=0.95,
        max_abs_imaginary_energy=1e-4,
        imaginary_energy_confidence_sigma=3.0,
    )
    assert not imaginary_failed["production_qualified"]
    assert "seed_101:imaginary_energy:statistically_nonzero" in (
        imaginary_failed["blocking_reasons"]
    )
    imaginary_passed_reports = [dict(row) for row in reports]
    imaginary_passed_reports[0]["imaginary_energy_mean"] = 3.09e-3
    imaginary_passed = qualify_frozen_evaluation(
        imaginary_passed_reports,
        combined,
        optimization_qualified=True,
        source_identity_verified=True,
        min_seed_count=3,
        min_retained_draws=256,
        min_ess_fraction=0.3,
        max_split_rhat=1.05,
        min_chain_acceptance=0.05,
        max_chain_acceptance=0.95,
        max_abs_imaginary_energy=1e-4,
        imaginary_energy_confidence_sigma=3.0,
    )
    assert imaginary_passed["production_qualified"], imaginary_passed
    high_noise_reports = [dict(row) for row in reports]
    high_noise_reports[0]["imaginary_energy_mean"] = 1.0
    high_noise_reports[0]["imaginary_energy_estimator_variance"] = 512.0
    high_noise_reports[0]["imaginary_energy_mc_standard_error"] = 1.0
    high_noise = qualify_frozen_evaluation(
        high_noise_reports,
        combined,
        optimization_qualified=True,
        source_identity_verified=True,
        min_seed_count=3,
        min_retained_draws=256,
        min_ess_fraction=0.3,
        max_split_rhat=1.05,
        min_chain_acceptance=0.05,
        max_chain_acceptance=0.95,
        max_abs_imaginary_energy=1e-4,
        imaginary_energy_confidence_sigma=3.0,
        max_imaginary_energy_standard_error=5e-3,
    )
    assert not high_noise["production_qualified"]
    assert "seed_101:imaginary_energy:standard_error_above_threshold" in (
        high_noise["blocking_reasons"]
    )
    malformed_constant_reports = [dict(row) for row in reports]
    malformed_constant_reports[0]["diagnostics"] = {
        **diagnostics,
        "energy_imag": {
            **diagnostic_row,
            "estimate_available": False,
            "status": "constant_trace",
            "draws_per_chain": 1,
        },
    }
    malformed_constant_reports[0]["imaginary_energy_mean"] = 0.0
    malformed_constant = qualify_frozen_evaluation(
        malformed_constant_reports,
        combined,
        optimization_qualified=True,
        source_identity_verified=True,
        min_seed_count=3,
        min_retained_draws=256,
        min_ess_fraction=0.3,
        max_split_rhat=1.05,
        min_chain_acceptance=0.05,
        max_chain_acceptance=0.95,
        max_abs_imaginary_energy=1e-4,
    )
    assert not malformed_constant["production_qualified"]
    assert (
        "seed_101:imaginary_energy:constant_trace_sampling_malformed"
        in malformed_constant["blocking_reasons"]
    )
    try:
        qualify_frozen_evaluation(
            reports,
            combined,
            optimization_qualified=True,
            source_identity_verified=True,
            min_seed_count=3,
            min_retained_draws=256,
            min_ess_fraction=0.3,
            max_split_rhat=1.05,
            min_chain_acceptance=0.05,
            max_chain_acceptance=0.95,
            max_abs_imaginary_energy=1e-4,
            imaginary_energy_confidence_sigma=float("nan"),
        )
    except ValueError:
        pass
    else:
        raise AssertionError("nonfinite imaginary confidence must fail closed")


def test_paired_nsa_evidence_contract():
    source_hash = "b" * 64
    checkpoint_hash = "a" * 64
    diagnostic = {
        "estimate_available": True,
        "chains": 64,
        "draws_per_chain": 512,
        "ess": 24_576.0,
        "split_rhat": 1.01,
    }

    def report(variant, energy, variance, *, delta=0.0):
        rows = []
        for seed in (101, 202, 303):
            rows.append({
                "seed": seed,
                "parameter_version": 100 if variant == "full_nsa" else 101,
                "trainable_parameters_unchanged": True,
                "target_wavefunction_unchanged": True,
                "fixed_target_convergence_verified": True,
                "num_chains": 64,
                "warmup_sweeps": 100,
                "retained_draws_per_chain": 512,
                "sweeps_between_retained_draws": 2,
                "local_energy_mode": "exact",
                "sample_count": 32_768,
                "energy": energy + delta * (seed - 202) / 101.0,
                "energy_estimator_variance": 0.008**2 * 24_576.0,
                "energy_mc_standard_error": 0.008,
                "imaginary_energy_mean": 0.0,
                "imaginary_energy_estimator_variance": 1e-6,
                "imaginary_energy_ess": 24_576.0,
                "imaginary_energy_mc_standard_error": math.sqrt(
                    1e-6 / 24_576.0
                ),
                "physical_variance_available": True,
                "physical_variance_estimate": variance,
                "physical_variance_raw": variance,
                "finite": True,
                "sampler": {
                    "chain_acceptance_min": 0.25,
                    "chain_acceptance_max": 0.45,
                    "chains_without_legal_proposals": [],
                    "chains_without_accepts": [],
                },
                "diagnostics": {
                    name: dict(diagnostic)
                    for name in (
                        "energy_real", "log_probability",
                        "doublon_count", "staggered_spin", "energy_imag",
                    )
                },
            })
        return {
            "target_variant": variant,
            "diagnostic_only": True,
            "frozen_parameters_verified": True,
            "checkpoint": "/frozen/checkpoint.pt",
            "checkpoint_sha256": checkpoint_hash,
            "checkpoint_completed_steps": 1400,
            "training_seed": 42,
            "parameter_version": 100 if variant == "full_nsa" else 101,
            "checkpoint_source_sha256": source_hash,
            "evaluation_source_sha256": source_hash,
            "evaluation_seeds": [101, 202, 303],
            "provenance": {
                "release": {"release_id": "test-release"},
                "physics_sha256": "e" * 64,
                "experiment_contract_sha256": "f" * 64,
            },
            "target_derivation": (
                None if variant == "full_nsa" else {
                    "parent_parameter_version": 100,
                    "local_and_reference_parameters_unchanged": True,
                    "exact_local_target_path_enabled": True,
                }
            ),
            "seed_reports": rows,
            "combined": {
                "independent_seed_count": 3,
                "combined_chain_count": 192,
                "retained_draws_per_chain": 512,
                "sample_count": 98_304,
                "energy": energy,
                "energy_estimator_variance": 0.005**2 * 73_728.0,
                "energy_mc_standard_error": 0.005,
                "imaginary_energy_mean": 0.0,
                "imaginary_energy_estimator_variance": 1e-6,
                "imaginary_energy_ess": 73_728.0,
                "imaginary_energy_mc_standard_error": math.sqrt(
                    1e-6 / 73_728.0
                ),
                "physical_variance_available": True,
                "physical_variance_estimate": variance,
                "physical_variance_raw": variance,
                "finite": True,
                "diagnostics": {
                    name: {
                        **diagnostic,
                        "chains": 192,
                        "ess": 73_728.0,
                    }
                    for name in (
                        "energy_real", "log_probability",
                        "doublon_count", "staggered_spin", "energy_imag",
                    )
                },
            },
        }

    full = report("full_nsa", -11.12, 2.3, delta=0.001)
    ablated = report("nsa_residual_ablated", -11.08, 2.5, delta=-0.001)
    evidence = build_paired_nsa_evidence(
        full,
        ablated,
        full_report_sha256="c" * 64,
        ablated_report_sha256="d" * 64,
        comparison_source_sha256=source_hash,
    )
    assert evidence["analysis_valid"], evidence
    assert evidence["nsa_contribution_demonstrated"], evidence
    assert evidence["stage2_transition_authorized"], evidence
    assert evidence["comparison"][
        "covariance_robust_improvement_z_lower_bound"
    ] >= 3.0
    aliased_full = copy.deepcopy(full)
    aliased_ablated = copy.deepcopy(ablated)
    aliased_seeds = [101, 101 + 2**32, 101 + 2 * 2**32]
    for payload in (aliased_full, aliased_ablated):
        payload["evaluation_seeds"] = aliased_seeds
        for row, seed in zip(payload["seed_reports"], aliased_seeds):
            row["seed"] = seed
    aliased_evidence = build_paired_nsa_evidence(
        aliased_full,
        aliased_ablated,
        full_report_sha256="c" * 64,
        ablated_report_sha256="d" * 64,
        comparison_source_sha256=source_hash,
    )
    assert not aliased_evidence["analysis_valid"]
    assert not aliased_evidence["stage2_transition_authorized"]
    assert "evaluation_seed_streams_not_independent" in (
        aliased_evidence["validation_reasons"]
    )
    foreign_comparator = build_paired_nsa_evidence(
        full,
        ablated,
        full_report_sha256="c" * 64,
        ablated_report_sha256="d" * 64,
        comparison_source_sha256="9" * 64,
    )
    assert foreign_comparator["nsa_contribution_demonstrated"]
    assert foreign_comparator["source_identity"]["report_pair_verified"]
    assert not foreign_comparator["source_identity"]["end_to_end_verified"]
    assert not foreign_comparator["stage2_transition_authorized"]

    unhealthy_combined = dict(full)
    unhealthy_combined["combined"] = {
        **full["combined"],
        "diagnostics": {
            **full["combined"]["diagnostics"],
            "energy_real": {
                **full["combined"]["diagnostics"]["energy_real"],
                "split_rhat": 1.2,
            },
        },
    }
    pooled_failure = build_paired_nsa_evidence(
        unhealthy_combined,
        ablated,
        full_report_sha256="c" * 64,
        ablated_report_sha256="d" * 64,
        comparison_source_sha256=source_hash,
    )
    assert not pooled_failure["sampler_quality_verified"]
    assert not pooled_failure["stage2_transition_authorized"]
    assert "full:combined:energy_real:split_rhat_above_threshold" in (
        pooled_failure["quality_reasons"]
    )
    inconsistent_counts = copy.deepcopy(full)
    for row in inconsistent_counts["seed_reports"]:
        row["sample_count"] = 1
    inconsistent_counts["combined"]["sample_count"] = 3
    count_failure = build_paired_nsa_evidence(
        inconsistent_counts,
        ablated,
        full_report_sha256="c" * 64,
        ablated_report_sha256="d" * 64,
        comparison_source_sha256=source_hash,
    )
    assert not count_failure["analysis_valid"]
    assert "full_seed_sample_count_shape_mismatch" in (
        count_failure["validation_reasons"]
    )

    inconsistent_energy_error = copy.deepcopy(full)
    inconsistent_energy_error["combined"]["energy_mc_standard_error"] = 1e-9
    energy_error_failure = build_paired_nsa_evidence(
        inconsistent_energy_error,
        ablated,
        full_report_sha256="c" * 64,
        ablated_report_sha256="d" * 64,
        comparison_source_sha256=source_hash,
    )
    assert not energy_error_failure["sampler_quality_verified"]
    assert "full:combined:energy_real:standard_error_inconsistent" in (
        energy_error_failure["quality_reasons"]
    )
    assert not energy_error_failure["stage2_transition_authorized"]

    inconsistent_variance = copy.deepcopy(full)
    inconsistent_variance["combined"]["physical_variance_estimate"] = 0.1
    variance_integrity_failure = build_paired_nsa_evidence(
        inconsistent_variance,
        ablated,
        full_report_sha256="c" * 64,
        ablated_report_sha256="d" * 64,
        comparison_source_sha256=source_hash,
    )
    assert not variance_integrity_failure["sampler_quality_verified"]
    assert "full:combined:physical_variance:estimate_inconsistent" in (
        variance_integrity_failure["quality_reasons"]
    )
    assert not variance_integrity_failure["stage2_transition_authorized"]

    imaginary_noise = copy.deepcopy(full)
    imaginary_noise["seed_reports"][0].update({
        "imaginary_energy_mean": 1.0,
        "imaginary_energy_estimator_variance": 512.0,
        "imaginary_energy_ess": 512.0,
        "imaginary_energy_mc_standard_error": 1.0,
    })
    imaginary_failure = build_paired_nsa_evidence(
        imaginary_noise,
        ablated,
        full_report_sha256="c" * 64,
        ablated_report_sha256="d" * 64,
        comparison_source_sha256=source_hash,
    )
    assert not imaginary_failure["sampler_quality_verified"]
    assert "full:seed_101:energy_imag:standard_error_above_threshold" in (
        imaginary_failure["quality_reasons"]
    )
    assert not imaginary_failure["stage2_transition_authorized"]
    rebuilt = rebuild_paired_nsa_evidence(
        evidence,
        full,
        ablated,
        full_report_sha256="c" * 64,
        ablated_report_sha256="d" * 64,
        comparison_source_sha256=source_hash,
    )
    assert rebuilt == evidence
    validated = validate_stage2_evidence_for_resume(
        evidence,
        checkpoint_sha256=checkpoint_hash,
        current_source_sha256=source_hash,
        training_seed=42,
        parameter_version=100,
        completed_steps=1400,
        required_sigma=3.0,
        required_min_ess_fraction=0.30,
        required_max_split_rhat=1.05,
        required_min_chain_acceptance=0.05,
        required_max_chain_acceptance=0.95,
    )
    assert validated["classification"] == "nsa_contribution_demonstrated"

    weak_sigma_policy = build_paired_nsa_evidence(
        full,
        ablated,
        full_report_sha256="c" * 64,
        ablated_report_sha256="d" * 64,
        comparison_source_sha256=source_hash,
        min_sigma=0.1,
    )
    assert weak_sigma_policy["nsa_contribution_demonstrated"]
    assert not weak_sigma_policy["formal_transition_policy_verified"]
    assert not weak_sigma_policy["stage2_transition_authorized"]
    try:
        validate_stage2_evidence_for_resume(
            weak_sigma_policy,
            checkpoint_sha256=checkpoint_hash,
            current_source_sha256=source_hash,
            training_seed=42,
            parameter_version=100,
            completed_steps=1400,
            required_sigma=0.1,
            required_min_ess_fraction=0.01,
            required_max_split_rhat=2.0,
            required_min_chain_acceptance=0.0,
            required_max_chain_acceptance=1.0,
        )
    except ValueError as error:
        assert "formal_transition_policy_not_verified" in str(error)
    else:
        raise AssertionError("release Stage-3 sigma floor must fail closed")

    insufficient_draw_policy = build_paired_nsa_evidence(
        full,
        ablated,
        full_report_sha256="c" * 64,
        ablated_report_sha256="d" * 64,
        comparison_source_sha256=source_hash,
        min_retained_draws=513,
    )
    assert not insufficient_draw_policy["sampler_quality_verified"]
    assert not insufficient_draw_policy["stage2_transition_authorized"]
    assert "full:seed_101:insufficient_retained_draws" in (
        insufficient_draw_policy["quality_reasons"]
    )

    weak_sampling_policy = build_paired_nsa_evidence(
        full,
        ablated,
        full_report_sha256="c" * 64,
        ablated_report_sha256="d" * 64,
        comparison_source_sha256=source_hash,
        min_ess_fraction=0.10,
    )
    try:
        validate_stage2_evidence_for_resume(
            weak_sampling_policy,
            checkpoint_sha256=checkpoint_hash,
            current_source_sha256=source_hash,
            training_seed=42,
            parameter_version=100,
            completed_steps=1400,
            required_sigma=3.0,
            required_min_ess_fraction=0.30,
            required_max_split_rhat=1.05,
            required_min_chain_acceptance=0.05,
            required_max_chain_acceptance=0.95,
        )
    except ValueError as error:
        assert "evidence_ess_policy_weaker_than_training" in str(error)
    else:
        raise AssertionError("weakened evidence sampling thresholds must fail")

    edited_certificate = dict(evidence)
    edited_certificate["classification"] = "inconclusive"
    try:
        rebuild_paired_nsa_evidence(
            edited_certificate,
            full,
            ablated,
            full_report_sha256="c" * 64,
            ablated_report_sha256="d" * 64,
            comparison_source_sha256=source_hash,
        )
    except ValueError as error:
        assert "not exactly reproducible" in str(error)
    else:
        raise AssertionError("an edited evidence certificate must fail closed")

    legacy_full = dict(full)
    legacy_ablated = dict(ablated)
    legacy_full.pop("checkpoint_sha256")
    legacy_ablated.pop("checkpoint_sha256")
    legacy = build_paired_nsa_evidence(
        legacy_full,
        legacy_ablated,
        full_report_sha256="c" * 64,
        ablated_report_sha256="d" * 64,
        comparison_source_sha256=source_hash,
    )
    assert legacy["nsa_contribution_demonstrated"]
    assert not legacy["stage2_transition_authorized"]
    assert "checkpoint_bytes_not_verified" in (
        legacy["stage2_transition_blocking_reasons"]
    )

    mismatched = dict(ablated)
    mismatched["evaluation_seeds"] = [101, 202]
    invalid = build_paired_nsa_evidence(
        full,
        mismatched,
        full_report_sha256="c" * 64,
        ablated_report_sha256="d" * 64,
        comparison_source_sha256=source_hash,
    )
    assert not invalid["analysis_valid"]
    assert not invalid["stage2_transition_authorized"]

    try:
        validate_stage2_evidence_for_resume(
            evidence,
            checkpoint_sha256="e" * 64,
            current_source_sha256=source_hash,
            training_seed=42,
            parameter_version=100,
            completed_steps=1400,
            required_sigma=3.0,
            required_min_ess_fraction=0.30,
            required_max_split_rhat=1.05,
            required_min_chain_acceptance=0.05,
            required_max_chain_acceptance=0.95,
        )
    except ValueError as error:
        assert "checkpoint_sha256_mismatch" in str(error)
    else:
        raise AssertionError("mismatched checkpoint evidence must fail closed")

    online_gate = {
        "passed": False,
        "reason": "criteria_not_met",
        "blocking_criteria": ["improvement_ok"],
        "improvement_ok": False,
        "sampler_health_ok": True,
        "route_ok": True,
        "audit_ok": True,
        "evaluated_parameter_version": 100,
        "evaluated_completed_steps": 1400,
    }
    promoted = apply_external_stage2_evidence_to_gate(
        online_gate, validated
    )
    assert promoted["passed"]
    assert promoted["blocking_criteria"] == []
    assert promoted["online_improvement_ok"] is False
    assert promoted["online_gate_evidence"] == online_gate
    stale_gate = dict(online_gate)
    stale_gate["evaluated_parameter_version"] = 99
    try:
        apply_external_stage2_evidence_to_gate(stale_gate, validated)
    except ValueError as error:
        assert "checkpoint parameter version" in str(error)
    else:
        raise AssertionError("a stale online gate must not authorize Stage 3")
    unsafe_gate = dict(online_gate)
    unsafe_gate["blocking_criteria"] = ["improvement_ok", "route_ok"]
    try:
        apply_external_stage2_evidence_to_gate(unsafe_gate, validated)
    except ValueError as error:
        assert "sole improvement_ok blocker" in str(error)
    else:
        raise AssertionError("external evidence must not override safety blockers")


def test_vmc_loss_and_optimizer_stability():
    energy = torch.tensor(
        [1.0 + 0.2j, -2.0 + 0.5j, 0.5 - 0.3j, 3.0 + 0.1j],
        dtype=torch.complex64,
    )
    base = torch.tensor(
        [0.1 + 0.2j, -0.3 + 0.4j, 0.8 - 0.2j, -0.5 + 0.7j],
        dtype=torch.complex64,
    )
    log_psi = base.clone().requires_grad_(True)
    shifted_log_psi = (base + (1000.0 + 700.0j)).clone().requires_grad_(True)
    loss = vmc_surrogate_loss(energy, log_psi)
    shifted_loss = vmc_surrogate_loss(energy, shifted_log_psi)
    loss.backward()
    shifted_loss.backward()
    assert torch.allclose(loss, shifted_loss, atol=2e-4, rtol=2e-4)
    assert torch.allclose(log_psi.grad, shifted_log_psi.grad, atol=1e-6, rtol=1e-6)

    diagnostics = energy_batch_diagnostics(
        torch.tensor([0.0, 2.0, 10.0, 12.0], dtype=torch.complex64),
        torch.tensor([0, 0, 1, 1]),
    )
    assert diagnostics["batch_energy_finite"]
    assert diagnostics["energy_chain_clusters"] == 2
    assert math.isclose(
        diagnostics["energy_chain_cluster_standard_error"], 5.0,
        rel_tol=1e-12,
    )
    nonfinite = energy_batch_diagnostics(
        torch.tensor([0.0, float("nan")], dtype=torch.complex64),
        torch.tensor([0, 1]),
    )
    assert not nonfinite["batch_energy_finite"]

    controller = OptimizerStabilityController(
        backoff_factor=0.5,
        clipping_patience=2,
        max_backoffs=2,
        window=3,
    )
    mild = {"reason": "mild_parameter_drift"}
    first = controller.observe(
        stage=1, gradient_was_clipped=True, gradient_norm=2.0,
        estimator_variance=4.0, post_update_diagnostics=mild,
    )
    second = controller.observe(
        stage=1, gradient_was_clipped=True, gradient_norm=4.0,
        estimator_variance=16.0, post_update_diagnostics=mild,
    )
    assert not first["backoff_applied"]
    assert not second["backoff_applied"]
    assert second["stable_clipping_only"]
    third = controller.observe(
        stage=1, gradient_was_clipped=True, gradient_norm=8.0,
        estimator_variance=64.0, post_update_diagnostics=mild,
    )
    assert not third["backoff_applied"]
    assert math.isclose(
        third["gradient_estimator_variance_log_correlation"], 1.0,
        rel_tol=1e-12,
    )
    drift = controller.observe(
        stage=1, gradient_was_clipped=True, gradient_norm=6.0,
        estimator_variance=36.0,
        post_update_diagnostics={"reason": "moderate_parameter_drift_rejuvenation"},
    )
    assert drift["backoff_applied"] and drift["lr_stability_scale"] == 0.5
    severe = controller.observe(
        stage=1, gradient_was_clipped=False, gradient_norm=0.5,
        estimator_variance=1.0,
        post_update_diagnostics={"reason": "severe_parameter_drift_full_warmup"},
    )
    assert severe["backoff_applied"] and severe["lr_stability_scale"] == 0.25
    assert not severe["optimizer_stability_saturated"]
    saturated = controller.observe(
        stage=1, gradient_was_clipped=True, gradient_norm=9.0,
        estimator_variance=81.0,
        post_update_diagnostics={"reason": "support_reset_full_warmup"},
    )
    assert not saturated["backoff_applied"]
    assert saturated["optimizer_stability_saturated"]

    stage2 = controller.activate_stage(2)
    assert stage2["new_stage_state"]
    assert stage2["lr_stability_scale"] == 1.0
    assert controller.total_backoffs == 0
    stage2_first = controller.observe(
        stage=2, gradient_was_clipped=True, gradient_norm=3.0,
        estimator_variance=9.0, post_update_diagnostics=mild,
    )
    assert stage2_first["consecutive_clipped_steps"] == 1
    assert stage2_first["stage_state_summaries"]["1"]["total_backoffs"] == 2
    saved_controller = controller.state_dict()
    restored_controller = OptimizerStabilityController(
        backoff_factor=0.5, clipping_patience=2, max_backoffs=2, window=3,
    )
    restored_controller.load_state_dict(saved_controller)
    assert restored_controller.state_dict() == saved_controller

    legacy_controller = OptimizerStabilityController(
        backoff_factor=0.5, clipping_patience=2, max_backoffs=2, window=3,
    )
    legacy_controller.load_state_dict({
        "lr_scale": 0.5,
        "total_backoffs": 1,
        "consecutive_clipped_steps": 1,
        "recent_clipping": [False, True],
    }, legacy_stage=2)
    assert legacy_controller.active_stage == 2
    assert legacy_controller.lr_scale == 0.5

    left = nn.Parameter(torch.tensor([3.0, 4.0]))
    right = nn.Parameter(torch.tensor([1.0 + 2.0j], dtype=torch.complex64))
    diagnostic_optimizer = torch.optim.SGD([
        {"name": "local", "params": [left], "lr": 0.1},
        {"name": "nsa", "params": [right], "lr": 0.1},
    ])
    left.grad = torch.tensor([3.0, 4.0])
    right.grad = torch.tensor([1.0 + 2.0j], dtype=torch.complex64)
    group_diagnostics = optimizer_gradient_group_diagnostics(
        diagnostic_optimizer
    )
    assert math.isclose(group_diagnostics["norms"]["local"], 5.0)
    assert math.isclose(
        group_diagnostics["norms"]["nsa"], math.sqrt(5.0), rel_tol=1e-6
    )
    assert group_diagnostics["gradient_elements"] == {"local": 2, "nsa": 1}
    parameter_snapshot = snapshot_optimizer_parameter_groups(
        diagnostic_optimizer
    )
    diagnostic_optimizer.step()
    update_diagnostics = optimizer_parameter_update_diagnostics(
        diagnostic_optimizer, parameter_snapshot
    )
    assert update_diagnostics["finite"]
    assert math.isclose(
        update_diagnostics["groups"]["local"]["applied_update_norm"],
        0.5,
        rel_tol=1e-6,
    )
    assert math.isclose(
        update_diagnostics["groups"]["nsa"]["applied_update_norm"],
        math.sqrt(0.05),
        rel_tol=1e-6,
    )


def test_double_replica_variance_and_negative_audit():
    generator = torch.Generator().manual_seed(20260719)
    count = 16384
    exact = torch.complex(
        torch.randn(count, generator=generator, dtype=torch.float64),
        0.5 * torch.randn(count, generator=generator, dtype=torch.float64),
    )
    noise_a = torch.complex(
        0.4 * torch.randn(count, generator=generator, dtype=torch.float64),
        0.2 * torch.randn(count, generator=generator, dtype=torch.float64),
    )
    noise_b = torch.complex(
        0.4 * torch.randn(count, generator=generator, dtype=torch.float64),
        0.2 * torch.randn(count, generator=generator, dtype=torch.float64),
    )
    report = double_replica_variance(exact + noise_a, exact + noise_b)
    exact_variance = float(torch.mean(torch.abs(exact - exact.mean()) ** 2))
    noise_variance = 0.5 * float(torch.mean(torch.abs(noise_a - noise_b) ** 2))
    assert report["physical_variance_available"]
    assert math.isclose(
        report["physical_variance_estimate"], exact_variance, rel_tol=0.04
    )
    assert math.isclose(
        report["inner_variance_estimate"], noise_variance, rel_tol=0.04
    )

    negative = double_replica_variance(
        torch.tensor([1.0, -1.0], dtype=torch.complex128),
        torch.tensor([-1.0, 1.0], dtype=torch.complex128),
    )
    assert negative["physical_variance_raw"] < 0.0
    assert negative["physical_variance_estimate"] is None
    assert not negative["physical_variance_available"]


def test_stochastic_gradient_audit_controller():
    energy = torch.tensor(
        [1.0 + 0.2j, -2.0 + 0.5j, 0.5 - 0.3j, 3.0 + 0.1j],
        dtype=torch.complex64,
    )
    log_psi = torch.tensor(
        [0.1 + 0.2j, -0.3 + 0.4j, 0.8 - 0.2j, -0.5 + 0.7j],
        dtype=torch.complex64,
        requires_grad=True,
    )
    vector = vmc_gradient_vector(energy, log_psi, (log_psi,))
    vmc_surrogate_loss(energy, log_psi).backward()
    expected_vector = torch.cat((log_psi.grad.real, log_psi.grad.imag)).double()
    assert torch.allclose(vector, expected_vector, atol=1e-12, rtol=1e-12)

    exact = torch.tensor([1.0, -2.0, 0.5, 3.0], dtype=torch.float64)
    good_replicas = torch.stack(
        (
            exact + torch.tensor([0.02, -0.01, 0.01, 0.00]),
            exact + torch.tensor([-0.01, 0.02, -0.01, 0.01]),
            exact + torch.tensor([0.00, -0.01, 0.02, -0.02]),
            exact + torch.tensor([-0.01, 0.00, -0.02, 0.01]),
        )
    )
    good = summarize_gradient_audit(
        exact,
        good_replicas,
        min_cosine=0.95,
        max_relative_mean_error=0.10,
        max_relative_replica_noise=0.20,
    )
    assert good["passed"], good

    bad_replicas = torch.stack((-exact, -exact, -exact, -exact))
    bad = summarize_gradient_audit(
        exact,
        bad_replicas,
        min_cosine=0.95,
        max_relative_mean_error=0.10,
        max_relative_replica_noise=0.20,
    )
    assert not bad["passed"]
    assert "gradient_cosine" in bad["blocking_criteria"]

    controller = StochasticGradientAuditController(
        required=True,
        interval_steps=5,
        max_age_steps=5,
    )
    assert controller.should_audit(10)
    assert not controller.authorized(10)
    controller.observe(10, good)
    assert controller.authorized(15)
    assert not controller.authorized(16)
    assert controller.should_audit(16)
    controller.observe(16, bad)
    assert not controller.authorized(16)
    restored = StochasticGradientAuditController(
        required=True,
        interval_steps=5,
        max_age_steps=5,
    )
    restored.load_state_dict(controller.state_dict())
    assert restored.state_dict() == controller.state_dict()


def test_time_to_target_and_numerical_event_ledger():
    try:
        TrainingConfig(
            t_star_energy_tolerance_per_site=0.01,
            t_star_max_physical_variance_per_site=None,
        )
    except ValueError as error:
        assert "configured together" in str(error)
    else:
        raise AssertionError("partial T-star configuration must fail closed")

    history = []
    for step, (elapsed, energy, variance, healthy) in enumerate(
        (
            (10.0, -9.5, 0.8, False),
            (20.0, -9.95, 0.3, True),
            (30.0, -9.97, 0.2, True),
            (40.0, -9.98, 0.2, True),
        ),
        start=1,
    ):
        history.append({
            "step": step,
            "elapsed": elapsed,
            "energy": energy,
            "energy_standard_error": 0.005,
            "physical_variance_estimate": variance,
            "physical_variance_available": True,
            "sampler_health": {"sampler_health_ok": healthy},
            "numerical_event_count": 0,
        })
    result = compute_time_to_target(
        history,
        reference_energy=-10.0,
        n_sites=4,
        energy_tolerance_per_site=0.02,
        max_physical_variance_per_site=0.10,
        sustained_steps=2,
    )
    assert result["available"]
    assert result["reached"]
    assert result["t_star_step"] == 2
    assert result["t_star_seconds"] == 20.0
    assert result["confirmation_step"] == 3

    unavailable = compute_time_to_target(
        history,
        reference_energy=None,
        n_sites=4,
        energy_tolerance_per_site=0.02,
        max_physical_variance_per_site=0.10,
        sustained_steps=2,
    )
    assert not unavailable["available"]
    assert "missing_reference_energy" in unavailable["unavailable_reasons"]

    ledger = NumericalEventLedger(max_events=3)
    ledger.record("GRADIENT_AUDIT_FAILURE", step=2, severity="fallback")
    ledger.record("PHYSICAL_VARIANCE_UNAVAILABLE", step=3, severity="qualification")
    ledger.record("SUPPORT_RESET", step=4, severity="fallback")
    ledger.record("LOCAL_ENERGY_NAN", step=5, severity="fatal")
    snapshot = ledger.as_dict()
    assert snapshot["total_events"] == 4
    assert len(snapshot["recent_events"]) == 3
    assert snapshot["counts"]["LOCAL_ENERGY_NAN"] == 1
    restored_ledger = NumericalEventLedger(max_events=3)
    restored_ledger.load_state_dict(ledger.state_dict())
    assert restored_ledger.as_dict() == ledger.as_dict()


def test_safe_checkpoint_and_portable_numpy_rng_state():
    np.random.seed(20260719)
    original_state = np.random.get_state()
    encoded_state = encode_numpy_rng_state(original_state)
    decoded_state = decode_numpy_rng_state(encoded_state)
    assert decoded_state[0] == original_state[0]
    assert np.array_equal(decoded_state[1], original_state[1])
    assert decoded_state[2:] == original_state[2:]

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        portable_path = root / "portable.pt"
        torch.save(
            {
                "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
                "tensor": torch.arange(4),
                "numpy_rng": encoded_state,
                "torch": str(torch.__version__),
            },
            portable_path,
        )
        unsafe_inspector = getattr(
            torch.serialization, "get_unsafe_globals_in_checkpoint", None
        )
        if unsafe_inspector is not None:
            assert unsafe_inspector(portable_path) == []
        portable, portable_sha256 = load_sampler_checkpoint_with_sha256(
            portable_path, map_location="cpu"
        )
        assert portable_sha256 == hashlib.sha256(
            portable_path.read_bytes()
        ).hexdigest()
        assert portable["checkpoint_schema_version"] == CHECKPOINT_SCHEMA_VERSION
        assert torch.equal(portable["tensor"], torch.arange(4))

        legacy_path = root / "legacy.pt"
        torch.save(
            {
                "checkpoint_schema_version": 5,
                "numpy_rng": original_state,
                "torch": torch.__version__,
            },
            legacy_path,
        )
        legacy, legacy_sha256 = load_sampler_checkpoint_with_sha256(
            legacy_path, map_location="cpu"
        )
        assert legacy_sha256 == hashlib.sha256(
            legacy_path.read_bytes()
        ).hexdigest()
        assert legacy["checkpoint_schema_version"] == 5


def test_release_bound_preflight_contract():
    runtime = {
        "python": "test-python",
        "platform": "test-platform",
        "machine": "test-machine",
        "torch": "test-torch",
        "numpy": "test-numpy",
        "cuda": None,
        "cudnn": None,
        "device": "cpu",
        "device_name": "test-cpu",
    }
    valid = {
        "report_schema_version": PREFLIGHT_REPORT_SCHEMA_VERSION,
        "status": "PASS",
        "release_id": RELEASE_ID,
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "code_sha256": "test-code-hash",
        "runtime": runtime,
    }
    with tempfile.TemporaryDirectory() as directory:
        report_path = Path(directory) / "preflight.json"
        report_path.write_text(json.dumps(valid), encoding="utf-8")
        restored = validate_preflight_report(
            report_path, "test-code-hash", runtime
        )
        assert restored == valid

        old_schema = dict(valid, report_schema_version=2)
        report_path.write_text(json.dumps(old_schema), encoding="utf-8")
        try:
            validate_preflight_report(report_path, "test-code-hash", runtime)
        except ValueError as error:
            assert "release-bound schema" in str(error)
        else:
            raise AssertionError("schema-v2 preflight must be rejected")

        wrong_release = dict(valid, release_id="old-release")
        report_path.write_text(json.dumps(wrong_release), encoding="utf-8")
        try:
            validate_preflight_report(report_path, "test-code-hash", runtime)
        except ValueError as error:
            assert "release does not match" in str(error)
        else:
            raise AssertionError("wrong-release preflight must be rejected")

        cuda_report_runtime = dict(
            runtime,
            cuda="test-cuda",
            cudnn=123,
            device="cuda",
            device_name="test-gpu",
        )
        cuda_rank_runtime = dict(
            cuda_report_runtime,
            device="cuda:3",
        )
        valid_cuda = dict(valid, runtime=cuda_report_runtime)
        report_path.write_text(json.dumps(valid_cuda), encoding="utf-8")
        restored_cuda = validate_preflight_report(
            report_path, "test-code-hash", cuda_rank_runtime
        )
        assert restored_cuda == valid_cuda

        wrong_device_kind = dict(cuda_rank_runtime, device="cpu")
        try:
            validate_preflight_report(
                report_path, "test-code-hash", wrong_device_kind
            )
        except ValueError as error:
            assert "device" in str(error)
        else:
            raise AssertionError("CUDA preflight must not authorize CPU")

        wrong_device_name = dict(
            cuda_rank_runtime,
            device_name="different-gpu",
        )
        try:
            validate_preflight_report(
                report_path, "test-code-hash", wrong_device_name
            )
        except ValueError as error:
            assert "device_name" in str(error)
        else:
            raise AssertionError("different GPU model must be rejected")


def test_exact_cache_and_deduplication(model, configs, device):
    oracle_cache = ConnectedMoveCache(model.geometry, max_entries=len(configs))
    for config in configs:
        reference_diagonal, reference_terms = connected_moves(
            config, model.geometry
        )
        cached_diagonal, cached_terms = oracle_cache.get(config)
        assert reference_diagonal == cached_diagonal
        assert len(reference_terms) == len(cached_terms)
        assert all(
            left.value == right.value
            and left.spin == right.spin
            and left.source == right.source
            and left.target == right.target
            and left.hop_type == right.hop_type
            and torch.equal(left.new_config, right.new_config)
            for left, right in zip(reference_terms, cached_terms)
        )

    move_cache = ConnectedMoveCache(model.geometry, max_entries=2)
    diagonal_a, terms_a = move_cache.get(configs[0])
    diagonal_b, terms_b = move_cache.get(configs[0].clone())
    assert diagonal_a == diagonal_b
    assert len(terms_a) == len(terms_b)
    assert all(
        left.value == right.value
        and left.spin == right.spin
        and left.source == right.source
        and left.target == right.target
        and torch.equal(left.new_config, right.new_config)
        for left, right in zip(terms_a, terms_b)
    )
    assert move_cache.diagnostics()["connected_move_cache_hits"] == 1
    assert move_cache.diagnostics()["connected_move_cache_stored_moves"] == len(terms_a)
    assert all(
        not isinstance(value, torch.Tensor)
        for diagonal, compact_terms in move_cache._entries.values()
        for descriptor in ((diagonal,), *compact_terms)
        for value in descriptor
    )

    optimized = DelayedAcceptanceSampler(
        model,
        SamplerConfig(
            num_chains=4,
            warmup_sweeps=0,
            proposals_per_sweep=1,
            seed=919,
            connected_move_cache_size=64,
            deduplicate_proposals=True,
        ),
        device,
    )
    baseline_model = SamplerAwareNSANQS(model.hcfg, model.mcfg).to(device)
    baseline_model.load_state_dict(model.state_dict())
    baseline_model.parameter_version = model.parameter_version
    baseline = DelayedAcceptanceSampler(
        baseline_model,
        SamplerConfig(
            num_chains=4,
            warmup_sweeps=0,
            proposals_per_sweep=1,
            seed=919,
            connected_move_cache_size=0,
            deduplicate_proposals=False,
        ),
        device,
    )
    # Sampler construction recalibrates only the shared surrogate buffer. Make
    # both targets and starting chain states explicitly identical.
    baseline_model.load_state_dict(model.state_dict())
    baseline_model.parameter_version = model.parameter_version
    common_configs = optimized.current_configs().clone()
    baseline.caches, resets = baseline._build_caches_with_retries(common_configs)
    assert not resets
    baseline.generator.set_state(optimized.generator.get_state())
    for _ in range(6):
        optimized.sweep(proposals_per_sweep=1)
        baseline.sweep(proposals_per_sweep=1)
    assert torch.equal(optimized.current_configs(), baseline.current_configs())
    assert optimized.stats.proposals == baseline.stats.proposals
    assert optimized.stats.stage1_pass == baseline.stats.stage1_pass
    assert optimized.stats.stage2_accept == baseline.stats.stage2_accept

    repeated = common_configs[0].repeat(4, 1)
    optimized.stats.reset()
    local_state = optimized._forward_local_candidates(repeated)
    assert optimized.stats.local_candidate_configs == 4
    assert optimized.stats.unique_local_candidate_configs == 1
    full, _ = optimized._complete_full_candidates(local_state)
    direct = model.log_psi_full(repeated)
    assert optimized.stats.full_candidate_configs == 4
    assert optimized.stats.unique_full_candidate_configs == 1
    assert torch.allclose(
        torch.exp(full - direct), torch.ones_like(full), atol=2e-5, rtol=2e-5
    )

    finite_configs = configs[
        torch.isfinite(model.log_psi_full(configs).real)
    ][:2]
    duplicate_batch = finite_configs[[0, 1, 0, 1]]
    artificial_energy = torch.tensor(
        [1.0 + 0.2j, -0.5 + 0.1j, 2.0 - 0.3j, -1.0 + 0.4j],
        device=device,
    )
    model.zero_grad(set_to_none=True)
    direct_loss = vmc_surrogate_loss(
        artificial_energy, model.log_psi_full(duplicate_batch)
    )
    direct_loss.backward()
    direct_grads = {
        name: parameter.grad.clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }
    model.zero_grad(set_to_none=True)
    unique_configs, inverse = torch.unique(
        duplicate_batch, dim=0, sorted=True, return_inverse=True
    )
    unique_log = model.log_psi_full(unique_configs)
    deduplicated_loss = vmc_surrogate_loss(
        artificial_energy, unique_log.index_select(0, inverse)
    )
    deduplicated_loss.backward()
    assert torch.allclose(direct_loss, deduplicated_loss, atol=2e-6, rtol=2e-6)
    for name, parameter in model.named_parameters():
        if name in direct_grads:
            assert torch.allclose(
                direct_grads[name], parameter.grad, atol=3e-5, rtol=3e-5
            ), name

    # Performance counters were added without changing checkpoint schema or
    # Markov state.  A pre-dedup schema-v2 diagnostic payload must therefore
    # remain loadable, with only the unavailable counters initialized to zero.
    legacy_state = optimized.stats.state_dict()
    for name in (
        "local_candidate_configs", "unique_local_candidate_configs",
        "full_candidate_configs", "unique_full_candidate_configs",
    ):
        legacy_state.pop(name)
    restored_stats = SamplerDiagnostics(optimized.cfg.num_chains)
    restored_stats.load_state_dict(legacy_state)
    assert restored_stats.proposals == optimized.stats.proposals
    assert restored_stats.local_candidate_configs == 0
    assert restored_stats.unique_full_candidate_configs == 0

    sampler_state = optimized.state_dict()
    restored_model = SamplerAwareNSANQS(model.hcfg, model.mcfg).to(device)
    restored_sampler = DelayedAcceptanceSampler(
        restored_model, optimized.cfg, device
    )
    restored_model.load_state_dict(model.state_dict())
    restored_model.parameter_version = model.parameter_version
    restored_sampler.load_state_dict(sampler_state)
    assert torch.equal(
        restored_sampler.current_configs(), optimized.current_configs()
    )
    for before, after in zip(optimized.caches, restored_sampler.caches):
        assert before.parameter_version == after.parameter_version
        assert torch.equal(before.log_psi_local, after.log_psi_local)
        assert torch.equal(before.log_psi_full, after.log_psi_full)
        assert torch.equal(before.log_pi_surrogate, after.log_pi_surrogate)

    legacy_sampler_state = dict(sampler_state)
    legacy_sampler_state.pop("chain_cache")
    legacy_model = SamplerAwareNSANQS(model.hcfg, model.mcfg).to(device)
    legacy_sampler = DelayedAcceptanceSampler(
        legacy_model, optimized.cfg, device
    )
    legacy_model.load_state_dict(model.state_dict())
    legacy_model.parameter_version = model.parameter_version
    legacy_sampler.load_state_dict(legacy_sampler_state)
    assert torch.equal(legacy_sampler.current_configs(), optimized.current_configs())
    assert all(
        bool(torch.isfinite(cache.log_psi_full.real))
        for cache in legacy_sampler.caches
    )


@torch.no_grad()
def test_chain_mapping_and_probe(model, device):
    sampler = DelayedAcceptanceSampler(
        model, SamplerConfig(num_chains=4, warmup_sweeps=0, seed=57), device
    )
    batch = sampler.collect_with_chain_ids(6)
    assert batch.configs.shape[0] == 6
    assert batch.chain_ids.tolist() == [0, 1, 2, 3, 0, 1]

    sampler.stats.reset()
    parameter_version = model.parameter_version
    probe = sampler.run_diagnostic_probe(num_sweeps=8, min_draws=32)
    assert probe["parameter_version"] == parameter_version
    assert model.parameter_version == parameter_version
    assert probe["draws_per_chain"] == 32
    assert set(probe["observables"]) == {
        "log_probability", "doublon_count", "staggered_spin",
    }
    assert len(probe["acceptance"]["per_chain"]) == 4
    assert all(row["proposals"] == 32 for row in probe["acceptance"]["per_chain"])
    assert sampler.stats.proposals == 4 * 32
    assert sum(sampler.stats.proposals_by_chain) == sampler.stats.proposals
    assert sum(sampler.stats.stage1_pass_by_chain) == sampler.stats.stage1_pass
    assert sum(sampler.stats.stage2_accept_by_chain) == sampler.stats.stage2_accept
    assert sum(sampler.stats.full_nsa_evals_by_chain) == sampler.stats.stage1_pass
    assert sampler.stats.full_nsa_evals <= sampler.stats.stage1_pass
    json.dumps(probe, allow_nan=False)

    paired_cfg = SamplerConfig(
        num_chains=4,
        warmup_sweeps=0,
        seed=5701,
    )
    default_sampler = DelayedAcceptanceSampler(model, paired_cfg, device)
    raw_sampler = DelayedAcceptanceSampler(model, paired_cfg, device)
    default_probe = default_sampler.run_diagnostic_probe(
        num_sweeps=8,
        min_draws=32,
    )
    raw_probe = raw_sampler.run_diagnostic_probe(
        num_sweeps=8,
        min_draws=32,
        return_raw_traces=True,
    )
    public_raw_probe = {
        key: value
        for key, value in raw_probe.items()
        if not key.startswith("_raw_")
    }
    assert public_raw_probe == default_probe
    assert not any(key.startswith("_raw_") for key in default_probe)
    assert (
        acceptance_from_raw_chain_counts(
            raw_probe["_raw_acceptance_counts"]
        )
        == raw_probe["acceptance"]
    )

    partial_sampler = DelayedAcceptanceSampler(
        model, SamplerConfig(num_chains=4, warmup_sweeps=0, seed=58), device
    )
    first_partial = partial_sampler.collect_with_chain_ids(2)
    second_partial = partial_sampler.collect_with_chain_ids(2)
    assert first_partial.chain_ids.tolist() == [0, 1]
    assert second_partial.chain_ids.tolist() == [2, 3]


@torch.no_grad()
def test_post_update_rebuild_and_drift(model, device):
    rebuilt_model = SamplerAwareNSANQS(model.hcfg, model.mcfg).to(device)
    sampler = DelayedAcceptanceSampler(
        rebuilt_model,
        SamplerConfig(
            num_chains=4,
            warmup_sweeps=3,
            proposals_per_sweep=1,
            seed=73,
        ),
        device,
    )
    calibration = sampler.current_configs().clone()
    proposals_before = sampler.stats.proposals
    # This is an exactly common log-amplitude offset and must not be mistaken
    # for a change in the normalized physical target distribution.
    rebuilt_model.local.corr_head.bias[0].add_(0.25)
    rebuilt_model.increment_parameter_version()
    report = sampler.rebuild_after_parameter_update(calibration)
    assert report["reset_chain_ids"] == []
    assert report["persistent_configs_retained"] == 4
    assert report["reason"] == "mild_parameter_drift"
    assert report["parameter_drift"]["centered_abs_max"] < 2e-5
    assert report["parameter_drift"]["reweighting_ess_fraction"] > 0.999
    assert all(
        cache.parameter_version == rebuilt_model.parameter_version
        for cache in sampler.caches
    )
    expected_proposals = (
        report["rejuvenation_sweeps"] * sampler.cfg.num_chains
    )
    assert sampler.stats.proposals - proposals_before == expected_proposals
    json.dumps(report, allow_nan=False)


@torch.no_grad()
def exact_hamiltonian_matrix(model, configs):
    index = {tuple(config.tolist()): i for i, config in enumerate(configs)}
    matrix = torch.zeros(
        (len(configs), len(configs)), dtype=torch.complex64, device=configs.device
    )
    for i, config in enumerate(configs):
        diagonal, terms = connected_moves(config, model.geometry)
        matrix[i, i] += diagonal
        for term in terms:
            matrix[i, index[tuple(term.new_config.tolist())]] += term.value
    assert torch.allclose(matrix, matrix.mH, atol=2e-6, rtol=2e-6)
    return matrix


@torch.no_grad()
def test_sampler_aware_exact_diagonalization(model, configs):
    free_cfg = HamiltonianConfig(lx=2, ly=2, U=0.0, t=1.0)
    free_solution = solve_sector_exact(free_cfg)
    assert sector_dimension(free_cfg) == 36
    assert math.isclose(free_solution.ground_energy, -8.0, abs_tol=1e-10)
    free_summary = exact_ground_state_summary(free_cfg, free_solution)
    assert free_summary["ground_degeneracy"] > 1
    assert not free_summary["ground_observables_unique"]
    assert free_summary["ground_doublon_count"] is None
    free_model = SamplerAwareNSANQS(
        free_cfg,
        ModelConfig(
            embed_dim=16, num_heads=4, nsa_layers=1, rank=2,
            reference_seed=123,
        ),
    )
    free_variational = model_variational_summary(free_model, free_solution)
    assert abs(free_variational["energy"] + 8.0) < 1e-6
    assert free_variational["ground_subspace_overlap"] > 1.0 - 1e-6

    repulsive_atomic = solve_sector_exact(
        HamiltonianConfig(lx=2, ly=2, U=4.0, t=0.0)
    )
    attractive_atomic = solve_sector_exact(
        HamiltonianConfig(lx=2, ly=2, U=-4.0, t=0.0)
    )
    assert math.isclose(repulsive_atomic.ground_energy, 0.0, abs_tol=1e-12)
    assert math.isclose(attractive_atomic.ground_energy, -8.0, abs_tol=1e-12)

    solution = solve_sector_exact(model.hcfg)
    # ``solve_sector_exact`` is an intentionally independent CPU/c128 oracle,
    # whereas ``exact_hamiltonian_matrix`` follows the model/config device so
    # the later VMC-gradient test can multiply it by a CUDA wavefunction.  The
    # comparison boundary, rather than either producer, owns device alignment.
    solution_matrix = solution.hamiltonian.detach().to(
        device="cpu", dtype=torch.complex128
    )
    independent_matrix = exact_hamiltonian_matrix(model, configs).detach().to(
        device="cpu", dtype=torch.complex128
    )
    assert solution_matrix.device.type == independent_matrix.device.type == "cpu"
    assert solution_matrix.dtype == independent_matrix.dtype == torch.complex128
    assert torch.allclose(
        solution_matrix, independent_matrix, atol=2e-7, rtol=2e-7
    )
    exact_summary = exact_ground_state_summary(model.hcfg, solution)
    assert exact_summary["sector_dimension"] == 36
    assert exact_summary["hermiticity_max_abs"] < 1e-11
    assert exact_summary["ground_residual_norm"] < 1e-10

    variational = model_variational_summary(model, solution)
    assert variational["variational_bound_ok"], variational
    assert variational["energy_above_exact"] >= -1e-8
    assert variational["local_energy_identity_abs_error"] < 1e-10
    assert variational["imaginary_energy_abs"] < 1e-10
    assert variational["ground_subspace_overlap"] > 1e-6
    assert variational["support_config_count"] == 36
    for reference in (model.local.reference_up, model.local.reference_down):
        gram = reference.mH @ reference
        assert torch.allclose(
            gram,
            torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device),
            atol=2e-6,
            rtol=2e-6,
        )

    log_psi = model.log_psi_full(configs).to(torch.complex128)
    finite = torch.isfinite(log_psi.real) & torch.isfinite(log_psi.imag)
    shift = log_psi.real[finite].max()
    psi = torch.zeros_like(log_psi)
    psi[finite] = torch.exp(log_psi[finite] - shift)
    weights = psi.abs().square() / psi.abs().square().sum()
    exact_estimator = ControlVariateLocalEnergy(model, exact=True)
    local_energy = exact_estimator.estimate(configs).to(torch.complex128)
    estimator_energy = torch.sum(weights * local_energy)
    assert abs(float(estimator_energy.real) - variational["energy"]) < 3e-5
    assert abs(float(estimator_energy.imag)) < 3e-5
    json.dumps(
        {"exact": exact_summary, "initialized_model": variational},
        allow_nan=False,
    )


@torch.no_grad()
def test_independent_frozen_evaluation(model):
    reports = []
    traces = []
    version = model.parameter_version
    for seed in (801, 802):
        report, trace = evaluate_frozen_seed(
            model,
            seed=seed,
            num_chains=4,
            warmup_sweeps=1,
            retained_draws=8,
            sweeps_between=1,
            min_draws=8,
            residual_samples=4,
            exact_local_energy=True,
            convergence_recovery=False,
        )
        assert report["physical_variance_available"]
        assert report["inner_variance_estimate"] == 0.0
        assert report["energy_variance"] == report["physical_variance_estimate"]
        assert report["sample_count"] == 32
        assert np.array_equal(
            trace["energy_replica_a_real"], trace["energy_replica_b_real"]
        )
        reports.append(report)
        traces.append(trace)
    combined = combine_frozen_evaluations(
        model, reports, traces, min_draws=8
    )
    assert model.parameter_version == version
    assert combined["independent_seed_count"] == 2
    assert combined["combined_chain_count"] == 8
    assert combined["retained_draws_per_chain"] == 8
    assert combined["sample_count"] == 64
    assert combined["diagnostics"]["energy_real"]["chains"] == 8
    assert combined["physical_variance_available"]
    assert combined["inner_variance_estimate"] == 0.0
    assert all(report["seed"] in (801, 802) for report in reports)
    json.dumps({"seed_reports": reports, "combined": combined}, allow_nan=False)


@torch.no_grad()
def test_nsa_residual_ablation(model, configs):
    ablated = SamplerAwareNSANQS(model.hcfg, model.mcfg).to(
        next(model.parameters()).device
    )
    ablated.load_state_dict(model.state_dict())
    ablated.parameter_version = model.parameter_version
    report = ablate_nsa_residual(ablated)
    assert report["target_variant"] == "nsa_residual_ablated"
    assert report["zeroed_parameter_tensors"] == 6
    local = ablated.forward_local(configs).log_psi_local
    full = ablated.log_psi_full(configs)
    finite = torch.isfinite(local.real) & torch.isfinite(full.real)
    assert torch.any(finite)
    assert torch.allclose(local[finite], full[finite], atol=3e-5, rtol=3e-5)


def enumerated_energy(model, configs, hamiltonian):
    log_psi = model.log_psi_full(configs)
    finite = torch.isfinite(log_psi.real) & torch.isfinite(log_psi.imag)
    assert torch.any(finite)
    shift = log_psi.real[finite].max().detach()
    psi = torch.zeros_like(log_psi)
    psi = torch.where(finite, torch.exp(log_psi - shift), psi)
    norm = torch.vdot(psi, psi).real
    return torch.real(torch.vdot(psi, hamiltonian @ psi) / norm)


def test_vmc_gradient_against_finite_difference(model, configs):
    hamiltonian = exact_hamiltonian_matrix(model, configs)
    log_psi = model.log_psi_full(configs)
    finite = torch.isfinite(log_psi.real) & torch.isfinite(log_psi.imag)
    shift = log_psi.real[finite].max().detach()
    psi = torch.zeros_like(log_psi)
    psi = torch.where(finite, torch.exp(log_psi - shift), psi)
    weights = (psi.abs().square() / psi.abs().square().sum()).detach()
    h_psi = hamiltonian @ psi.detach()
    local_energy = torch.zeros_like(psi)
    local_energy[finite] = h_psi[finite] / psi.detach()[finite]
    centered = (local_energy - torch.sum(weights * local_energy)).detach()
    loss = 2.0 * torch.real(torch.sum(weights * centered * torch.conj(log_psi)))

    model.zero_grad(set_to_none=True)
    loss.backward()
    parameter = model.local.corr_head.weight
    exact_gradient = parameter.grad.clone()
    flat_index = int(parameter.grad.abs().argmax())
    analytic = float(parameter.grad.flatten()[flat_index])
    assert abs(analytic) > 1e-6

    epsilon = 1e-3
    with torch.no_grad():
        original = parameter.flatten()[flat_index].clone()
        parameter.flatten()[flat_index] = original + epsilon
        energy_plus = float(enumerated_energy(model, configs, hamiltonian))
        parameter.flatten()[flat_index] = original - epsilon
        energy_minus = float(enumerated_energy(model, configs, hamiltonian))
        parameter.flatten()[flat_index] = original
    numerical = (energy_plus - energy_minus) / (2 * epsilon)
    assert abs(analytic - numerical) <= 3e-2 * max(1.0, abs(numerical)), (
        analytic, numerical
    )

    model.calibrate_surrogate_floor(configs, -40.0)
    stochastic_estimator = ControlVariateLocalEnergy(
        model,
        residual_samples=4,
        exact=False,
        seed=1515,
        local_reference_min_logabs_margin=1e6,
        audit_full_probability=0.0,
    )
    repeat_count = 32
    stochastic_energy_mean = torch.zeros_like(local_energy)
    for _ in range(repeat_count):
        stochastic_energy_mean += stochastic_estimator.estimate(configs)
    stochastic_energy_mean /= repeat_count
    stochastic_log_psi = model.log_psi_full(configs)
    stochastic_centered = (
        stochastic_energy_mean - torch.sum(weights * stochastic_energy_mean)
    ).detach()
    stochastic_loss = 2.0 * torch.real(torch.sum(
        weights * stochastic_centered * torch.conj(stochastic_log_psi)
    ))
    model.zero_grad(set_to_none=True)
    stochastic_loss.backward()
    stochastic_gradient = parameter.grad
    relative_gradient_error = torch.linalg.vector_norm(
        stochastic_gradient - exact_gradient
    ) / torch.linalg.vector_norm(exact_gradient)
    assert float(relative_gradient_error) < 0.03, float(relative_gradient_error)
    assert 0 < stochastic_estimator.num_exact_fallbacks < repeat_count * len(configs)
    assert stochastic_estimator.num_full_ratios > 0


def test_cache_version(model, device):
    sampler = DelayedAcceptanceSampler(
        model, SamplerConfig(num_chains=4, warmup_sweeps=0, seed=31), device
    )
    model.increment_parameter_version()
    try:
        sampler.current_configs()
    except RuntimeError as error:
        assert "stale" in str(error)
    else:
        raise AssertionError("stale cache must be rejected")


def main():
    torch.manual_seed(20260717)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    hcfg = HamiltonianConfig(lx=2, ly=2, U=4.0, twist_x=0.2, twist_y=-0.1)
    model = SamplerAwareNSANQS(
        hcfg, ModelConfig(embed_dim=16, num_heads=4, nsa_layers=1, rank=2)
    ).to(device)
    configs = enumerate_sector(hcfg, device)
    test_physics_convention_matrix()
    test_fermion_sign(model, configs)
    initialization = stage2_initialization_diagnostics(model)
    assert initialization["safe"], initialization
    perturb_nsa(model)
    test_split_full_matches_direct_determinant(model, configs)
    test_delayed_acceptance_balance(model, configs)
    test_diverse_initialization_and_proposal_mixture()
    test_delayed_acceptance_empirical_stationarity_and_floor()
    test_local_energy_unbiased(model, configs)
    test_local_energy_variance_scaling()
    test_batched_local_energy_equivalence()
    test_expensive_call_counter(model, device)
    test_chain_statistics()
    test_tempering_ratios_and_bounded_recovery(model, device)
    test_parameter_drift_and_adaptive_controller()
    test_adaptive_residual_controller()
    test_physics_stage_gates()
    test_production_run_qualification()
    test_formal_frozen_evaluation_qualification()
    test_paired_nsa_evidence_contract()
    test_vmc_loss_and_optimizer_stability()
    test_double_replica_variance_and_negative_audit()
    test_stochastic_gradient_audit_controller()
    test_time_to_target_and_numerical_event_ledger()
    test_safe_checkpoint_and_portable_numpy_rng_state()
    test_release_bound_preflight_contract()
    test_exact_cache_and_deduplication(model, configs, device)
    test_chain_mapping_and_probe(model, device)
    test_post_update_rebuild_and_drift(model, device)
    test_sampler_aware_exact_diagonalization(model, configs)
    test_independent_frozen_evaluation(model)
    test_nsa_residual_ablation(model, configs)
    test_vmc_gradient_against_finite_difference(model, configs)
    test_cache_version(model, device)
    symmetry_audit = test_geo_nsa_routing_and_symmetry_audit()
    print(json.dumps({"geo_nsa_symmetry_audit": symmetry_audit}, ensure_ascii=False))
    print("sampler-aware numerical verification: PASS")


if __name__ == "__main__":
    main()

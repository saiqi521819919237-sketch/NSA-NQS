from __future__ import annotations

import math

import torch

from nsanqs.sampler_aware.config import HamiltonianConfig, ModelConfig, SamplerConfig
from nsanqs.sampler_aware.local_energy import ControlVariateLocalEnergy
from nsanqs.sampler_aware.model import (
    SamplerAwareNSANQS, low_rank_logdet_with_fallback, stable_logdet,
)
from nsanqs.sampler_aware.physics import (
    SiteStateCodec, SectorValidator, connected_moves, random_sector_configs,
)
from nsanqs.sampler_aware.sampler import DelayedAcceptanceSampler


def test_codec():
    states = torch.arange(4)
    up, down = SiteStateCodec.decode(states)
    assert torch.equal(SiteStateCodec.encode(up, down), states)


def test_low_rank_lemma():
    generator = torch.Generator().manual_seed(7)
    for n in (2, 4, 8):
        for rank in (1, 2, min(4, n)):
            real = torch.randn(n, n, generator=generator, dtype=torch.float64)
            imag = torch.randn(n, n, generator=generator, dtype=torch.float64)
            m = torch.complex(real, imag) + 3.0 * torch.eye(n, dtype=torch.complex128)
            u = torch.complex(
                torch.randn(n, rank, generator=generator, dtype=torch.float64),
                torch.randn(n, rank, generator=generator, dtype=torch.float64),
            ) * 0.1
            v = torch.complex(
                torch.randn(n, rank, generator=generator, dtype=torch.float64),
                torch.randn(n, rank, generator=generator, dtype=torch.float64),
            ) * 0.1
            lhs = stable_logdet(m + u @ v.mT)
            rhs = stable_logdet(m) + stable_logdet(
                torch.eye(rank, dtype=torch.complex128) + v.mT @ torch.linalg.solve(m, u)
            )
            assert torch.allclose(torch.exp(lhs - rhs), torch.ones_like(lhs), atol=1e-10, rtol=1e-10)
    singular = torch.zeros((1, 2, 2), dtype=torch.complex128)
    identity = torch.eye(2, dtype=torch.complex128).unsqueeze(0)
    value, fallback = low_rank_logdet_with_fallback(singular, identity, identity[0])
    assert bool(fallback[0])
    assert torch.allclose(value, torch.zeros_like(value), atol=1e-12)

    # The complex64 fallback must be the same c128 direct oracle evaluated on
    # the already-produced matrix, while retaining a finite gradient back to
    # every determinant input.
    m32 = torch.tensor(
        [[[1.0 + 0.0j, 1.0 + 0.0j],
          [1.0 + 0.0j, 1.0 + 1e-5j]]],
        dtype=torch.complex64,
    ).requires_grad_()
    u32 = torch.tensor(
        [[[0.02 + 0.01j], [-0.01 + 0.03j]]], dtype=torch.complex64
    ).requires_grad_()
    v32 = torch.tensor(
        [[0.03 - 0.02j], [0.01 + 0.04j]], dtype=torch.complex64
    ).requires_grad_()
    fallback_value, forced_fallback = low_rank_logdet_with_fallback(
        m32, u32, v32, condition_limit=0.0
    )
    oracle = stable_logdet(
        (m32 + u32 @ v32.mT).to(torch.complex128)
    ).to(torch.complex64)
    assert bool(forced_fallback[0])
    assert fallback_value.dtype == torch.complex64
    assert torch.equal(fallback_value, oracle)
    (fallback_value.real + 0.1 * fallback_value.imag).sum().backward()
    for tensor in (m32, u32, v32):
        assert tensor.grad is not None
        assert torch.all(torch.isfinite(tensor.grad.real))
        assert torch.all(torch.isfinite(tensor.grad.imag))


def test_model_and_sampler(device):
    hcfg = HamiltonianConfig(lx=2, ly=2, U=4.0)
    mcfg = ModelConfig(embed_dim=16, num_heads=4, nsa_layers=1, rank=2)
    model = SamplerAwareNSANQS(hcfg, mcfg).to(device)
    generator = torch.Generator(device=device.type).manual_seed(11)
    configs = random_sector_configs(8, hcfg, device, generator)
    SectorValidator.validate(configs, hcfg.n_up, hcfg.n_down)
    local, full, _ = model.forward_components(configs)
    # A Slater determinant may have exact nodes on otherwise legal sector
    # configurations. Those zero-amplitude states are not a model error.  At
    # zero NSA residual, compare local/full amplitudes only on target support;
    # chain initialization separately retries until it finds that support.
    finite = torch.isfinite(full.real)
    assert torch.any(finite), "initial model must have nonempty target support"
    assert torch.allclose(
        local[finite], full[finite], atol=2e-5, rtol=2e-5
    ), "zero NSA residual must preserve psi_local on target support"
    for config in configs[finite]:
        _, terms = connected_moves(config, model.geometry)
        for term in terms:
            SectorValidator.validate(term.new_config, hcfg.n_up, hcfg.n_down)

    nsa_config_evals = 0

    def count_nsa_configs(_module, inputs, _output):
        nonlocal nsa_config_evals
        nsa_config_evals += len(inputs[0])

    hook = model.nsa.register_forward_hook(count_nsa_configs)
    model.log_psi_local(configs)
    assert nsa_config_evals == 0, "local path must not execute Geo-NSA"
    local_state = model.forward_local(configs)
    split_full, _ = model.complete_with_nsa(local_state)
    direct_full = model.log_psi_full(configs)
    assert torch.allclose(
        torch.exp(split_full[finite] - direct_full[finite]),
        torch.ones_like(split_full[finite]), atol=2e-5, rtol=2e-5,
    )
    hook.remove()

    sampler = DelayedAcceptanceSampler(
        model, SamplerConfig(num_chains=4, warmup_sweeps=1, seed=13), device
    )
    sampler.warmup()
    sampler.stats.reset()
    nsa_config_evals = 0
    hook = model.nsa.register_forward_hook(count_nsa_configs)
    sampler.sweep(proposals_per_sweep=1)
    hook.remove()
    assert nsa_config_evals == sampler.stats.full_nsa_evals
    samples = sampler.collect(4)
    stochastic_estimator = ControlVariateLocalEnergy(
        model, residual_samples=4, exact=False,
        local_reference_min_logabs_margin=1e6,
        audit_full_probability=0.0,
    )
    nsa_config_evals = 0
    hook = model.nsa.register_forward_hook(count_nsa_configs)
    stochastic_energy = stochastic_estimator.estimate(samples)
    hook.remove()
    assert stochastic_estimator.num_exact_fallbacks == 0
    assert nsa_config_evals == len(samples) + stochastic_estimator.num_full_ratios
    assert torch.all(torch.isfinite(stochastic_energy.real))
    estimator = ControlVariateLocalEnergy(model, exact=True)
    energy = estimator.estimate(samples)
    assert torch.all(torch.isfinite(energy.real))
    loss = torch.real(model.log_psi_full(samples)).mean()
    loss.backward()
    assert any(p.grad is not None and torch.all(torch.isfinite(p.grad)) for p in model.parameters())


def test_open_boundary_neighbor_mask():
    hcfg = HamiltonianConfig(lx=3, ly=3, periodic=False)
    model = SamplerAwareNSANQS(
        hcfg, ModelConfig(embed_dim=16, num_heads=4, nsa_layers=1, rank=2)
    )
    geometry = model.geometry
    counts = geometry.local_neighbor_mask.sum(dim=1)
    assert int(counts[geometry.site(1, 1)]) == 5
    assert int(counts[geometry.site(0, 0)]) == 3
    for site in range(geometry.n_sites):
        padding = ~geometry.local_neighbor_mask[site]
        assert torch.all(geometry.local_neighbors[site, padding] == site)


def main():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    test_codec()
    test_low_rank_lemma()
    test_open_boundary_neighbor_mask()
    test_model_and_sampler(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    print("sampler-aware smoke tests: PASS")


if __name__ == "__main__":
    main()

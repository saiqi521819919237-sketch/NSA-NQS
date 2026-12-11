from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn

from .config import HamiltonianConfig, ModelConfig
from .physics import DOWN, UP, LatticeGeometry, SiteStateCodec, basis_reorder_phase


def _complex_from_real_pair(x: torch.Tensor) -> torch.Tensor:
    real, imag = x.chunk(2, dim=-1)
    return torch.complex(real, imag)


def stable_logdet(matrix: torch.Tensor) -> torch.Tensor:
    sign, logabs = torch.linalg.slogdet(matrix)
    angle = torch.angle(sign)
    value = torch.complex(logabs, angle)
    neg_inf = torch.complex(torch.full_like(logabs, -torch.inf), torch.zeros_like(logabs))
    return torch.where((sign.abs() > 0) & torch.isfinite(logabs), value, neg_inf)


def _high_precision_stable_logdet(matrix: torch.Tensor) -> torch.Tensor:
    """Evaluate a complex64 determinant in complex128, preserving API dtype.

    The input matrix has already been produced by the production network.  The
    upcast therefore changes only the numerical linear-algebra precision; it
    does not rerun the ansatz or alter its parameters.  Casting the log
    determinant back keeps downstream tensors and optimizer state in the
    configured production dtype while autograd still traverses the c128 solve.
    """
    if matrix.dtype == torch.complex64:
        return stable_logdet(matrix.to(torch.complex128)).to(torch.complex64)
    return stable_logdet(matrix)


def support_safe_log_density(log_psi_local: torch.Tensor, fixed_log_floor: torch.Tensor) -> torch.Tensor:
    floor = fixed_log_floor.to(device=log_psi_local.device, dtype=log_psi_local.real.dtype)
    return torch.logaddexp(2.0 * log_psi_local.real, floor)


@dataclass
class LocalForwardState:
    """Reusable output of the genuinely local wavefunction path.

    Keeping this state explicit prevents delayed acceptance and the local-energy
    control variate from accidentally running Geo-NSA before a candidate has
    passed the cheap screen.
    """

    config: torch.Tensor
    local_h: torch.Tensor
    f_up: torch.Tensor
    f_down: torch.Tensor
    m_local_up: torch.Tensor
    m_local_down: torch.Tensor
    basis: torch.Tensor
    c_local: torch.Tensor
    log_psi_local: torch.Tensor

    def index_select(self, indices: torch.Tensor) -> "LocalForwardState":
        return LocalForwardState(**{
            name: torch.index_select(value, 0, indices)
            for name, value in vars(self).items()
        })


def low_rank_logdet_with_fallback(m_local: torch.Tensor, u_occ: torch.Tensor,
                                  v: torch.Tensor, condition_limit: float | None = None,
                                  *, return_full_matrices: bool = False):
    """Low-rank determinant lemma with a precision-aware direct fallback.

    A condition number acceptable in complex128 can lose percent-level accuracy
    in complex64.  The production dtype therefore uses a deliberately stricter
    threshold; direct recomputation remains the correctness oracle.
    """
    # Form every corrected matrix through one canonical batched matmul.  On
    # ill-conditioned cases, rebuilding the same expression as a sequence of
    # per-matrix GEMMs can change c64 rounding enough to move the determinant
    # phase by more than the verification tolerance before any slogdet call.
    full_matrices = m_local + u_occ @ v.mT
    values, fallback = [], []
    fallback_indices, fallback_matrices = [], []
    for matrix, update, full_matrix in zip(m_local, u_occ, full_matrices):
        precision_limit = 1e4 if matrix.real.dtype == torch.float32 else 1e10
        safe_condition_limit = (
            precision_limit if condition_limit is None
            else min(condition_limit, precision_limit)
        )
        use_fallback = True
        if torch.isfinite(stable_logdet(matrix).real):
            condition = torch.linalg.cond(matrix)
            use_fallback = not bool(
                torch.isfinite(condition) and condition < safe_condition_limit
            )
        if use_fallback:
            # c64 direct slogdet is not a reliable oracle for the very
            # ill-conditioned matrices that trigger this branch.  Accumulate
            # the already-formed production matrices and evaluate them in one
            # batched c128 call below.  Healthy low-rank configurations remain
            # entirely in the configured production dtype.
            fallback_indices.append(len(values))
            fallback_matrices.append(full_matrix)
            value = None
        else:
            solved = torch.linalg.solve(matrix, update)
            small = torch.eye(v.shape[1], dtype=matrix.dtype, device=matrix.device) + v.mT @ solved
            value = stable_logdet(matrix) + stable_logdet(small)
        values.append(value)
        fallback.append(use_fallback)
    if fallback_matrices:
        fallback_values = _high_precision_stable_logdet(
            torch.stack(fallback_matrices)
        )
        for index, value in zip(fallback_indices, fallback_values):
            values[index] = value
    result = (
        torch.stack(values),
        torch.tensor(fallback, device=m_local.device, dtype=torch.bool),
    )
    if return_full_matrices:
        return result[0], result[1], full_matrices
    return result


class LocalBackflowBackbone(nn.Module):
    def __init__(self, hcfg: HamiltonianConfig, mcfg: ModelConfig, geometry: LatticeGeometry):
        super().__init__()
        self.hcfg, self.mcfg, self.geometry = hcfg, mcfg, geometry
        d = mcfg.embed_dim
        self.embedding = nn.Embedding(4, d)
        self.self_layers = nn.ModuleList(nn.Linear(d, d) for _ in range(mcfg.local_layers))
        self.neighbor_layers = nn.ModuleList(nn.Linear(d, d, bias=False) for _ in range(mcfg.local_layers))
        self.norms = nn.ModuleList(nn.LayerNorm(d) for _ in range(mcfg.local_layers))
        z = geometry.local_neighbors.shape[1]
        self.mix_head = nn.Linear(d, 2 * z)
        self.corr_head = nn.Linear(d, 2)
        self.reference_up = nn.Parameter(
            self._reference_orbitals(hcfg.n_up, spin_seed_offset=0)
        )
        self.reference_down = nn.Parameter(
            self._reference_orbitals(hcfg.n_down, spin_seed_offset=1)
        )
        nn.init.zeros_(self.mix_head.weight)
        nn.init.zeros_(self.mix_head.bias)
        nn.init.zeros_(self.corr_head.weight)
        nn.init.zeros_(self.corr_head.bias)

    def _reference_orbitals(
        self, count: int, spin_seed_offset: int
    ) -> torch.Tensor:
        hopping = torch.zeros((self.hcfg.n_sites, self.hcfg.n_sites), dtype=torch.complex128)
        for edge in self.geometry.nn_edges + self.geometry.nnn_edges:
            hopping[edge.target, edge.source] += edge.amplitude
        hopping = 0.5 * (hopping + hopping.mH)
        eigenvalues, vectors = torch.linalg.eigh(hopping)
        # ``eigh`` may return an arbitrary basis inside a partially occupied
        # Fermi-level degeneracy. Selecting its first vector can accidentally
        # pin the ansatz to a symmetry sector orthogonal to the interacting
        # ground state. Rotate only that partially occupied subspace with a
        # deterministic, answer-independent orthogonal/unitary matrix.
        if 0 < count < len(eigenvalues):
            fermi = eigenvalues[count - 1]
            scale = max(1.0, float(eigenvalues.abs().max()))
            tolerance = self.mcfg.reference_degeneracy_tolerance * scale
            group = torch.nonzero(
                (eigenvalues - fermi).abs() <= tolerance, as_tuple=False
            ).flatten()
            group_start = int(group[0])
            group_stop = int(group[-1]) + 1
            if group_start < count < group_stop:
                generator = torch.Generator(device="cpu").manual_seed(
                    self.mcfg.reference_seed + 104729 * spin_seed_offset
                )
                width = len(group)
                if float(hopping.imag.abs().max()) <= tolerance:
                    random = torch.randn(
                        width, width, generator=generator, dtype=torch.float64
                    )
                    rotation, _ = torch.linalg.qr(random)
                    rotation = rotation.to(torch.complex128)
                else:
                    random = torch.complex(
                        torch.randn(width, width, generator=generator, dtype=torch.float64),
                        torch.randn(width, width, generator=generator, dtype=torch.float64),
                    )
                    rotation, _ = torch.linalg.qr(random)
                vectors[:, group] = vectors[:, group] @ rotation
        return vectors[:, :count].to(torch.complex64)

    def forward(self, config: torch.Tensor):
        h = self.embedding(config)
        neighbors = self.geometry.local_neighbors.to(config.device)
        neighbor_mask = self.geometry.local_neighbor_mask.to(config.device)
        for self_layer, neighbor_layer, norm in zip(self.self_layers, self.neighbor_layers, self.norms):
            neighbor_values = h[:, neighbors, :]
            mask = neighbor_mask[None, :, :, None].to(neighbor_values.dtype)
            neighbor_mean = (neighbor_values * mask).sum(dim=2) / mask.sum(dim=2).clamp_min(1.0)
            h = norm(h + torch.nn.functional.gelu(self_layer(h) + neighbor_layer(neighbor_mean)))

        coeff = _complex_from_real_pair(self.mix_head(h))
        coeff = 0.1 * torch.tanh(coeff.real) + 0.1j * torch.tanh(coeff.imag)
        coeff = coeff * neighbor_mask.unsqueeze(0)
        phi_up_neighbors = self.reference_up[neighbors]
        phi_down_neighbors = self.reference_down[neighbors]
        f_up = self.reference_up.unsqueeze(0) + torch.einsum("bnz,nzk->bnk", coeff, phi_up_neighbors)
        f_down = self.reference_down.unsqueeze(0) + torch.einsum("bnz,nzk->bnk", coeff, phi_down_neighbors)
        corr = _complex_from_real_pair(self.corr_head(h)).squeeze(-1)
        c_local = corr.sum(dim=1) / math.sqrt(self.hcfg.n_sites)
        return h, f_up, f_down, corr, c_local


class GeoNSABlock(nn.Module):
    def __init__(self, mcfg: ModelConfig, geometry: LatticeGeometry):
        super().__init__()
        self.cfg, self.geometry = mcfg, geometry
        d, hq, hkv = mcfg.embed_dim, mcfg.num_heads, mcfg.num_kv_heads
        self.hq, self.hkv, self.head_dim = hq, hkv, d // hq
        self.norm1 = nn.LayerNorm(d)
        self.q_proj = nn.Linear(d, hq * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d, hkv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d, hkv * self.head_dim, bias=False)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.gate = nn.Linear(d, 3)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, mcfg.ffn_dim), nn.GELU(), nn.Linear(mcfg.ffn_dim, d))
        self.attn_scale = nn.Parameter(torch.tensor(0.1))
        self.ffn_scale = nn.Parameter(torch.tensor(0.1))
        block_tensor = torch.tensor(geometry.blocks, dtype=torch.long)
        self.register_buffer("block_sites", block_tensor, persistent=False)
        relative_tie = torch.empty((len(geometry.blocks), len(geometry.blocks)), dtype=torch.float32)
        anchors = [geometry.coords[sites[0]].tolist() for sites in geometry.blocks]
        for query, (qx, qy) in enumerate(anchors):
            for key, (kx, ky) in enumerate(anchors):
                dx, dy = (kx - qx) % geometry.lx, (ky - qy) % geometry.ly
                relative_tie[query, key] = -1e-7 * (dy * geometry.lx + dx)
        self.register_buffer("relative_route_tie", relative_tie, persistent=False)
        self.last_gate = None
        self.last_routes = None

    def _repeat_kv(self, value: torch.Tensor) -> torch.Tensor:
        return value.repeat_interleave(self.hq // self.hkv, dim=1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        x = self.norm1(h)
        batch, n_sites, _ = x.shape
        q = self.q_proj(x).view(batch, n_sites, self.hq, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, n_sites, self.hkv, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, n_sites, self.hkv, self.head_dim).transpose(1, 2)
        k, v = self._repeat_kv(k), self._repeat_kv(v)
        scale = self.head_dim ** -0.5

        local_idx = self.geometry.local_neighbors.to(h.device)
        local_mask = self.geometry.local_neighbor_mask.to(h.device)
        k_local = k[:, :, local_idx, :]
        v_local = v[:, :, local_idx, :]
        local_logits = torch.einsum("bhnd,bhnzd->bhnz", q, k_local) * scale
        local_logits = local_logits.masked_fill(~local_mask[None, None, :, :], -torch.inf)
        local_context = torch.einsum("bhnz,bhnzd->bhnd", local_logits.softmax(-1), v_local)

        blocks = self.block_sites.to(h.device)
        q_block = q[:, :, blocks, :].mean(dim=3)
        k_block = k[:, :, blocks, :].mean(dim=3)
        v_block = v[:, :, blocks, :].mean(dim=3)
        coarse_score = torch.einsum("bhqd,bhkd->bhqk", q_block, k_block) * scale
        coarse_context = torch.einsum("bhqk,bhkd->bhqd", coarse_score.softmax(-1), v_block)
        site_to_block = self.geometry.site_to_block.to(h.device)
        compressed_context = coarse_context[:, :, site_to_block, :]

        num_blocks, block_area = blocks.shape
        top_k = min(self.cfg.selected_blocks, num_blocks)
        route_score = coarse_score.detach().mean(dim=1)
        routes = torch.topk(
            route_score + self.relative_route_tie.to(h.device, route_score.dtype),
            k=top_k, dim=-1,
        ).indices
        selected_context = torch.zeros_like(q)
        for query_block in range(num_blocks):
            query_sites = blocks[query_block]
            selected_blocks = routes[:, query_block, :]
            selected_sites = blocks[selected_blocks].reshape(batch, top_k * block_area)
            gather_idx = selected_sites[:, None, :, None].expand(-1, self.hq, -1, self.head_dim)
            k_selected = torch.gather(k, 2, gather_idx)
            v_selected = torch.gather(v, 2, gather_idx)
            q_selected = q[:, :, query_sites, :]
            logits = torch.einsum("bhqd,bhkd->bhqk", q_selected, k_selected) * scale
            selected_context[:, :, query_sites, :] = torch.einsum(
                "bhqk,bhkd->bhqd", logits.softmax(-1), v_selected
            )

        def merge_heads(value):
            return value.transpose(1, 2).reshape(batch, n_sites, -1)

        branches = torch.stack(
            (merge_heads(local_context), merge_heads(compressed_context), merge_heads(selected_context)),
            dim=2,
        )
        gate = self.gate(x).softmax(-1)
        mixed = (branches * gate.unsqueeze(-1)).sum(dim=2)
        h = h + self.attn_scale * self.out_proj(mixed)
        h = h + self.ffn_scale * self.ffn(self.norm2(h))
        self.last_gate, self.last_routes = gate.detach(), routes.detach()
        return h


class GeoNSAResidual(nn.Module):
    def __init__(self, hcfg: HamiltonianConfig, mcfg: ModelConfig, geometry: LatticeGeometry, rank: int):
        super().__init__()
        self.input = nn.Linear(mcfg.embed_dim, mcfg.embed_dim)
        self.layers = nn.ModuleList(GeoNSABlock(mcfg, geometry) for _ in range(mcfg.nsa_layers))
        self.u_up = nn.Linear(mcfg.embed_dim, 2 * rank)
        self.u_down = nn.Linear(mcfg.embed_dim, 2 * rank)
        self.corr = nn.Linear(mcfg.embed_dim, 2)
        if mcfg.zero_init_residual:
            for layer in (self.u_up, self.u_down, self.corr):
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, local_features: torch.Tensor):
        h = self.input(local_features)
        for layer in self.layers:
            h = layer(h)
        u_up = _complex_from_real_pair(self.u_up(h))
        u_down = _complex_from_real_pair(self.u_down(h))
        c_nsa = _complex_from_real_pair(self.corr(h.mean(dim=1))).squeeze(-1)
        return h, u_up, u_down, c_nsa


class SamplerAwareNSANQS(nn.Module):
    def __init__(self, hcfg: HamiltonianConfig, mcfg: ModelConfig):
        super().__init__()
        self.hcfg, self.mcfg = hcfg, mcfg
        self.geometry = LatticeGeometry(hcfg, mcfg.target_blocks_per_axis, mcfg.max_block_side)
        self.rank = min(mcfg.rank, hcfg.n_up, hcfg.n_down)
        self.local = LocalBackflowBackbone(hcfg, mcfg, self.geometry)
        self.nsa = GeoNSAResidual(hcfg, mcfg, self.geometry, self.rank)
        self.v_up = nn.Parameter(self._initial_v(hcfg.n_up))
        self.v_down = nn.Parameter(self._initial_v(hcfg.n_down))
        self.register_buffer("fixed_surrogate_log_floor", torch.tensor(-80.0))
        self.register_buffer("surrogate_median_logabs", torch.tensor(float("nan")))
        self.register_buffer("surrogate_local_reference_reliable", torch.tensor(False))
        self.last_determinant_fallback_fraction = torch.tensor(0.0)
        self.parameter_version = 0
        # Diagnostic controls are deliberately runtime-only: they do not
        # become trainable state and therefore cannot silently enter a
        # production checkpoint.  The explicit branch below is important:
        # merely zeroing the NSA heads still sends the local determinant
        # through the low-rank numerical path, which need not be bitwise (or
        # for ill-conditioned complex64 matrices, tolerance-wise) identical
        # to the direct local determinant.
        self.nsa_residual_ablation_enabled = False

    def set_nsa_residual_ablation(self, enabled: bool = True) -> None:
        """Select the exact local/reference target for diagnostic ablation."""

        self.nsa_residual_ablation_enabled = bool(enabled)

    def diagnostic_target_identity(self) -> dict[str, object]:
        """Return the complete runtime identity of the sampled wavefunction.

        Parameters and buffers are compared separately by the distributed
        contract.  This payload binds the non-state-dict choices that also
        change the Born target, so traces from a stale parameter version or an
        NSA-ablated rank cannot be combined with full-NSA traces.
        """

        if (
            isinstance(self.parameter_version, bool)
            or not isinstance(self.parameter_version, int)
            or self.parameter_version < 0
        ):
            raise RuntimeError(
                "model parameter_version must be a nonnegative integer"
            )
        if not isinstance(self.nsa_residual_ablation_enabled, bool):
            raise RuntimeError(
                "NSA residual ablation state must be boolean"
            )
        if not isinstance(self.training, bool):
            raise RuntimeError("module training state must be boolean")
        ablated = self.nsa_residual_ablation_enabled
        return {
            "protocol": "NSA-NQS-DIAGNOSTIC-TARGET-v1",
            "module_type": (
                f"{type(self).__module__}.{type(self).__qualname__}"
            ),
            "parameter_version": self.parameter_version,
            "target_variant": (
                "nsa_residual_ablated" if ablated else "full_nsa"
            ),
            "nsa_residual_ablation_enabled": ablated,
            "training": self.training,
            "hamiltonian_config": asdict(self.hcfg),
            "model_config": asdict(self.mcfg),
        }

    def _initial_v(self, particles: int) -> torch.Tensor:
        seed = torch.arange(1, particles * self.rank + 1, dtype=torch.float32).reshape(particles, self.rank)
        q, _ = torch.linalg.qr(torch.sin(seed), mode="reduced")
        return torch.complex(0.05 * q, torch.zeros_like(q))

    def _occupied_matrices(self, config, f_up, f_down, u_up=None, u_down=None):
        up, down = SiteStateCodec.decode(config)
        batch = config.shape[0]
        up_idx = torch.stack([torch.nonzero(up[b], as_tuple=False).flatten() for b in range(batch)])
        down_idx = torch.stack([torch.nonzero(down[b], as_tuple=False).flatten() for b in range(batch)])
        row_up = up_idx.unsqueeze(-1).expand(-1, -1, self.hcfg.n_up)
        row_down = down_idx.unsqueeze(-1).expand(-1, -1, self.hcfg.n_down)
        m_up = torch.gather(f_up, 1, row_up)
        m_down = torch.gather(f_down, 1, row_down)
        if u_up is not None:
            uo_up = torch.gather(u_up, 1, up_idx.unsqueeze(-1).expand(-1, -1, self.rank))
            uo_down = torch.gather(u_down, 1, down_idx.unsqueeze(-1).expand(-1, -1, self.rank))
            m_up = m_up + uo_up @ self.v_up.mT
            m_down = m_down + uo_down @ self.v_down.mT
        return m_up, m_down

    @staticmethod
    def _basis_logs(config: torch.Tensor, dtype: torch.dtype, device: torch.device):
        phases = torch.tensor([basis_reorder_phase(c) for c in config.detach().cpu()], device=device)
        zeros = torch.zeros_like(phases, dtype=dtype)
        return torch.complex(zeros, torch.where(phases < 0, torch.full_like(zeros, math.pi), zeros))

    def forward_local(self, config: torch.Tensor) -> LocalForwardState:
        if config.ndim == 1:
            config = config.unsqueeze(0)
        config = config.long()
        local_h, f_up, f_down, _, c_local = self.local(config)
        local_up, local_down = self._occupied_matrices(config, f_up, f_down)
        basis = self._basis_logs(config, c_local.real.dtype, config.device)
        log_local = c_local + stable_logdet(local_up) + stable_logdet(local_down) + basis
        return LocalForwardState(
            config=config,
            local_h=local_h,
            f_up=f_up,
            f_down=f_down,
            m_local_up=local_up,
            m_local_down=local_down,
            basis=basis,
            c_local=c_local,
            log_psi_local=log_local,
        )

    def complete_with_nsa(self, local_state: LocalForwardState):
        """Complete a local state with the exact Geo-NSA residual."""
        config = local_state.config
        if self.nsa_residual_ablation_enabled:
            batch, n_sites = config.shape
            zeros_u = torch.zeros(
                (batch, n_sites, self.rank),
                dtype=local_state.m_local_up.dtype,
                device=config.device,
            )
            no_fallback = torch.zeros(batch, dtype=torch.bool, device=config.device)
            self.last_determinant_fallback_fraction = torch.tensor(
                0.0, device=config.device
            )
            return local_state.log_psi_local, {
                "local_h": local_state.local_h,
                "nsa_h": torch.zeros_like(local_state.local_h),
                "f_up": local_state.f_up,
                "f_down": local_state.f_down,
                "u_up": zeros_u,
                "u_down": zeros_u.clone(),
                "m_local_up": local_state.m_local_up,
                "m_local_down": local_state.m_local_down,
                "m_full_up": local_state.m_local_up,
                "m_full_down": local_state.m_local_down,
                "direct_fallback_up": no_fallback,
                "direct_fallback_down": no_fallback.clone(),
                "diagnostic_nsa_residual_ablated": True,
            }
        nsa_h, u_up, u_down, c_nsa = self.nsa(local_state.local_h)
        up, down = SiteStateCodec.decode(config)
        up_idx = torch.stack([torch.nonzero(up[b], as_tuple=False).flatten() for b in range(len(config))])
        down_idx = torch.stack([torch.nonzero(down[b], as_tuple=False).flatten() for b in range(len(config))])
        u_occ_up = torch.gather(u_up, 1, up_idx.unsqueeze(-1).expand(-1, -1, self.rank))
        u_occ_down = torch.gather(u_down, 1, down_idx.unsqueeze(-1).expand(-1, -1, self.rank))
        full_logdet_up, fallback_up, full_up = low_rank_logdet_with_fallback(
            local_state.m_local_up, u_occ_up, self.v_up,
            return_full_matrices=True,
        )
        full_logdet_down, fallback_down, full_down = low_rank_logdet_with_fallback(
            local_state.m_local_down, u_occ_down, self.v_down,
            return_full_matrices=True,
        )
        self.last_determinant_fallback_fraction = torch.cat(
            (fallback_up, fallback_down)
        ).float().mean().detach()
        log_full = (
            local_state.c_local + c_nsa + full_logdet_up + full_logdet_down
            + local_state.basis
        )
        return log_full, {
            "local_h": local_state.local_h, "nsa_h": nsa_h,
            "f_up": local_state.f_up, "f_down": local_state.f_down,
            "u_up": u_up, "u_down": u_down,
            "m_local_up": local_state.m_local_up,
            "m_local_down": local_state.m_local_down,
            "m_full_up": full_up, "m_full_down": full_down,
            "direct_fallback_up": fallback_up, "direct_fallback_down": fallback_down,
        }

    def forward_components(self, config: torch.Tensor):
        local_state = self.forward_local(config)
        log_full, auxiliary = self.complete_with_nsa(local_state)
        return local_state.log_psi_local, log_full, auxiliary

    def log_psi_local(self, config: torch.Tensor) -> torch.Tensor:
        return self.forward_local(config).log_psi_local

    def log_psi_full(self, config: torch.Tensor) -> torch.Tensor:
        local_state = self.forward_local(config)
        return self.complete_with_nsa(local_state)[0]

    @torch.no_grad()
    def calibrate_surrogate_floor(self, configs: torch.Tensor, relative_log_floor: float):
        local = self.log_psi_local(configs)
        local_finite_mask = torch.isfinite(local.real) & torch.isfinite(local.imag)
        finite_local = local.real[local_finite_mask]
        local_reference_reliable = len(finite_local) >= 8
        if local_reference_reliable:
            reference = finite_local.median()
        else:
            full = self.log_psi_full(configs)
            full_finite_mask = torch.isfinite(full.real) & torch.isfinite(full.imag)
            finite_full = full.real[full_finite_mask]
            if not len(finite_full):
                raise RuntimeError("no finite amplitudes in surrogate calibration set")
            reference = finite_full.median()
        if not bool(torch.isfinite(reference)):
            raise RuntimeError("no finite amplitudes in surrogate calibration set")
        self.surrogate_median_logabs.copy_(reference)
        self.surrogate_local_reference_reliable.copy_(
            torch.tensor(local_reference_reliable, device=self.surrogate_local_reference_reliable.device)
        )
        self.fixed_surrogate_log_floor.copy_(2 * reference + relative_log_floor)

    def surrogate_log_density(self, config: torch.Tensor) -> torch.Tensor:
        return support_safe_log_density(self.log_psi_local(config), self.fixed_surrogate_log_floor)

    @torch.no_grad()
    def route_diagnostics(self) -> dict[str, float]:
        entropies = []
        coverages = []
        num_blocks = len(self.geometry.blocks)
        for layer in self.nsa.layers:
            if layer.last_gate is not None:
                gate = layer.last_gate.clamp_min(1e-12)
                normalized_entropy = -(gate * gate.log()).sum(-1) / math.log(gate.shape[-1])
                entropies.append(float(normalized_entropy.mean()))
            if layer.last_routes is not None:
                coverage = layer.last_routes.unique().numel() / max(num_blocks, 1)
                coverages.append(float(coverage))
        return {
            "route_entropy": sum(entropies) / len(entropies) if entropies else float("nan"),
            "selected_block_coverage": (
                sum(coverages) / len(coverages) if coverages else float("nan")
            ),
            "determinant_fallback_fraction": float(
                self.last_determinant_fallback_fraction
            ),
        }

    def increment_parameter_version(self):
        self.parameter_version += 1

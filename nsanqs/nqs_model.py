import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _cfg_get(config, name, default):
    if config is None:
        return default
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)


class SlidingWindowAttention(nn.Module):
    def __init__(self, d_model, n_head, window_size):
        super().__init__()
        assert d_model % n_head == 0
        self.n_head = n_head
        self.d_head = d_model // n_head
        self.window_size = window_size
        self.scale = self.d_head ** -0.5
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.n_head, self.d_head)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        w = self.window_size
        pad_len = (w - N % w) % w
        if pad_len > 0:
            q = F.pad(q, (0, 0, 0, pad_len))
            k = F.pad(k, (0, 0, 0, pad_len))
            v = F.pad(v, (0, 0, 0, pad_len))

        N_p = q.shape[2]
        n_w = N_p // w
        q_w = q.reshape(B, self.n_head, n_w, w, self.d_head)
        k_w = k.reshape(B, self.n_head, n_w, w, self.d_head)
        v_w = v.reshape(B, self.n_head, n_w, w, self.d_head)

        k_shift = torch.cat([k_w[:, :, :1], k_w[:, :, :-1]], dim=2)
        v_shift = torch.cat([v_w[:, :, :1], v_w[:, :, :-1]], dim=2)
        k_full = torch.cat([k_shift, k_w], dim=3)
        v_full = torch.cat([v_shift, v_w], dim=3)

        attn = torch.einsum('bhnid,bhnjd->bhnij', q_w, k_full) * self.scale
        attn = F.softmax(attn, dim=-1)
        out = torch.einsum('bhnij,bhnjd->bhnid', attn, v_full)

        out = out.reshape(B, self.n_head, N_p, self.d_head)[:, :, :N, :]
        return self.out_proj(out.transpose(1, 2).contiguous().reshape(B, N, D))


class CompressedAttention(nn.Module):
    def __init__(self, d_model, n_head, block_size):
        super().__init__()
        assert d_model % n_head == 0
        self.n_head = n_head
        self.d_head = d_model // n_head
        self.block_size = block_size
        self.scale = self.d_head ** -0.5
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_comp = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model),
        )
        self.v_comp = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model),
        )
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        B, N, D = x.shape
        b = self.block_size
        q = self.q_proj(x).reshape(B, N, self.n_head, self.d_head).transpose(1, 2)

        n_blocks = (N + b - 1) // b
        pad_len = n_blocks * b - N
        x_pad = F.pad(x, (0, 0, 0, pad_len)) if pad_len > 0 else x
        x_blocks = x_pad.reshape(B, n_blocks, b, D)

        k_c = self.k_comp(x_blocks.mean(dim=2))
        v_c = self.v_comp(x_blocks.mean(dim=2))
        k_c = k_c.reshape(B, n_blocks, self.n_head, self.d_head).transpose(1, 2)
        v_c = v_c.reshape(B, n_blocks, self.n_head, self.d_head).transpose(1, 2)

        attn = torch.matmul(q, k_c.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v_c)
        return self.out_proj(out.transpose(1, 2).contiguous().reshape(B, N, D))


class SelectedAttention(nn.Module):
    def __init__(self, d_model, n_head, block_size, num_selected):
        super().__init__()
        assert d_model % n_head == 0
        self.n_head = n_head
        self.d_head = d_model // n_head
        self.block_size = block_size
        self.num_selected = max(1, num_selected)
        self.scale = self.d_head ** -0.5
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.gate = nn.Linear(d_model, 1, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        B, N, D = x.shape
        b = self.block_size
        q = self.q_proj(x).reshape(B, N, self.n_head, self.d_head).transpose(1, 2)
        k = self.k_proj(x).reshape(B, N, self.n_head, self.d_head).transpose(1, 2)
        v = self.v_proj(x).reshape(B, N, self.n_head, self.d_head).transpose(1, 2)

        n_blocks = (N + b - 1) // b
        pad_len = n_blocks * b - N

        gate_scores = self.gate(x).squeeze(-1)
        if pad_len > 0:
            gate_scores = F.pad(gate_scores, (0, pad_len), value=-1e9)
        block_imp = gate_scores.reshape(B, n_blocks, b).mean(dim=-1)

        top_k = min(self.num_selected, n_blocks)
        _, top_idx = block_imp.topk(top_k, dim=-1)

        if pad_len > 0:
            k = F.pad(k, (0, 0, 0, pad_len))
            v = F.pad(v, (0, 0, 0, pad_len))
        k_blocks = k.reshape(B, self.n_head, n_blocks, b, self.d_head)
        v_blocks = v.reshape(B, self.n_head, n_blocks, b, self.d_head)

        gather_idx = top_idx[:, None, :, None, None].expand(
            B, self.n_head, top_k, b, self.d_head
        )
        sel_k = k_blocks.gather(2, gather_idx).reshape(
            B, self.n_head, top_k * b, self.d_head
        )
        sel_v = v_blocks.gather(2, gather_idx).reshape(
            B, self.n_head, top_k * b, self.d_head
        )

        attn = torch.matmul(q, sel_k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, sel_v)
        return self.out_proj(out.transpose(1, 2).contiguous().reshape(B, N, D))


class NSparseAttention(nn.Module):
    def __init__(self, d_model, n_head, window_size=4, compress_block=8,
                 select_block=8, num_selected=2):
        super().__init__()
        self.swa = SlidingWindowAttention(d_model, n_head, window_size)
        self.csa = CompressedAttention(d_model, n_head, compress_block)
        self.hca = SelectedAttention(d_model, n_head, select_block, num_selected)
        self.gate = nn.Parameter(torch.tensor([-2.0, -2.0, 2.0]))

    def forward(self, x):
        g = F.softmax(self.gate, dim=0)
        return g[0] * self.swa(x) + g[1] * self.csa(x) + g[2] * self.hca(x)


class DenseAttention(nn.Module):
    def __init__(self, d_model, n_head):
        super().__init__()
        assert d_model % n_head == 0
        self.n_head = n_head
        self.d_head = d_model // n_head
        self.scale = self.d_head ** -0.5
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.n_head, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1)
        out = torch.matmul(attn, v)
        return self.out_proj(out.transpose(1, 2).contiguous().reshape(B, N, D))


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_head, d_ffn, attn_module):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attn = attn_module
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ffn),
            nn.GELU(),
            nn.Linear(d_ffn, d_model),
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class NQSNet(nn.Module):
    def __init__(self, n_orbitals, d_model=64, n_head=4, n_layer=2, d_ffn=128,
                 use_nsa=False, nsa_config=None, max_log_amp=10.0,
                 zero_output=False):
        super().__init__()
        self.n_orbitals = n_orbitals
        self.max_log_amp = max_log_amp

        self.token_embed = nn.Embedding(2, d_model)
        self.pos_embed = nn.Parameter(torch.randn(n_orbitals, d_model) * 0.02)

        layers = []
        for _ in range(n_layer):
            if use_nsa and nsa_config is not None:
                attn = NSparseAttention(
                    d_model, n_head,
                    window_size=_cfg_get(
                        nsa_config,
                        'window_size',
                        _cfg_get(nsa_config, 'sliding_window_size', 4),
                    ),
                    compress_block=_cfg_get(nsa_config, 'compress_block_size', 8),
                    select_block=_cfg_get(nsa_config, 'selection_block_size', 8),
                    num_selected=_cfg_get(nsa_config, 'num_selected_blocks', 2),
                )
            else:
                attn = DenseAttention(d_model, n_head)
            layers.append(TransformerBlock(d_model, n_head, d_ffn, attn))
        self.layers = nn.ModuleList(layers)

        self.log_amp_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

        self._init_weights()
        if zero_output:
            final = self.log_amp_head[-1]
            nn.init.zeros_(final.weight)
            nn.init.zeros_(final.bias)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)
        h = self.token_embed(x) + self.pos_embed
        for layer in self.layers:
            h = layer(h)
        raw = self.log_amp_head(h).squeeze(-1)
        per_token = self.max_log_amp * torch.tanh(raw / self.max_log_amp)
        log_amp = per_token.sum(dim=-1)
        return log_amp


class HubbardNQS(nn.Module):
    def __init__(self, nx, ny, d_model=64, n_head=4, n_layer=2, d_ffn=128,
                 use_nsa=False, nsa_config=None, max_log_amp=10.0,
                 use_gutzwiller=True):
        super().__init__()
        self.nx = nx
        self.ny = ny
        self.n_sites = nx * ny
        self.n_orbitals = 2 * self.n_sites
        self.use_gutzwiller = use_gutzwiller

        self.net = NQSNet(
            self.n_orbitals, d_model, n_head, n_layer, d_ffn,
            use_nsa, nsa_config, max_log_amp, zero_output=True
        )
        self.doublon_penalty_raw = nn.Parameter(torch.tensor(0.2))
        self.spin_jastrow_raw = nn.Parameter(torch.tensor(-0.5))
        self.register_buffer('u_fraction', torch.tensor(0.0))

        sublattice = torch.zeros(self.n_sites, dtype=torch.long)
        for s in range(self.n_sites):
            ix = s % nx
            iy = s // nx
            sublattice[s] = (ix + iy) % 2
        self.register_buffer('sublattice', sublattice)

        pairs = []
        for s in range(self.n_sites):
            ix = s % nx
            iy = s // nx
            right = (ix + 1) % nx + iy * nx
            up = ix + ((iy + 1) % ny) * nx
            for s2 in (right, up):
                pair = tuple(sorted((s, s2)))
                if pair not in pairs:
                    pairs.append(pair)
        self.register_buffer('jastrow_pairs', torch.tensor(pairs, dtype=torch.long))

    def marshall_sign(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)
        n_a = torch.zeros(x.shape[0], dtype=torch.float32, device=x.device)
        for s in range(self.n_sites):
            if self.sublattice[s] == 1:
                n_a += x[:, 2 * s + 1].float()
        return torch.cos(torch.pi * n_a)

    def log_amp(self, x):
        log_amp = self.net(x)
        if self.use_gutzwiller:
            if x.dim() == 1:
                x = x.unsqueeze(0)
            doublons = (x[:, 0::2] * x[:, 1::2]).float().sum(dim=-1)
            penalty = F.softplus(self.doublon_penalty_raw) * self.u_fraction
            log_amp = log_amp - penalty * doublons
            spin_z = x[:, 0::2].float() - x[:, 1::2].float()
            s_i = spin_z[:, self.jastrow_pairs[:, 0]]
            s_j = spin_z[:, self.jastrow_pairs[:, 1]]
            spin_corr = (s_i * s_j).sum(dim=-1)
            afm_weight = F.softplus(self.spin_jastrow_raw) * self.u_fraction
            log_amp = log_amp - afm_weight * spin_corr
        return log_amp

    def set_u_fraction(self, value):
        self.u_fraction.fill_(float(value))

    def log_psi_squared(self, x):
        log_amp = self.log_amp(x)
        return 2.0 * log_amp

    def log_prob(self, x):
        return self.log_psi_squared(x)

    def psi(self, x):
        log_amp = self.log_amp(x)
        sign = self.marshall_sign(x)
        return sign * torch.exp(log_amp)


class SlaterJastrowNQS(nn.Module):
    """Mean-field Slater determinant times neural/Jastrow correlations."""

    def __init__(self, nx, ny, d_model=64, n_head=4, n_layer=2, d_ffn=128,
                 use_nsa=False, nsa_config=None, max_log_amp=2.0,
                 t=1.0, slater_scale=1.0, af_order=0.0):
        super().__init__()
        self.nx = nx
        self.ny = ny
        self.n_sites = nx * ny
        self.n_orbitals = 2 * self.n_sites
        self.n_fill = self.n_sites // 2
        self.slater_scale = slater_scale

        self.net = NQSNet(
            self.n_orbitals, d_model, n_head, n_layer, d_ffn,
            use_nsa, nsa_config, max_log_amp, zero_output=True
        )
        self.doublon_penalty_raw = nn.Parameter(torch.tensor(-0.088))
        self.spin_jastrow_raw = nn.Parameter(torch.tensor(-8.0))
        self.register_buffer('u_fraction', torch.tensor(0.0))
        self.register_buffer('af_order', torch.tensor(float(af_order)))

        self.register_buffer('jastrow_pairs', self._neighbor_pairs())
        self.register_buffer('sublattice_stagger', self._sublattice_stagger())
        up_orb, down_orb = self._mean_field_orbitals(t, af_order)
        self.register_buffer('up_slater_orbitals', up_orb)
        self.register_buffer('down_slater_orbitals', down_orb)

    def _sublattice_stagger(self):
        stagger = torch.empty(self.n_sites, dtype=torch.float32)
        for s in range(self.n_sites):
            ix = s % self.nx
            iy = s // self.nx
            stagger[s] = 1.0 if (ix + iy) % 2 == 0 else -1.0
        return stagger

    def _mean_field_orbitals(self, t, af_order):
        h0 = torch.zeros(self.n_sites, self.n_sites, dtype=torch.float32)
        pairs = self._neighbor_pairs()
        for i, j in pairs.tolist():
            h0[i, j] = -float(t)
            h0[j, i] = -float(t)
        stagger = self._sublattice_stagger()
        af = float(af_order)
        h_up = h0 - af * torch.diag(stagger)
        h_down = h0 + af * torch.diag(stagger)
        _, up_vecs = torch.linalg.eigh(h_up)
        _, down_vecs = torch.linalg.eigh(h_down)
        return (
            up_vecs[:, :self.n_fill].contiguous(),
            down_vecs[:, :self.n_fill].contiguous(),
        )

    def _neighbor_pairs(self):
        pairs = []
        for s in range(self.n_sites):
            ix = s % self.nx
            iy = s // self.nx
            right = (ix + 1) % self.nx + iy * self.nx
            up = ix + ((iy + 1) % self.ny) * self.nx
            for s2 in (right, up):
                pair = tuple(sorted((s, s2)))
                if pair not in pairs:
                    pairs.append(pair)
        return torch.tensor(pairs, dtype=torch.long)

    def _det_logabs_sign(self, occ, orbitals):
        if occ.dim() == 1:
            occ = occ.unsqueeze(0)
        idx = occ.float().topk(self.n_fill, dim=-1).indices.sort(dim=-1).values
        mats = orbitals[idx]
        sign, logabs = torch.linalg.slogdet(mats)
        logabs = torch.where(torch.isfinite(logabs), logabs, torch.full_like(logabs, -30.0))
        sign = torch.where(sign == 0, torch.ones_like(sign), sign)
        return logabs, sign

    def _slater_logabs_sign(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)
        up_log, up_sign = self._det_logabs_sign(x[:, 0::2], self.up_slater_orbitals)
        dn_log, dn_sign = self._det_logabs_sign(x[:, 1::2], self.down_slater_orbitals)
        return up_log + dn_log, up_sign * dn_sign * self._spin_sector_sign(x)

    def _spin_sector_sign(self, x):
        # Determinants are built in grouped spin order; the Fock basis here is
        # interleaved as up0, down0, up1, down1, ...
        up_occ = x[:, 0::2].long()
        down_occ = x[:, 1::2].long()
        down_before = torch.cumsum(down_occ, dim=-1) - down_occ
        inversions = (up_occ * down_before).sum(dim=-1)
        return torch.where(
            inversions % 2 == 0,
            torch.ones_like(inversions, dtype=torch.float32),
            -torch.ones_like(inversions, dtype=torch.float32),
        )

    def set_u_fraction(self, value):
        self.u_fraction.fill_(float(value))

    def set_af_order(self, value, t=1.0):
        up_orb, down_orb = self._mean_field_orbitals(t, value)
        device = self.up_slater_orbitals.device
        self.up_slater_orbitals.copy_(up_orb.to(device))
        self.down_slater_orbitals.copy_(down_orb.to(device))
        self.af_order.fill_(float(value))

    def log_amp(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)
        slater_log, _ = self._slater_logabs_sign(x)
        corr = self.correction_log_amp(x)

        doublons = (x[:, 0::2] * x[:, 1::2]).float().sum(dim=-1)
        penalty = F.softplus(self.doublon_penalty_raw) * self.u_fraction

        spin_z = x[:, 0::2].float() - x[:, 1::2].float()
        s_i = spin_z[:, self.jastrow_pairs[:, 0]]
        s_j = spin_z[:, self.jastrow_pairs[:, 1]]
        spin_corr = (s_i * s_j).sum(dim=-1)
        afm_weight = F.softplus(self.spin_jastrow_raw) * self.u_fraction

        return self.slater_scale * slater_log + corr - penalty * doublons - afm_weight * spin_corr

    def correction_log_amp(self, x):
        return self.net(x)

    def marshall_sign(self, x):
        _, sign = self._slater_logabs_sign(x)
        return sign

    def log_psi_squared(self, x):
        return 2.0 * self.log_amp(x)

    def log_prob(self, x):
        return self.log_psi_squared(x)

    def psi(self, x):
        log_amp = self.log_amp(x)
        sign = self.marshall_sign(x)
        return sign * torch.exp(log_amp)

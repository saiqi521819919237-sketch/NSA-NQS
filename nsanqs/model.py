import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class TokenEmbedding(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.embed = nn.Embedding(2, d_model)

    def forward(self, x):
        return self.embed(x)


class PositionalEncoding(nn.Module):
    def __init__(self, n_orbitals, d_model):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.randn(n_orbitals, d_model) * 0.02)

    def forward(self, x):
        return x + self.pos_embed


class CausalSelfAttention(nn.Module):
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
        qkv = self.qkv(x).reshape(B, N, 3, self.n_head, self.d_head)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        causal_mask = torch.triu(
            torch.ones(N, N, device=x.device, dtype=torch.bool), diagonal=1
        )
        attn = attn.masked_fill(causal_mask, float('-inf'))

        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)

        out = out.transpose(1, 2).contiguous().reshape(B, N, D)
        return self.out_proj(out)


class BidirectionalSelfAttention(nn.Module):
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
        qkv = self.qkv(x).reshape(B, N, 3, self.n_head, self.d_head)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)

        out = out.transpose(1, 2).contiguous().reshape(B, N, D)
        return self.out_proj(out)


def create_nsa_attention(d_model, n_head, dim_head, nsa_config):
    try:
        from .nqs_model import NSparseAttention
    except ImportError:  # Allow running this file directly during quick experiments.
        from nqs_model import NSparseAttention

    return NSparseAttention(
        d_model=d_model,
        n_head=n_head,
        window_size=nsa_config.sliding_window_size,
        compress_block=nsa_config.compress_block_size,
        select_block=nsa_config.selection_block_size,
        num_selected=nsa_config.num_selected_blocks,
    )


class CausalTransformerBlock(nn.Module):
    def __init__(self, d_model, n_head, d_ffn, use_nsa=False, dim_head=32, nsa_config=None):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        if use_nsa and nsa_config is not None:
            self.attn = create_nsa_attention(d_model, n_head, dim_head, nsa_config)
            self._use_nsa = True
        else:
            self.attn = CausalSelfAttention(d_model, n_head)
            self._use_nsa = False

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ffn),
            nn.GELU(),
            nn.Linear(d_ffn, d_model),
        )

    def forward(self, x):
        h = self.norm1(x)
        if self._use_nsa:
            attn_out = self.attn(h)
        else:
            attn_out = self.attn(h)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class BidirectionalTransformerBlock(nn.Module):
    def __init__(self, d_model, n_head, d_ffn, use_nsa=False, dim_head=32, nsa_config=None):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        if use_nsa and nsa_config is not None:
            self.attn = create_nsa_attention(d_model, n_head, dim_head, nsa_config)
            self._use_nsa = True
        else:
            self.attn = BidirectionalSelfAttention(d_model, n_head)
            self._use_nsa = False

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ffn),
            nn.GELU(),
            nn.Linear(d_ffn, d_model),
        )

    def forward(self, x):
        h = self.norm1(x)
        if self._use_nsa:
            attn_out = self.attn(h)
        else:
            attn_out = self.attn(h)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class QiankunNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.n_orbitals = config.n_orbitals
        self.n_sites = config.n_sites

        self.token_embed = TokenEmbedding(config.d_model)
        self.pos_embed = PositionalEncoding(config.n_orbitals, config.d_model)

        self.layers = nn.ModuleList([
            CausalTransformerBlock(
                config.d_model, config.n_head, config.d_ffn,
                use_nsa=config.use_nsa,
                dim_head=config.dim_head,
                nsa_config=config.nsa if config.use_nsa else None,
            )
            for _ in range(config.n_layer)
        ])

        self.output_head = nn.Linear(config.d_model, 2)

        self.use_marshall = True
        sublattice = torch.zeros(config.n_sites, dtype=torch.long)
        for s in range(config.n_sites):
            ix = s % config.nx
            iy = s // config.nx
            sublattice[s] = (ix + iy) % 2
        self.register_buffer('sublattice', sublattice)

        self.phase_mlp = nn.Sequential(
            nn.Linear(config.n_orbitals, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def marshall_sign(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)
        n_a = torch.zeros(x.shape[0], dtype=torch.float32, device=x.device)
        for s in range(self.n_sites):
            if self.sublattice[s] == 1:
                n_a += x[:, 2 * s + 1].float()
        sign = torch.cos(torch.pi * n_a)
        return sign

    def forward(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)

        h = self.token_embed(x)
        h = self.pos_embed(h)

        for layer in self.layers:
            h = layer(h)

        logits = self.output_head(h)
        probs = F.softmax(logits, dim=-1)

        phase = self.phase_mlp(x.float())

        return probs, phase

    def log_amp(self, x):
        probs, _ = self.forward(x)
        x_expanded = x.unsqueeze(-1)
        selected_probs = probs.gather(2, x_expanded).squeeze(-1)
        selected_probs = selected_probs.clamp(min=1e-10)
        log_amp = 0.5 * torch.log(selected_probs).sum(dim=-1)
        return log_amp

    def psi(self, x):
        log_amp = self.log_amp(x)
        _, phase = self.forward(x)
        amp = torch.exp(log_amp)
        phase_val = phase.squeeze(-1)

        if self.use_marshall:
            sign = self.marshall_sign(x)
            return sign * amp * torch.cos(phase_val) + 1j * sign * amp * torch.sin(phase_val)
        else:
            return amp * torch.cos(phase_val) + 1j * amp * torch.sin(phase_val)


class DirectNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.n_orbitals = config.n_orbitals
        self.n_sites = config.n_sites
        self.max_log_amp = getattr(config, "max_log_amp", 10.0)
        self.sign_rule = getattr(config, "sign_rule", "learned")

        self.token_embed = TokenEmbedding(config.d_model)
        self.pos_embed = PositionalEncoding(config.n_orbitals, config.d_model)

        self.layers = nn.ModuleList([
            BidirectionalTransformerBlock(
                config.d_model, config.n_head, config.d_ffn,
                use_nsa=config.use_nsa,
                dim_head=config.dim_head,
                nsa_config=config.nsa if config.use_nsa else None,
            )
            for _ in range(config.n_layer)
        ])

        self.log_amp_head = nn.Sequential(
            nn.LayerNorm(config.d_model),
            nn.Linear(config.d_model, config.d_model),
            nn.GELU(),
            nn.Linear(config.d_model, 1),
        )

        self.sign_head = nn.Sequential(
            nn.LayerNorm(config.d_model),
            nn.Linear(config.d_model, config.d_model),
            nn.GELU(),
            nn.Linear(config.d_model, 1),
        )

        sublattice = torch.zeros(config.n_sites, dtype=torch.long)
        for s in range(config.n_sites):
            ix = s % config.nx
            iy = s // config.nx
            sublattice[s] = (ix + iy) % 2
        self.register_buffer('sublattice', sublattice)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def fixed_marshall_sign(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)
        n_a = torch.zeros(x.shape[0], dtype=torch.float32, device=x.device)
        for s in range(self.n_sites):
            if self.sublattice[s] == 1:
                n_a += x[:, 2 * s + 1].float()
        sign = torch.cos(torch.pi * n_a)
        return sign

    def _features(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)

        h = self.token_embed(x)
        h = self.pos_embed(h)

        for layer in self.layers:
            h = layer(h)

        return h

    def forward(self, x):
        h = self._features(x)
        return self._log_amp_from_features(h)

    def _log_amp_from_features(self, h):
        raw = self.log_amp_head(h).squeeze(-1)
        per_token = self.max_log_amp * torch.tanh(raw / self.max_log_amp)
        log_amp = per_token.sum(dim=-1)
        return log_amp

    def _sign_from_features(self, x, h):
        if self.sign_rule == "marshall":
            return self.fixed_marshall_sign(x)

        sign_raw = self.sign_head(h).squeeze(-1).sum(dim=-1)
        if self.sign_rule == "learned_phase":
            return torch.cos(math.pi * torch.tanh(sign_raw))

        learned = torch.tanh(sign_raw)
        if self.sign_rule == "learned":
            return learned
        if self.sign_rule == "marshall_learned":
            return self.fixed_marshall_sign(x) * learned
        raise ValueError(
            "sign_rule must be one of 'learned_phase', 'learned', "
            "'marshall', or 'marshall_learned'"
        )

    def marshall_sign(self, x):
        h = self._features(x)
        return self._sign_from_features(x, h)

    def psi(self, x):
        h = self._features(x)
        log_amp = self._log_amp_from_features(h)
        sign = self._sign_from_features(x, h)
        return sign * torch.exp(log_amp)

    def log_amp(self, x):
        return self.forward(x)

    def log_prob(self, x):
        h = self._features(x)
        log_amp = self._log_amp_from_features(h)
        sign = self._sign_from_features(x, h)
        return 2.0 * log_amp + 2.0 * torch.log(torch.abs(sign) + 1e-6)

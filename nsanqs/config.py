from dataclasses import dataclass, field


@dataclass
class NSAConfig:
    sliding_window_size: int = 2
    compress_block_size: int = 4
    selection_block_size: int = 4
    num_selected_blocks: int = 2


@dataclass
class Config:
    nx: int = 4
    ny: int = 4
    U: float = 4.0
    t: float = 1.0
    n_electrons: int = -1

    d_model: int = 128
    n_head: int = 4
    n_layer: int = 4
    d_ffn: int = 512
    dim_head: int = 32
    max_log_amp: float = 10.0
    sign_rule: str = "learned"

    use_nsa: bool = False
    nsa: NSAConfig = field(default_factory=NSAConfig)

    batch_size: int = 512
    learning_rate: float = 1e-3
    n_steps: int = 5000
    grad_clip: float = 1.0
    seed: int = 42

    log_every: int = 50
    eval_every: int = 200

    def __post_init__(self):
        n_sites = self.nx * self.ny
        self.n_sites = n_sites
        self.n_orbitals = n_sites * 2
        if self.n_electrons <= 0:
            self.n_electrons = n_sites
        self.n_up = self.n_electrons // 2
        self.n_down = self.n_electrons - self.n_up

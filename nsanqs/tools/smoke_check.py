import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
PACKAGE_PARENT = PROJECT_DIR.parent
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from nsanqs.config import Config, NSAConfig
from nsanqs.hamiltonian import HubbardHamiltonian
from nsanqs.model import DirectNet
from nsanqs.train import generate_all_configs
from nsanqs.vmc_train import compute_eloc


def check_model(use_nsa):
    cfg = Config(
        nx=2,
        ny=2,
        U=4.0,
        t=1.0,
        d_model=16,
        n_head=2,
        n_layer=1,
        d_ffn=32,
        max_log_amp=5.0,
        use_nsa=use_nsa,
        nsa=NSAConfig(
            sliding_window_size=2,
            compress_block_size=2,
            selection_block_size=2,
            num_selected_blocks=1,
        ),
        batch_size=8,
        n_steps=2,
    )
    model = DirectNet(cfg)
    ham = HubbardHamiltonian(cfg.nx, cfg.ny, cfg.U, cfg.t, cfg.n_electrons)
    configs = generate_all_configs(
        cfg.n_orbitals, cfg.n_electrons, cfg.n_up, cfg.n_down
    )[: cfg.batch_size]

    log_amp = model.log_amp(configs)
    eloc = compute_eloc(model, ham, configs)

    assert log_amp.shape == (configs.shape[0],)
    assert eloc.shape == (configs.shape[0],)
    assert bool(eloc.isfinite().all())
    return float(eloc.mean().item())


def main():
    dense_energy = check_model(use_nsa=False)
    nsa_energy = check_model(use_nsa=True)
    print(f"Dense smoke energy: {dense_energy:.6f}")
    print(f"NSA smoke energy:   {nsa_energy:.6f}")
    print("Smoke check passed.")


if __name__ == "__main__":
    main()

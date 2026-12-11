# NSA-NQS: Auditable Neural Quantum States for the 2D Hubbard Model

面向二维 Hubbard 模型的可审计、多 GPU 神经网络量子波函数平台。

This research software snapshot was prepared for the USTC 107 Cup computing-platform competition in August 2026. It implements fermionic neural quantum states and variational Monte Carlo, combining local backflow with a low-rank nonlocal NSA residual and sampler-aware optimization.

## Features

- Complex fermionic wavefunctions and Hubbard Hamiltonians
- Variational Monte Carlo, MCMC and adaptive sampler diagnostics
- Exact diagonalization benchmark for 2×2 lattices
- Three-stage 4×4 training demonstration and multi-GPU workflows
- Checkpoint identity, statistical qualification, frozen ablation evaluation and reproducible reporting

## Getting started

Use Python 3.10 or 3.11 and a PyTorch build appropriate for your CPU/GPU environment.

```bash
python -m pip install -r nsanqs/requirements.txt
python competition_107/validate_bundle.py
```

See [the Chinese platform guide](competition_107/README_CN.md) for the smoke, quick and distributed Slurm workflows. Historical Slurm scripts are templates; select your own cluster account, paths, partition and environment. Where examples use `SLURM_ACCOUNT`, set it to an allocation you are authorized to use.

## Research evidence and limits

The original competition snapshot provides local CPU preflight and 2×2 benchmark records. The short 4×4 run is a workflow demonstration, not a converged ground-state result. Historical larger-lattice evidence is from external compute resources and must not be attributed to the 107 platform. See [historical evidence](competition_107/HISTORICAL_EVIDENCE_CN.md) and [original submission status](competition_107/SUBMISSION_STATUS_CN.md).

The public release retains the frozen numerical implementation, removes a third-party PDF and generalizes cluster-specific configurations. Historical evidence is linked to the original source hash. See [release notes](PUBLIC_RELEASE_NOTES.md).

## Release status

Released under the [MIT License](LICENSE). Original research and implementation are credited to the NSA-NQS project contributors.

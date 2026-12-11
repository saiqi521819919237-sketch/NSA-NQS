import torch
import torch.nn.functional as F


@torch.no_grad()
def autoregressive_sample(model, n_samples, n_orbitals, n_electrons, device='cpu'):
    was_training = model.training
    model.eval()
    x = torch.zeros(n_samples, n_orbitals, dtype=torch.long, device=device)
    e_count = torch.zeros(n_samples, dtype=torch.long, device=device)

    for i in range(n_orbitals):
        probs, _ = model(x)
        p_i = probs[:, i, :].clone()

        remaining = n_orbitals - i - 1

        mask_full = e_count >= n_electrons
        p_i[mask_full, 1] = 0.0

        mask_must = (remaining + e_count) < n_electrons
        p_i[mask_must, 0] = 0.0

        p_i = p_i.clamp(min=1e-10)
        p_sum = p_i.sum(dim=-1, keepdim=True)
        p_i = p_i / p_sum

        sampled = torch.multinomial(p_i, 1).squeeze(-1)
        x[:, i] = sampled
        e_count += sampled

    model.train(was_training)
    return x


@torch.no_grad()
def metropolis_sample(model, n_samples, n_orbitals, n_electrons,
                      n_thermalize=500, n_between=10, device='cpu'):
    was_training = model.training
    model.eval()

    n_chains = min(n_samples, 64)
    samples_per_chain = (n_samples + n_chains - 1) // n_chains

    chains = _init_chains(n_chains, n_orbitals, n_electrons, device)

    for _ in range(n_thermalize):
        chains = _mh_step_batch(model, chains, n_orbitals)

    all_samples = []
    for _ in range(samples_per_chain):
        for _ in range(n_between):
            chains = _mh_step_batch(model, chains, n_orbitals)
        all_samples.append(chains.clone())

    samples = torch.cat(all_samples, dim=0)[:n_samples]
    model.train(was_training)
    return samples


def _init_chains(n_chains, n_orbitals, n_electrons, device):
    chains = torch.zeros(n_chains, n_orbitals, dtype=torch.long, device=device)
    for c in range(n_chains):
        perm = torch.randperm(n_orbitals)[:n_electrons]
        chains[c, perm] = 1
    return chains


def _mh_step_batch(model, chains, n_orbitals):
    n_chains = chains.shape[0]

    chains_new = chains.clone()
    for c in range(n_chains):
        occupied = (chains[c] == 1).nonzero(as_tuple=True)[0]
        empty = (chains[c] == 0).nonzero(as_tuple=True)[0]
        if len(occupied) == 0 or len(empty) == 0:
            continue
        i = occupied[torch.randint(len(occupied), (1,))].item()
        j = empty[torch.randint(len(empty), (1,))].item()
        chains_new[c, i] = 0
        chains_new[c, j] = 1

    psi_old = model.psi(chains)
    psi_new = model.psi(chains_new)

    psi_old_sq = (psi_old.conj() * psi_old).real
    psi_new_sq = (psi_new.conj() * psi_new).real

    ratio = torch.clamp(psi_new_sq / (psi_old_sq + 1e-30), max=1.0)
    accept = torch.rand(n_chains, device=chains.device) < ratio

    result = torch.where(
        accept.unsqueeze(1).expand_as(chains),
        chains_new,
        chains
    )
    return result


def validate_samples(samples, n_electrons):
    e_counts = samples.sum(dim=-1)
    correct = (e_counts == n_electrons).all()
    unique = len(torch.unique(samples, dim=0))
    return correct.item(), unique

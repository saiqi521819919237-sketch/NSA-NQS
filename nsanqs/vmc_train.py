import torch


class RobustMCMC:
    def __init__(self, n_chains, n_orbitals, n_electrons, hamiltonian=None,
                 n_flips=2, device='cpu', n_up=None, n_down=None,
                 spin_exchange_prob=0.5, global_exchange_prob=0.0,
                 init_mode='single'):
        self.n_chains = n_chains
        self.n_orbitals = n_orbitals
        self.n_electrons = n_electrons
        self.n_sites = n_orbitals // 2
        self.n_up = n_electrons // 2 if n_up is None else n_up
        self.n_down = n_electrons - self.n_up if n_down is None else n_down
        self.n_flips = n_flips
        self.device = device
        self.spin_exchange_prob = spin_exchange_prob
        self.global_exchange_prob = global_exchange_prob
        self.init_mode = init_mode
        self.chains = self._init_chains()
        self.accept_rate = 0.0
        self._consecutive_low = 0
        self._spc = 0

        if (hamiltonian is not None
                and hasattr(hamiltonian, '_hop_clusters')
                and len(hamiltonian._hop_clusters) > 0):
            self.hop_clusters = torch.tensor(
                hamiltonian._hop_clusters, dtype=torch.long, device=device
            )
            self.n_clusters = self.hop_clusters.shape[0]
            self.site_pairs = torch.tensor(
                hamiltonian._neighbor_pairs, dtype=torch.long, device=device
            )
            self.n_site_pairs = self.site_pairs.shape[0]
            self._use_exchange = True
        else:
            self.hop_clusters = None
            self.n_clusters = 0
            self.site_pairs = None
            self.n_site_pairs = 0
            self._use_exchange = False

    def _init_chains(self, init_mode=None):
        init_mode = self.init_mode if init_mode is None else init_mode
        chains = torch.zeros(
            self.n_chains, self.n_orbitals, dtype=torch.long, device=self.device
        )
        up_orbitals = torch.arange(0, self.n_orbitals, 2, device=self.device)
        down_orbitals = torch.arange(1, self.n_orbitals, 2, device=self.device)
        for c in range(self.n_chains):
            if init_mode == 'single' and self.n_up + self.n_down == self.n_sites:
                up_sites = torch.randperm(self.n_sites, device=self.device)[:self.n_up]
                is_up = torch.zeros(self.n_sites, dtype=torch.bool, device=self.device)
                is_up[up_sites] = True
                sites = torch.arange(self.n_sites, device=self.device)
                chains[c, 2 * sites[is_up]] = 1
                chains[c, 2 * sites[~is_up] + 1] = 1
            else:
                up_perm = up_orbitals[
                    torch.randperm(self.n_sites, device=self.device)[:self.n_up]
                ]
                down_perm = down_orbitals[
                    torch.randperm(self.n_sites, device=self.device)[:self.n_down]
                ]
                chains[c, up_perm] = 1
                chains[c, down_perm] = 1
        return chains

    def reset_chains(self, init_mode=None):
        if init_mode is not None:
            self.init_mode = init_mode
        self.chains = self._init_chains()

    @torch.no_grad()
    def thermalize(self, model, n_steps=200):
        was_training = model.training
        model.eval()
        for _ in range(n_steps):
            self._step(model)
        model.train(was_training)

    @torch.no_grad()
    def sample(self, model, n_samples, n_between=5, min_accept=0.05):
        was_training = model.training
        model.eval()
        spc = (n_samples + self.n_chains - 1) // self.n_chains
        self._spc = spc
        all_samples = []
        total_accept = 0
        total_proposals = 0

        for _ in range(spc):
            for _ in range(n_between):
                n_acc = self._step(model, return_accept_count=True)
                total_accept += n_acc
                total_proposals += self.n_chains
            all_samples.append(self.chains.clone())

        self.accept_rate = total_accept / max(total_proposals, 1)

        if self.accept_rate < min_accept:
            self._consecutive_low += 1
            if self._consecutive_low >= 3:
                self.reset_chains()
                self._consecutive_low = 0
                for _ in range(50):
                    self._step(model)
        else:
            self._consecutive_low = 0

        samples = torch.cat(all_samples, dim=0)[:n_samples]
        model.train(was_training)
        return samples

    def _step(self, model, return_accept_count=False):
        n_c = self.chains.shape[0]
        chains_new = self.chains.clone()

        if self._use_exchange:
            for _ in range(self.n_flips):
                move_type = torch.rand((), device=self.device)
                if (
                        self.n_site_pairs > 0
                        and move_type < self.spin_exchange_prob):
                    pair_idx = torch.randint(
                        self.n_site_pairs, (n_c,), device=self.device
                    )
                    s1 = self.site_pairs[pair_idx, 0]
                    s2 = self.site_pairs[pair_idx, 1]
                    idx = torch.arange(n_c, device=self.device)

                    s1_up = chains_new[idx, 2 * s1]
                    s1_dn = chains_new[idx, 2 * s1 + 1]
                    s2_up = chains_new[idx, 2 * s2]
                    s2_dn = chains_new[idx, 2 * s2 + 1]

                    opposite_single = (
                        ((s1_up == 1) & (s1_dn == 0) & (s2_up == 0) & (s2_dn == 1))
                        | ((s1_up == 0) & (s1_dn == 1) & (s2_up == 1) & (s2_dn == 0))
                    )

                    chains_new[idx, 2 * s1] = torch.where(opposite_single, s2_up, s1_up)
                    chains_new[idx, 2 * s1 + 1] = torch.where(opposite_single, s2_dn, s1_dn)
                    chains_new[idx, 2 * s2] = torch.where(opposite_single, s1_up, s2_up)
                    chains_new[idx, 2 * s2 + 1] = torch.where(opposite_single, s1_dn, s2_dn)
                elif move_type < self.spin_exchange_prob + self.global_exchange_prob:
                    spin = torch.randint(2, (n_c,), device=self.device)
                    orbitals = torch.arange(self.n_orbitals, device=self.device).unsqueeze(0)
                    spin_mask = (orbitals % 2) == spin.unsqueeze(1)
                    occ_mask = ((chains_new == 1) & spin_mask).float()
                    emp_mask = ((chains_new == 0) & spin_mask).float()
                    rand_occ = torch.rand_like(occ_mask) * occ_mask
                    rand_emp = torch.rand_like(emp_mask) * emp_mask
                    remove_pos = rand_occ.argmax(dim=-1)
                    add_pos = rand_emp.argmax(dim=-1)
                    idx = torch.arange(n_c, device=self.device)
                    chains_new[idx, remove_pos] = 0
                    chains_new[idx, add_pos] = 1
                else:
                    cluster_idx = torch.randint(
                        self.n_clusters, (n_c,), device=self.device
                    )
                    oi = self.hop_clusters[cluster_idx, 0]
                    oj = self.hop_clusters[cluster_idx, 1]

                    idx = torch.arange(n_c, device=self.device)
                    val_oi = chains_new[idx, oi]
                    val_oj = chains_new[idx, oj]
                    hoppable = val_oi != val_oj

                    chains_new[idx, oi] = torch.where(hoppable, val_oj, val_oi)
                    chains_new[idx, oj] = torch.where(hoppable, val_oi, val_oj)
        else:
            for _ in range(self.n_flips):
                spin = torch.randint(2, (n_c,), device=self.device)
                orbitals = torch.arange(self.n_orbitals, device=self.device).unsqueeze(0)
                spin_mask = (orbitals % 2) == spin.unsqueeze(1)
                occ_mask = ((chains_new == 1) & spin_mask).float()
                emp_mask = ((chains_new == 0) & spin_mask).float()
                rand_occ = torch.rand_like(occ_mask) * occ_mask
                rand_emp = torch.rand_like(emp_mask) * emp_mask
                remove_pos = rand_occ.argmax(dim=-1)
                add_pos = rand_emp.argmax(dim=-1)
                idx = torch.arange(n_c, device=self.device)
                chains_new[idx, remove_pos] = 0
                chains_new[idx, add_pos] = 1

        if hasattr(model, "log_prob"):
            log_prob_old = model.log_prob(self.chains)
            log_prob_new = model.log_prob(chains_new)
            log_ratio = log_prob_new - log_prob_old
        else:
            log_amp_old = model.log_amp(self.chains)
            log_amp_new = model.log_amp(chains_new)
            log_ratio = 2.0 * (log_amp_new - log_amp_old)

        log_ratio = torch.clamp(log_ratio, min=-20.0, max=20.0)
        accept_prob = torch.exp(log_ratio)
        accept_prob = torch.clamp(accept_prob, min=0.0, max=1.0)

        moved = (chains_new != self.chains).any(dim=-1)
        accept_mask = torch.rand(n_c, device=self.device) < accept_prob

        self.chains = torch.where(
            accept_mask.unsqueeze(1).expand_as(self.chains),
            chains_new,
            self.chains,
        )

        if return_accept_count:
            return (accept_mask & moved).sum().item()
        return None


def fermion_sign_batch(x_batch, orb_from, orb_to):
    lo = min(orb_from, orb_to)
    hi = max(orb_from, orb_to)
    if hi - lo <= 1:
        return torch.ones(x_batch.shape[0], dtype=torch.float32, device=x_batch.device)
    between = x_batch[:, lo + 1:hi].float()
    count = between.sum(dim=-1)
    return torch.where(count % 2 == 0, 1.0, -1.0)


def compute_eloc(model, ham, x_batch, chunk_size=256,
                 log_ratio_clip=5.0, contribution_clip=100.0):
    n = x_batch.shape[0]
    with torch.no_grad():
        log_amp_x = model.log_amp(x_batch)
        sign_x = model.marshall_sign(x_batch)

        onsite_e = torch.zeros(n, dtype=torch.float32, device=x_batch.device)
        for s in range(ham.n_sites):
            both_occ = (x_batch[:, 2 * s] == 1) & (x_batch[:, 2 * s + 1] == 1)
            onsite_e += both_occ.float() * ham.U

        all_xp, all_hv, all_bi = [], [], []
        for s1, s2 in ham._neighbor_pairs:
            for spin_idx in [0, 1]:
                oi = 2 * s1 + spin_idx
                oj = 2 * s2 + spin_idx
                for src, dst in [(oj, oi), (oi, oj)]:
                    mask = (x_batch[:, src] == 1) & (x_batch[:, dst] == 0)
                    if mask.any():
                        sel = mask.nonzero(as_tuple=True)[0]
                        xp = x_batch[sel].clone()
                        xp[:, src] = 0
                        xp[:, dst] = 1
                        signs = fermion_sign_batch(x_batch[sel], src, dst)
                        all_xp.append(xp)
                        all_hv.append(-ham.t * signs)
                        all_bi.append(sel)

        eloc = onsite_e.clone()
        if all_xp:
            xp_all = torch.cat(all_xp)
            hv_all = torch.cat(all_hv)
            bi_all = torch.cat(all_bi)

            log_amp_p_parts = []
            sign_p_parts = []
            for s in range(0, len(xp_all), chunk_size):
                chunk = xp_all[s:s + chunk_size]
                log_amp_p_parts.append(model.log_amp(chunk))
                sign_p_parts.append(model.marshall_sign(chunk))
            log_amp_p = torch.cat(log_amp_p_parts)
            sign_p = torch.cat(sign_p_parts)

            log_amp_diff = log_amp_p - log_amp_x[bi_all]
            log_amp_diff = torch.clamp(
                log_amp_diff, min=-log_ratio_clip, max=log_ratio_clip
            )
            amp_ratio = torch.exp(log_amp_diff)

            sign_ratio = sign_p / (sign_x[bi_all] + 1e-6)
            sign_ratio = torch.clamp(sign_ratio, min=-100.0, max=100.0)

            ratios = hv_all * sign_ratio * amp_ratio
            ratios = torch.clamp(
                ratios, min=-contribution_clip, max=contribution_clip
            )

            valid = torch.isfinite(ratios)
            if valid.any():
                eloc = eloc.index_add(0, bi_all[valid], ratios[valid])

    return eloc


def compute_rhat(eloc_per_chain):
    if eloc_per_chain.dim() != 2 or eloc_per_chain.shape[0] < 2:
        return float('nan')
    M = eloc_per_chain.shape[0]
    N = eloc_per_chain.shape[1]
    if N < 2:
        return float('nan')
    chain_means = eloc_per_chain.mean(dim=1)
    chain_vars = eloc_per_chain.var(dim=1, unbiased=True)
    W = chain_vars.mean()
    B = N * chain_means.var(unbiased=True)
    if W < 1e-12:
        return 1.0
    var_hat = (N - 1) / N * W + B / N
    rhat = (var_hat / W).sqrt().item()
    return rhat


def compute_ess(eloc_per_chain):
    if eloc_per_chain.dim() != 2:
        return float('nan')
    M = eloc_per_chain.shape[0]
    N = eloc_per_chain.shape[1]
    total = M * N
    if total < 2:
        return float(total)
    x = eloc_per_chain - eloc_per_chain.mean()
    var = x.var()
    if var < 1e-12:
        return float(total)
    rho_sum = 0.0
    for k in range(1, N):
        if N - k <= 0:
            break
        rho_k = (x[:, :-k] * x[:, k:]).mean() / var
        if rho_k < 0.05:
            break
        rho_sum += rho_k.item()
    tau = 1.0 + 2.0 * rho_sum
    ess = total / max(tau, 1.0)
    return max(1.0, ess)

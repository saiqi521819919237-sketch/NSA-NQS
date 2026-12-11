from __future__ import annotations

from collections import defaultdict
import math

import torch

from .model import SamplerAwareNSANQS
from .physics import ConnectedMoveCache, HamiltonianTerm
from .profiling import StepCostLedger, measured


class ControlVariateLocalEnergy:
    def __init__(self, model: SamplerAwareNSANQS, residual_samples: int = 32,
                 exact: bool = False, seed: int = 1234,
                 local_reference_min_logabs_margin: float = 20.0,
                 audit_full_probability: float = 0.01,
                 move_cache: ConnectedMoveCache | None = None,
                 batch_candidates: bool = True):
        self.model = model
        self.residual_samples = residual_samples
        self.exact = exact
        self.local_reference_min_logabs_margin = local_reference_min_logabs_margin
        if not 0 <= audit_full_probability <= 1:
            raise ValueError("audit_full_probability must lie in [0, 1]")
        self.audit_full_probability = audit_full_probability
        self.move_cache = move_cache or ConnectedMoveCache(model.geometry)
        self.batch_candidates = bool(batch_candidates)
        self.generator = torch.Generator(device=next(model.parameters()).device.type).manual_seed(seed)
        self.audit_generator = torch.Generator(
            device=next(model.parameters()).device.type
        ).manual_seed(seed + 100_003)
        self.num_connected = 0
        self.num_local_ratios = 0
        self.num_full_ratios = 0
        self.num_exact_fallbacks = 0
        self.num_audits = 0
        self.num_audit_full_ratios = 0
        self.audit_error_real_sum = 0.0
        self.audit_error_real_sq_sum = 0.0
        self.audit_error_imag_sum = 0.0
        self.audit_error_imag_sq_sum = 0.0
        self.audit_records: list[dict[str, float | int | bool]] = []
        self.max_audit_records = 512

    def counter_snapshot(self) -> dict[str, int]:
        return {
            "connected_terms": self.num_connected,
            "local_ratio_evals": self.num_local_ratios,
            "full_ratio_evals": self.num_full_ratios,
            "exact_fallbacks": self.num_exact_fallbacks,
            "audits": self.num_audits,
            "audit_full_ratio_evals": self.num_audit_full_ratios,
        }

    def state_dict(self) -> dict[str, object]:
        state: dict[str, object] = self.counter_snapshot()
        state.update({
            "generator_state": self.generator.get_state(),
            "audit_generator_state": self.audit_generator.get_state(),
            "audit_error_real_sum": self.audit_error_real_sum,
            "audit_error_real_sq_sum": self.audit_error_real_sq_sum,
            "audit_error_imag_sum": self.audit_error_imag_sum,
            "audit_error_imag_sq_sum": self.audit_error_imag_sq_sum,
            "audit_records": list(self.audit_records),
            "batch_candidates": self.batch_candidates,
            "exact": self.exact,
        })
        return state

    def load_state_dict(self, state: dict[str, object]):
        self.generator.set_state(state["generator_state"].cpu())
        self.audit_generator.set_state(state["audit_generator_state"].cpu())
        self.num_connected = int(state["connected_terms"])
        self.num_local_ratios = int(state["local_ratio_evals"])
        self.num_full_ratios = int(state["full_ratio_evals"])
        self.num_exact_fallbacks = int(state["exact_fallbacks"])
        self.num_audits = int(state["audits"])
        self.num_audit_full_ratios = int(state["audit_full_ratio_evals"])
        self.audit_error_real_sum = float(state["audit_error_real_sum"])
        self.audit_error_real_sq_sum = float(state["audit_error_real_sq_sum"])
        self.audit_error_imag_sum = float(state["audit_error_imag_sum"])
        self.audit_error_imag_sq_sum = float(state["audit_error_imag_sq_sum"])
        self.audit_records = [
            dict(record) for record in state.get("audit_records", [])
        ][-self.max_audit_records:]
        restored_batch_candidates = bool(
            state.get("batch_candidates", self.batch_candidates)
        )
        if restored_batch_candidates != self.batch_candidates:
            raise ValueError("restored local-energy batching mode differs")
        self.exact = bool(state["exact"])

    def interval_diagnostics(
        self, start: dict[str, int], sample_count: int
    ) -> dict[str, int | float | bool]:
        if sample_count <= 0:
            raise ValueError("sample_count must be positive")
        current = self.counter_snapshot()
        delta = {key: current[key] - start[key] for key in current}
        fallback_fraction = delta["exact_fallbacks"] / sample_count
        return {
            "step_connected_terms": delta["connected_terms"],
            "step_local_ratio_evals": delta["local_ratio_evals"],
            "step_full_ratio_evals": delta["full_ratio_evals"],
            "step_exact_local_energy_fallbacks": delta["exact_fallbacks"],
            "step_exact_fallback_fraction": fallback_fraction,
            "step_audits": delta["audits"],
            "step_audit_full_ratio_evals": delta["audit_full_ratio_evals"],
            "local_reference_degraded": fallback_fraction > 0.25,
        }

    @torch.no_grad()
    def _exact_one(self, config: torch.Tensor, current_full: torch.Tensor | None = None,
                   count_connected: bool = True, ratio_counter: str = "primary"):
        diagonal, terms = self.move_cache.get(config)
        if count_connected:
            self.num_connected += len(terms)
        if not terms:
            return torch.tensor(complex(diagonal), device=config.device, dtype=torch.complex64)
        candidates = torch.stack([term.new_config for term in terms])
        if current_full is None:
            current_full = self.model.log_psi_full(config.unsqueeze(0))[0]
        ratios = torch.exp(self.model.log_psi_full(candidates) - current_full)
        h = torch.tensor([term.value for term in terms], device=config.device, dtype=ratios.dtype)
        if ratio_counter == "primary":
            self.num_full_ratios += len(terms)
        elif ratio_counter == "audit":
            self.num_audit_full_ratios += len(terms)
        else:
            raise ValueError(f"unknown ratio counter: {ratio_counter}")
        return diagonal + torch.sum(h * ratios)

    @torch.no_grad()
    def _stochastic_one(self, config: torch.Tensor):
        diagonal, terms = self.move_cache.get(config)
        self.num_connected += len(terms)
        if not terms:
            return torch.tensor(complex(diagonal), device=config.device, dtype=torch.complex64)
        current_state = self.model.forward_local(config.unsqueeze(0))
        current_local = current_state.log_psi_local
        current_full, _ = self.model.complete_with_nsa(current_state)
        if self.exact or self.residual_samples >= len(terms):
            return self._exact_one(config, current_full[0], count_connected=False)
        local_reference_safe = (
            bool(self.model.surrogate_local_reference_reliable)
            and bool(torch.isfinite(current_local[0].real) & torch.isfinite(current_local[0].imag))
            and bool(
                current_local[0].real
                >= self.model.surrogate_median_logabs - self.local_reference_min_logabs_margin
            )
        )
        if not local_reference_safe:
            self.num_exact_fallbacks += 1
            return self._exact_one(config, current_full[0], count_connected=False)
        candidates = torch.stack([term.new_config for term in terms])
        candidate_state = self.model.forward_local(candidates)
        candidate_local = candidate_state.log_psi_local
        self.num_local_ratios += len(terms)
        ratio0 = torch.exp(candidate_local - current_local[0])
        if (
            not bool(torch.all(torch.isfinite(ratio0.real)))
            or not bool(torch.all(torch.isfinite(ratio0.imag)))
            or bool(torch.any(ratio0.abs() > 1e6))
        ):
            self.num_exact_fallbacks += 1
            return self._exact_one(config, current_full[0], count_connected=False)
        h = torch.tensor([term.value for term in terms], device=config.device, dtype=ratio0.dtype)
        baseline = diagonal + torch.sum(h * ratio0)

        strata = defaultdict(list)
        for i, term in enumerate(terms):
            strata[(term.spin, term.hop_type)].append(i)
        if self.residual_samples < len(strata):
            self.num_exact_fallbacks += 1
            return self._exact_one(config, current_full[0], count_connected=False)
        scores = (h * ratio0).abs().float() + 1e-6
        total_score = sum(float(scores[idx].sum()) for idx in strata.values())
        allocation = {key: 1 for key in strata}
        remaining = self.residual_samples - len(strata)
        keys = list(strata)
        if remaining:
            weights = torch.tensor(
                [float(scores[strata[key]].sum()) for key in keys],
                device=config.device,
                dtype=torch.float64,
            )
            weights = weights / max(total_score, 1e-12)
            ideal_extra = weights * remaining
            extra = torch.floor(ideal_extra).long()
            leftover = remaining - int(extra.sum())
            if leftover:
                fractional = ideal_extra - extra
                # Stable index-sized tie break makes the allocation exactly
                # reproducible across checkpoint resume and devices.
                tie = torch.arange(
                    len(keys), device=config.device, dtype=torch.float64
                ) * (-torch.finfo(torch.float64).eps)
                order = torch.argsort(fractional + tie, descending=True)
                extra[order[:leftover]] += 1
            for key, count in zip(keys, extra.tolist()):
                allocation[key] += count

        draws = []
        draw_probabilities = []
        draw_strata = []
        for key, indices in strata.items():
            idx_tensor = torch.tensor(indices, device=config.device)
            probabilities = scores[idx_tensor]
            probabilities = 0.99 * probabilities / probabilities.sum() + 0.01 / len(indices)
            chosen_local = torch.multinomial(
                probabilities, allocation[key], replacement=True, generator=self.generator
            )
            for loc in chosen_local.tolist():
                draws.append(indices[loc])
                draw_probabilities.append(probabilities[loc])
                draw_strata.append(key)

        unique, inverse = torch.unique(torch.tensor(draws, device=config.device), return_inverse=True)
        selected_state = candidate_state.index_select(unique)
        selected_full, _ = self.model.complete_with_nsa(selected_state)
        ratio_full_unique = torch.exp(selected_full - current_full[0])
        delta_draw = h[torch.tensor(draws, device=config.device)] * (
            ratio_full_unique[inverse] - ratio0[torch.tensor(draws, device=config.device)]
        )
        self.num_full_ratios += len(unique)
        residual = torch.zeros((), dtype=ratio0.dtype, device=config.device)
        offset = 0
        for key in keys:
            count = allocation[key]
            probs = torch.stack(draw_probabilities[offset:offset + count]).to(config.device)
            residual = residual + torch.mean(delta_draw[offset:offset + count] / probs)
            offset += count
        return baseline + residual

    def _record_audit(
        self,
        value: torch.Tensor,
        exact: torch.Tensor,
        *,
        used_exact_fallback: bool,
    ) -> None:
        error = value - exact
        error_real = float(error.real)
        error_imag = float(error.imag)
        self.num_audits += 1
        self.audit_error_real_sum += error_real
        self.audit_error_real_sq_sum += error_real * error_real
        self.audit_error_imag_sum += error_imag
        self.audit_error_imag_sq_sum += error_imag * error_imag
        self.audit_records.append({
            "error_real": error_real,
            "error_imag": error_imag,
            "exact_real": float(exact.real),
            "exact_imag": float(exact.imag),
            "residual_samples": int(self.residual_samples),
            "used_exact_fallback": bool(used_exact_fallback),
        })
        if len(self.audit_records) > self.max_audit_records:
            del self.audit_records[:-self.max_audit_records]

    @torch.no_grad()
    def estimate(
        self,
        configs: torch.Tensor,
        cost_ledger: StepCostLedger | None = None,
    ) -> torch.Tensor:
        with measured(cost_ledger, "local_energy_total"):
            if self.batch_candidates:
                return self._estimate_batched(configs, cost_ledger=cost_ledger)
            return self._estimate_sequential(configs)

    @torch.no_grad()
    def _estimate_sequential(self, configs: torch.Tensor) -> torch.Tensor:
        values = []
        for config in configs:
            fallback_before = self.num_exact_fallbacks
            value = self._exact_one(config) if self.exact else self._stochastic_one(config)
            used_exact_fallback = self.num_exact_fallbacks > fallback_before
            values.append(value)
            should_audit = (
                not self.exact
                and self.audit_full_probability > 0
                and bool(
                    torch.rand(
                        (), generator=self.audit_generator, device=config.device
                    ) < self.audit_full_probability
                )
            )
            if should_audit:
                exact = self._exact_one(
                    config, count_connected=False, ratio_counter="audit"
                )
                self._record_audit(
                    value, exact, used_exact_fallback=used_exact_fallback
                )
        return torch.stack(values)

    @torch.no_grad()
    def _estimate_batched(
        self,
        configs: torch.Tensor,
        *,
        cost_ledger: StepCostLedger | None = None,
    ) -> torch.Tensor:
        """Batch deterministic forwards while preserving per-config RNG draws."""

        if configs.ndim == 1:
            configs = configs.unsqueeze(0)
        if len(configs) == 0:
            raise ValueError("local-energy batch must be nonempty")
        with measured(cost_ledger, "connected_move_build"):
            connected = [self.move_cache.get(config) for config in configs]
        self.num_connected += sum(len(terms) for _, terms in connected)

        with measured(cost_ledger, "local_energy_baseline"):
            current_state = self.model.forward_local(configs)
            candidate_offsets = []
            all_candidates = []
            offset = 0
            for _, terms in connected:
                candidate_offsets.append(offset)
                all_candidates.extend(term.new_config for term in terms)
                offset += len(terms)
            candidate_state = (
                self.model.forward_local(torch.stack(all_candidates))
                if all_candidates else None
            )
        with measured(cost_ledger, "local_energy_current_full"):
            current_full, _ = self.model.complete_with_nsa(current_state)

        values = [
            torch.tensor(
                complex(diagonal), device=configs.device, dtype=current_full.dtype
            )
            for diagonal, _ in connected
        ]
        used_exact_fallback = [False] * len(configs)
        exact_owners = []
        stochastic_plans = []

        for owner, (diagonal, terms) in enumerate(connected):
            if not terms:
                continue
            start = candidate_offsets[owner]
            stop = start + len(terms)
            if self.exact:
                exact_owners.append(owner)
                continue
            current_local = current_state.log_psi_local[owner]
            local_reference_safe = (
                bool(self.model.surrogate_local_reference_reliable)
                and bool(torch.isfinite(current_local.real) & torch.isfinite(current_local.imag))
                and bool(
                    current_local.real
                    >= self.model.surrogate_median_logabs
                    - self.local_reference_min_logabs_margin
                )
            )
            if not local_reference_safe:
                self.num_exact_fallbacks += 1
                used_exact_fallback[owner] = True
                exact_owners.append(owner)
                continue
            candidate_local = candidate_state.log_psi_local[start:stop]
            self.num_local_ratios += len(terms)
            ratio0 = torch.exp(candidate_local - current_local)
            if (
                not bool(torch.all(torch.isfinite(ratio0.real)))
                or not bool(torch.all(torch.isfinite(ratio0.imag)))
                or bool(torch.any(ratio0.abs() > 1e6))
            ):
                self.num_exact_fallbacks += 1
                used_exact_fallback[owner] = True
                exact_owners.append(owner)
                continue
            h = torch.tensor(
                [term.value for term in terms],
                device=configs.device,
                dtype=ratio0.dtype,
            )
            baseline = diagonal + torch.sum(h * ratio0)
            strata = defaultdict(list)
            for term_index, term in enumerate(terms):
                strata[(term.spin, term.hop_type)].append(term_index)
            if self.residual_samples < len(strata):
                self.num_exact_fallbacks += 1
                used_exact_fallback[owner] = True
                exact_owners.append(owner)
                continue
            scores = (h * ratio0).abs().float() + 1e-6
            keys = list(strata)
            allocation = {key: 1 for key in keys}
            remaining = self.residual_samples - len(keys)
            if remaining:
                stratum_scores = torch.tensor(
                    [float(scores[strata[key]].sum()) for key in keys],
                    device=configs.device,
                    dtype=torch.float64,
                )
                stratum_scores /= stratum_scores.sum().clamp_min(1e-12)
                ideal_extra = stratum_scores * remaining
                extra = torch.floor(ideal_extra).long()
                leftover = remaining - int(extra.sum())
                if leftover:
                    fractional = ideal_extra - extra
                    tie = torch.arange(
                        len(keys), device=configs.device, dtype=torch.float64
                    ) * (-torch.finfo(torch.float64).eps)
                    order = torch.argsort(fractional + tie, descending=True)
                    extra[order[:leftover]] += 1
                for key, count in zip(keys, extra.tolist()):
                    allocation[key] += count
            draws = []
            draw_probabilities = []
            for key in keys:
                indices = strata[key]
                idx_tensor = torch.tensor(indices, device=configs.device)
                probabilities = scores[idx_tensor]
                probabilities = (
                    0.99 * probabilities / probabilities.sum()
                    + 0.01 / len(indices)
                )
                chosen = torch.multinomial(
                    probabilities,
                    allocation[key],
                    replacement=True,
                    generator=self.generator,
                )
                for location in chosen.tolist():
                    draws.append(indices[location])
                    draw_probabilities.append(probabilities[location])
            draw_tensor = torch.tensor(draws, device=configs.device)
            unique, inverse = torch.unique(draw_tensor, return_inverse=True)
            stochastic_plans.append({
                "owner": owner,
                "baseline": baseline,
                "h": h,
                "ratio0": ratio0,
                "keys": keys,
                "allocation": allocation,
                "draw_tensor": draw_tensor,
                "draw_probabilities": torch.stack(draw_probabilities),
                "inverse": inverse,
                "selected_global_indices": unique + start,
            })

        with measured(cost_ledger, "local_energy_exact_or_fallback"):
            if exact_owners:
                exact_indices = torch.cat([
                    torch.arange(
                        candidate_offsets[owner],
                        candidate_offsets[owner] + len(connected[owner][1]),
                        device=configs.device,
                    )
                    for owner in exact_owners
                ])
                exact_state = candidate_state.index_select(exact_indices)
                exact_full, _ = self.model.complete_with_nsa(exact_state)
                cursor = 0
                for owner in exact_owners:
                    diagonal, terms = connected[owner]
                    count = len(terms)
                    ratios = torch.exp(
                        exact_full[cursor:cursor + count] - current_full[owner]
                    )
                    h = torch.tensor(
                        [term.value for term in terms],
                        device=configs.device,
                        dtype=ratios.dtype,
                    )
                    values[owner] = diagonal + torch.sum(h * ratios)
                    cursor += count
                    self.num_full_ratios += count

        with measured(cost_ledger, "local_energy_residual"):
            if stochastic_plans:
                selected_indices = torch.cat([
                    plan["selected_global_indices"] for plan in stochastic_plans
                ])
                selected_state = candidate_state.index_select(selected_indices)
                selected_full, _ = self.model.complete_with_nsa(selected_state)
                cursor = 0
                for plan in stochastic_plans:
                    owner = plan["owner"]
                    selected_count = len(plan["selected_global_indices"])
                    ratio_full_unique = torch.exp(
                        selected_full[cursor:cursor + selected_count]
                        - current_full[owner]
                    )
                    cursor += selected_count
                    draw_tensor = plan["draw_tensor"]
                    delta_draw = plan["h"][draw_tensor] * (
                        ratio_full_unique[plan["inverse"]]
                        - plan["ratio0"][draw_tensor]
                    )
                    residual = torch.zeros(
                        (), dtype=delta_draw.dtype, device=configs.device
                    )
                    draw_offset = 0
                    for key in plan["keys"]:
                        count = plan["allocation"][key]
                        probabilities = plan["draw_probabilities"][
                            draw_offset:draw_offset + count
                        ]
                        residual += torch.mean(
                            delta_draw[draw_offset:draw_offset + count]
                            / probabilities
                        )
                        draw_offset += count
                    values[owner] = plan["baseline"] + residual
                    self.num_full_ratios += selected_count

        audit_owners = []
        if not self.exact and self.audit_full_probability > 0:
            for owner in range(len(configs)):
                if bool(torch.rand(
                    (), generator=self.audit_generator, device=configs.device
                ) < self.audit_full_probability):
                    audit_owners.append(owner)
        if audit_owners:
            audit_exact = {
                owner: torch.tensor(
                    complex(connected[owner][0]),
                    device=configs.device,
                    dtype=current_full.dtype,
                )
                for owner in audit_owners
            }
            owners_with_terms = [
                owner for owner in audit_owners if connected[owner][1]
            ]
            with measured(cost_ledger, "local_energy_audit"):
                if owners_with_terms:
                    audit_indices = torch.cat([
                        torch.arange(
                            candidate_offsets[owner],
                            candidate_offsets[owner] + len(connected[owner][1]),
                            device=configs.device,
                        )
                        for owner in owners_with_terms
                    ])
                    audit_state = candidate_state.index_select(audit_indices)
                    audit_full, _ = self.model.complete_with_nsa(audit_state)
                    cursor = 0
                    for owner in owners_with_terms:
                        diagonal, terms = connected[owner]
                        count = len(terms)
                        ratios = torch.exp(
                            audit_full[cursor:cursor + count] - current_full[owner]
                        )
                        h = torch.tensor(
                            [term.value for term in terms],
                            device=configs.device,
                            dtype=ratios.dtype,
                        )
                        audit_exact[owner] = diagonal + torch.sum(h * ratios)
                        cursor += count
                        self.num_audit_full_ratios += count
            for owner in audit_owners:
                self._record_audit(
                    values[owner],
                    audit_exact[owner],
                    used_exact_fallback=used_exact_fallback[owner],
                )
        return torch.stack(values)

    def recent_audit_report(
        self, max_records: int = 32
    ) -> dict[str, float | int | None]:
        if max_records <= 0:
            raise ValueError("max_records must be positive")
        records = self.audit_records[-max_records:]
        usable = [record for record in records if not record["used_exact_fallback"]]
        if not usable:
            return {
                "audit_records_in_window": len(records),
                "usable_stochastic_audits": 0,
                "noise_constant_estimate": None,
                "exact_energy_real_variance": None,
                "audit_error_real_mean": None,
                "audit_error_imag_mean": None,
            }
        error_real = [float(record["error_real"]) for record in usable]
        error_imag = [float(record["error_imag"]) for record in usable]
        exact_real = [float(record["exact_real"]) for record in usable]
        noise_constants = [
            int(record["residual_samples"])
            * (float(record["error_real"]) ** 2 + float(record["error_imag"]) ** 2)
            for record in usable
        ]

        def sample_variance(values):
            if len(values) < 2:
                return None
            mean = sum(values) / len(values)
            return sum((value - mean) ** 2 for value in values) / (len(values) - 1)

        return {
            "audit_records_in_window": len(records),
            "usable_stochastic_audits": len(usable),
            "noise_constant_estimate": sum(noise_constants) / len(noise_constants),
            "exact_energy_real_variance": sample_variance(exact_real),
            "audit_error_real_mean": sum(error_real) / len(error_real),
            "audit_error_imag_mean": sum(error_imag) / len(error_imag),
            "audit_error_real_standard_error": (
                None if len(usable) < 2
                else math.sqrt(max(sample_variance(error_real), 0.0) / len(usable))
            ),
            "audit_error_imag_standard_error": (
                None if len(usable) < 2
                else math.sqrt(max(sample_variance(error_imag), 0.0) / len(usable))
            ),
        }

    def clear_recent_audits(self) -> None:
        """Start a new adaptation regime without altering cumulative gate audits."""

        self.audit_records.clear()

    def audit_snapshot(self) -> dict[str, float]:
        return {
            "num_audits": self.num_audits,
            "real_sum": self.audit_error_real_sum,
            "real_sq_sum": self.audit_error_real_sq_sum,
            "imag_sum": self.audit_error_imag_sum,
            "imag_sq_sum": self.audit_error_imag_sq_sum,
        }

    def audit_summary_since(
        self, snapshot: dict[str, float] | None = None
    ) -> dict[str, float | int | None]:
        snapshot = snapshot or {
            "num_audits": 0, "real_sum": 0.0, "real_sq_sum": 0.0,
            "imag_sum": 0.0, "imag_sq_sum": 0.0,
        }
        count = self.num_audits - int(snapshot["num_audits"])
        real_sum = self.audit_error_real_sum - snapshot["real_sum"]
        real_sq_sum = self.audit_error_real_sq_sum - snapshot["real_sq_sum"]
        imag_sum = self.audit_error_imag_sum - snapshot["imag_sum"]
        imag_sq_sum = self.audit_error_imag_sq_sum - snapshot["imag_sq_sum"]

        def mean_and_se(total, squared_total):
            if count == 0:
                return None, None
            mean = total / count
            if count == 1:
                return mean, None
            variance = max((squared_total - count * mean * mean) / (count - 1), 0.0)
            return mean, (variance / count) ** 0.5

        real_mean, real_se = mean_and_se(real_sum, real_sq_sum)
        imag_mean, imag_se = mean_and_se(imag_sum, imag_sq_sum)
        return {
            "audit_count": count,
            "audit_error_real_mean": real_mean,
            "audit_error_real_se": real_se,
            "audit_error_imag_mean": imag_mean,
            "audit_error_imag_se": imag_se,
        }

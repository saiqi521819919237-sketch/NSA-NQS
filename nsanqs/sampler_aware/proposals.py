from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Protocol, Sequence, TypeVar

import torch

from .physics import (
    DOUBLE, DOWN, EMPTY, UP, CompactMove, ConnectedMoveCache,
    LatticeGeometry, SiteStateCodec,
)


ConfigKey = tuple[int, ...]
T = TypeVar("T")


@dataclass(frozen=True)
class Proposal:
    new_config: torch.Tensor
    selected_kernel: str
    log_q_forward: float
    log_q_reverse: float
    is_self_loop: bool


class ProposalKernel(Protocol):
    name: str

    def sample(
        self,
        config: torch.Tensor,
        key: ConfigKey,
        generator: torch.Generator,
    ) -> torch.Tensor: ...

    def transition_probability(
        self,
        source: torch.Tensor,
        source_key: ConfigKey,
        target_key: ConfigKey,
    ) -> float: ...

    def primitive_transitions(self, config: torch.Tensor) -> list[torch.Tensor]: ...


def _config_key(config: torch.Tensor) -> ConfigKey:
    return tuple(int(value) for value in config.detach().cpu().tolist())


def _uniform_pick(
    values: Sequence[T],
    generator: torch.Generator,
    device: torch.device,
) -> T:
    index = int(torch.randint(len(values), (), generator=generator, device=device))
    return values[index]


def _hop_matches(
    source_key: ConfigKey,
    target_key: ConfigKey,
    descriptor: CompactMove,
) -> bool:
    _, spin, source_site, target_site, _ = descriptor
    bit = 1 if spin == UP else 2
    for site, (old, new) in enumerate(zip(source_key, target_key)):
        expected = old
        if site == source_site:
            expected = old - bit
        elif site == target_site:
            expected = old + bit
        if new != expected:
            return False
    return True


class HamiltonianHopKernel:
    name = "hamiltonian_hop"

    def __init__(self, move_cache: ConnectedMoveCache):
        self.move_cache = move_cache

    def _terms(self, config):
        _, descriptors = self.move_cache.get_descriptors(config)
        return descriptors

    def primitive_transitions(self, config):
        return [
            SiteStateCodec.move_spin(config, spin, source, target)
            for _, spin, source, target, _ in self._terms(config)
        ]

    def sample(self, config, key, generator):
        del key
        terms = self._terms(config)
        if not terms:
            return config.clone()
        _, spin, source, target, _ = _uniform_pick(
            terms, generator, config.device
        )
        return SiteStateCodec.move_spin(config, spin, source, target)

    def transition_probability(self, source, source_key, target_key):
        terms = self._terms(source)
        if not terms:
            return 1.0 if source_key == target_key else 0.0
        matches = sum(
            _hop_matches(source_key, target_key, term) for term in terms
        )
        return matches / len(terms)


class SpinExchangeKernel:
    """Swap opposite singly occupied sites without a doublon intermediate."""

    name = "spin_exchange"

    @staticmethod
    def _sites(key: ConfigKey) -> tuple[list[int], list[int]]:
        return (
            [site for site, state in enumerate(key) if state == UP],
            [site for site, state in enumerate(key) if state == DOWN],
        )

    def primitive_transitions(self, config):
        key = _config_key(config)
        up_only, down_only = self._sites(key)
        transitions = []
        for up_site in up_only:
            for down_site in down_only:
                candidate = config.clone()
                candidate[up_site], candidate[down_site] = DOWN, UP
                transitions.append(candidate)
        return transitions

    def sample(self, config, key, generator):
        up_only, down_only = self._sites(key)
        if not up_only or not down_only:
            return config.clone()
        up_site = _uniform_pick(up_only, generator, config.device)
        down_site = _uniform_pick(down_only, generator, config.device)
        candidate = config.clone()
        candidate[up_site], candidate[down_site] = DOWN, UP
        return candidate

    def transition_probability(self, source, source_key, target_key):
        del source
        up_only, down_only = self._sites(source_key)
        if not up_only or not down_only:
            return 1.0 if source_key == target_key else 0.0
        differences = [
            site for site, values in enumerate(zip(source_key, target_key))
            if values[0] != values[1]
        ]
        if len(differences) != 2:
            return 0.0
        old_states = {source_key[site] for site in differences}
        swapped = all(
            target_key[site] == (DOWN if source_key[site] == UP else UP)
            for site in differences
        )
        if old_states != {UP, DOWN} or not swapped:
            return 0.0
        return 1.0 / (len(up_only) * len(down_only))


class DoublonHolePairKernel:
    """Move a doublon as a pair to an empty site."""

    name = "doublon_hole_pair"

    @staticmethod
    def _sites(key: ConfigKey) -> tuple[list[int], list[int]]:
        return (
            [site for site, state in enumerate(key) if state == DOUBLE],
            [site for site, state in enumerate(key) if state == EMPTY],
        )

    def primitive_transitions(self, config):
        key = _config_key(config)
        doublons, holes = self._sites(key)
        transitions = []
        for doublon in doublons:
            for hole in holes:
                candidate = config.clone()
                candidate[doublon], candidate[hole] = EMPTY, DOUBLE
                transitions.append(candidate)
        return transitions

    def sample(self, config, key, generator):
        doublons, holes = self._sites(key)
        if not doublons or not holes:
            return config.clone()
        doublon = _uniform_pick(doublons, generator, config.device)
        hole = _uniform_pick(holes, generator, config.device)
        candidate = config.clone()
        candidate[doublon], candidate[hole] = EMPTY, DOUBLE
        return candidate

    def transition_probability(self, source, source_key, target_key):
        del source
        doublons, holes = self._sites(source_key)
        if not doublons or not holes:
            return 1.0 if source_key == target_key else 0.0
        differences = [
            site for site, values in enumerate(zip(source_key, target_key))
            if values[0] != values[1]
        ]
        if len(differences) != 2:
            return 0.0
        old_states = {source_key[site] for site in differences}
        swapped = all(
            target_key[site] == (
                EMPTY if source_key[site] == DOUBLE else DOUBLE
            )
            for site in differences
        )
        if old_states != {EMPTY, DOUBLE} or not swapped:
            return 0.0
        return 1.0 / (len(doublons) * len(holes))


class TranslationKernel:
    name = "lattice_translation"

    def __init__(self, geometry: LatticeGeometry):
        self.geometry = geometry
        self._source_for_target = []
        if geometry.cfg.periodic:
            for dy in range(geometry.ly):
                for dx in range(geometry.lx):
                    if dx == 0 and dy == 0:
                        continue
                    permutation = [0] * geometry.n_sites
                    for source in range(geometry.n_sites):
                        x = source % geometry.lx
                        y = source // geometry.lx
                        target = geometry.site(
                            (x + dx) % geometry.lx,
                            (y + dy) % geometry.ly,
                        )
                        permutation[target] = source
                    self._source_for_target.append(tuple(permutation))
        self._device_permutations: dict[str, list[torch.Tensor]] = {}

    @staticmethod
    def _translated_key(key: ConfigKey, permutation: tuple[int, ...]):
        return tuple(key[source] for source in permutation)

    def _permutations_on(self, device: torch.device):
        device_key = str(device)
        cached = self._device_permutations.get(device_key)
        if cached is None:
            cached = [
                torch.tensor(permutation, dtype=torch.long, device=device)
                for permutation in self._source_for_target
            ]
            self._device_permutations[device_key] = cached
        return cached

    def primitive_transitions(self, config):
        return [
            config.index_select(0, permutation)
            for permutation in self._permutations_on(config.device)
        ]

    def sample(self, config, key, generator):
        del key
        permutations = self._permutations_on(config.device)
        if not permutations:
            return config.clone()
        permutation = _uniform_pick(permutations, generator, config.device)
        return config.index_select(0, permutation)

    def transition_probability(self, source, source_key, target_key):
        del source
        if not self._source_for_target:
            return 1.0 if source_key == target_key else 0.0
        matches = sum(
            self._translated_key(source_key, permutation) == target_key
            for permutation in self._source_for_target
        )
        return matches / len(self._source_for_target)


class ProposalMixture:
    """Fixed reversible mixture with exact full-mixture MH probabilities."""

    def __init__(
        self,
        geometry: LatticeGeometry,
        move_cache: ConnectedMoveCache,
        *,
        hop_weight: float,
        spin_exchange_weight: float,
        pair_weight: float,
        translation_weight: float,
    ):
        weighted = [
            (HamiltonianHopKernel(move_cache), hop_weight),
            (SpinExchangeKernel(), spin_exchange_weight),
            (DoublonHolePairKernel(), pair_weight),
            (TranslationKernel(geometry), translation_weight),
        ]
        if any(weight < 0 for _, weight in weighted):
            raise ValueError("proposal mixture weights must be nonnegative")
        total = sum(weight for _, weight in weighted)
        if total <= 0:
            raise ValueError("at least one proposal mixture weight must be positive")
        self.kernels = [kernel for kernel, weight in weighted if weight > 0]
        self.weights = [weight / total for kernel, weight in weighted if weight > 0]
        self.geometry = geometry
        self._device_weights: dict[str, torch.Tensor] = {}

    def _weights_on(self, device: torch.device):
        device_key = str(device)
        weights = self._device_weights.get(device_key)
        if weights is None:
            weights = torch.tensor(self.weights, device=device, dtype=torch.float64)
            self._device_weights[device_key] = weights
        return weights

    def _transition_probability_with_keys(
        self,
        source: torch.Tensor,
        source_key: ConfigKey,
        target_key: ConfigKey,
    ) -> float:
        return sum(
            weight * kernel.transition_probability(
                source, source_key, target_key
            )
            for kernel, weight in zip(self.kernels, self.weights)
        )

    def transition_probability(
        self, source: torch.Tensor, target: torch.Tensor
    ) -> float:
        return self._transition_probability_with_keys(
            source, _config_key(source), _config_key(target)
        )

    def propose(
        self, config: torch.Tensor, generator: torch.Generator
    ) -> Proposal:
        source_key = _config_key(config)
        kernel_index = int(torch.multinomial(
            self._weights_on(config.device), 1, generator=generator
        ))
        kernel = self.kernels[kernel_index]
        new_config = kernel.sample(config, source_key, generator)
        target_key = _config_key(new_config)
        forward = self._transition_probability_with_keys(
            config, source_key, target_key
        )
        reverse = self._transition_probability_with_keys(
            new_config, target_key, source_key
        )
        if forward <= 0 or reverse <= 0:
            raise RuntimeError(
                f"proposal kernel {kernel.name} produced a non-reversible transition"
            )
        return Proposal(
            new_config=new_config,
            selected_kernel=kernel.name,
            log_q_forward=math.log(forward),
            log_q_reverse=math.log(reverse),
            is_self_loop=source_key == target_key,
        )

    def as_dict(self) -> dict[str, float]:
        return {
            kernel.name: weight
            for kernel, weight in zip(self.kernels, self.weights)
        }

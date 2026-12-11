from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import cmath
import math
from typing import Iterable

import torch

from .config import HamiltonianConfig


EMPTY, UP, DOWN, DOUBLE = 0, 1, 2, 3


class SiteStateCodec:
    _BITS = torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=torch.long)

    @staticmethod
    def decode(config: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if config.dtype != torch.long:
            config = config.long()
        if torch.any((config < EMPTY) | (config > DOUBLE)):
            raise ValueError("site states must be integers in {0,1,2,3}")
        bits = SiteStateCodec._BITS.to(config.device)[config]
        return bits[..., 0], bits[..., 1]

    @staticmethod
    def encode(up: torch.Tensor, down: torch.Tensor) -> torch.Tensor:
        if torch.any((up != 0) & (up != 1)) or torch.any((down != 0) & (down != 1)):
            raise ValueError("occupations must be binary")
        return up.long() + 2 * down.long()

    @staticmethod
    def move_spin(config: torch.Tensor, spin: int, source: int, target: int) -> torch.Tensor:
        up, down = SiteStateCodec.decode(config)
        occ = up if spin == UP else down
        if int(occ[source]) != 1 or int(occ[target]) != 0:
            raise ValueError("illegal spin hop")
        up_new, down_new = up.clone(), down.clone()
        chosen = up_new if spin == UP else down_new
        chosen[source], chosen[target] = 0, 1
        return SiteStateCodec.encode(up_new, down_new)


class SectorValidator:
    @staticmethod
    def validate(config: torch.Tensor, n_up: int, n_down: int) -> None:
        up, down = SiteStateCodec.decode(config)
        if config.ndim == 1:
            if int(up.sum()) != n_up or int(down.sum()) != n_down:
                raise ValueError("configuration is outside the requested spin sector")
        else:
            if torch.any(up.sum(-1) != n_up) or torch.any(down.sum(-1) != n_down):
                raise ValueError("configuration batch is outside the requested spin sector")


@dataclass(frozen=True)
class DirectedEdge:
    source: int
    target: int
    hop_type: str
    amplitude: complex


@dataclass(frozen=True)
class HamiltonianTerm:
    new_config: torch.Tensor
    value: complex
    spin: int
    source: int
    target: int
    hop_type: str


CompactMove = tuple[complex, int, int, int, str]


class ConnectedMoveCache:
    """Bounded exact memoization of parameter-independent Hamiltonian moves.

    The cache deliberately stores only the diagonal value and compact move
    metadata.  Storing every materialized ``new_config`` would require
    O(cache_size * number_of_moves * number_of_sites) tensor memory and can
    become catastrophic on larger lattices.  Candidate tensors are rebuilt on
    demand from the exact cached source/target/spin descriptors.
    """

    def __init__(self, geometry: "LatticeGeometry", max_entries: int = 256):
        if max_entries < 0:
            raise ValueError("connected-move cache size must be nonnegative")
        self.geometry = geometry
        self.max_entries = max_entries
        self._entries: OrderedDict[
            tuple[int, ...],
            tuple[float, tuple[CompactMove, ...]],
        ] = OrderedDict()
        self._stored_moves = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    @staticmethod
    def _compact(
        terms: list[HamiltonianTerm],
    ) -> tuple[CompactMove, ...]:
        return tuple(
            (term.value, term.spin, term.source, term.target, term.hop_type)
            for term in terms
        )

    @staticmethod
    def _materialize(
        config: torch.Tensor,
        compact_terms: tuple[CompactMove, ...],
    ) -> list[HamiltonianTerm]:
        return [
            HamiltonianTerm(
                SiteStateCodec.move_spin(config, spin, source, target),
                value,
                spin,
                source,
                target,
                hop_type,
            )
            for value, spin, source, target, hop_type in compact_terms
        ]

    @staticmethod
    def _from_key(
        key: tuple[int, ...], geometry: "LatticeGeometry"
    ) -> tuple[float, tuple[CompactMove, ...]]:
        """Build exact legal-move descriptors without candidate tensor copies."""

        if len(key) != geometry.n_sites or any(
            state < EMPTY or state > DOUBLE for state in key
        ):
            raise ValueError("invalid site-state configuration")
        up = tuple(state & 1 for state in key)
        down = tuple((state >> 1) & 1 for state in key)
        if sum(up) != geometry.cfg.n_up or sum(down) != geometry.cfg.n_down:
            raise ValueError("configuration is outside the requested spin sector")
        diagonal = float(geometry.cfg.U * sum(state == DOUBLE for state in key))
        interleaved = tuple(
            occupation
            for site in range(geometry.n_sites)
            for occupation in (up[site], down[site])
        )
        compact = []
        for edge in geometry.nn_edges + geometry.nnn_edges:
            for spin, occupation in ((UP, up), (DOWN, down)):
                if occupation[edge.source] and not occupation[edge.target]:
                    offset = 0 if spin == UP else 1
                    source_orb = 2 * edge.source + offset
                    target_orb = 2 * edge.target + offset
                    lo, hi = sorted((source_orb, target_orb))
                    sign = -1 if sum(interleaved[lo + 1:hi]) & 1 else 1
                    compact.append((
                        edge.amplitude * sign,
                        spin,
                        edge.source,
                        edge.target,
                        edge.hop_type,
                    ))
        return diagonal, tuple(compact)

    def get_descriptors(
        self, config: torch.Tensor
    ) -> tuple[float, tuple[CompactMove, ...]]:
        key = tuple(int(value) for value in config.detach().cpu().tolist())
        if self.max_entries == 0:
            self.misses += 1
            return self._from_key(key, self.geometry)
        cached = self._entries.get(key)
        if cached is not None:
            self.hits += 1
            self._entries.move_to_end(key)
            return cached
        self.misses += 1
        diagonal, compact_terms = self._from_key(key, self.geometry)
        self._entries[key] = (diagonal, compact_terms)
        self._stored_moves += len(compact_terms)
        if len(self._entries) > self.max_entries:
            _, (_, evicted_terms) = self._entries.popitem(last=False)
            self._stored_moves -= len(evicted_terms)
            self.evictions += 1
        return diagonal, compact_terms

    def get(self, config: torch.Tensor) -> tuple[float, list[HamiltonianTerm]]:
        diagonal, compact_terms = self.get_descriptors(config)
        return diagonal, self._materialize(config, compact_terms)

    def reset_diagnostics(self) -> None:
        """Reset counters without discarding the physically exact cache."""
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def diagnostics(self) -> dict[str, int | float]:
        requests = self.hits + self.misses
        return {
            "connected_move_cache_size": len(self._entries),
            "connected_move_cache_capacity": self.max_entries,
            "connected_move_cache_stored_moves": self._stored_moves,
            "connected_move_cache_hits": self.hits,
            "connected_move_cache_misses": self.misses,
            "connected_move_cache_evictions": self.evictions,
            "connected_move_cache_hit_rate": self.hits / requests if requests else 0.0,
        }


class LatticeGeometry:
    def __init__(self, cfg: HamiltonianConfig, target_blocks_per_axis: int = 4,
                 max_block_side: int = 4):
        self.cfg = cfg
        self.lx, self.ly, self.n_sites = cfg.lx, cfg.ly, cfg.n_sites
        self.coords = torch.tensor(
            [(s % self.lx, s // self.lx) for s in range(self.n_sites)], dtype=torch.long
        )
        self.nn_edges = self._build_edges(distance=1, diagonal=False)
        self.nnn_edges = self._build_edges(distance=1, diagonal=True) if cfg.t_prime else []
        self.local_neighbors, self.local_neighbor_mask = self._build_local_neighbors()
        self.blocks = self._build_blocks(target_blocks_per_axis, max_block_side)
        self.site_to_block = torch.empty(self.n_sites, dtype=torch.long)
        for block_id, sites in enumerate(self.blocks):
            self.site_to_block[sites] = block_id

    def site(self, x: int, y: int) -> int:
        return x + self.lx * y

    def _step(self, x: int, y: int, dx: int, dy: int):
        tx, ty = x + dx, y + dy
        crossed_x = tx < 0 or tx >= self.lx
        crossed_y = ty < 0 or ty >= self.ly
        if not self.cfg.periodic and (crossed_x or crossed_y):
            return None
        tx %= self.lx
        ty %= self.ly
        phase = 1.0 + 0.0j
        if crossed_x:
            phase *= cmath.exp(1j * self.cfg.twist_x * (1 if dx > 0 else -1))
        if crossed_y:
            phase *= cmath.exp(1j * self.cfg.twist_y * (1 if dy > 0 else -1))
        return self.site(tx, ty), phase

    def _build_edges(self, distance: int, diagonal: bool) -> list[DirectedEdge]:
        del distance
        directions = [(1, 1), (1, -1), (-1, 1), (-1, -1)] if diagonal else [
            (1, 0), (-1, 0), (0, 1), (0, -1)
        ]
        hopping = self.cfg.t_prime if diagonal else self.cfg.t
        kind = "NNN" if diagonal else "NN"
        accumulated: dict[tuple[int, int, str], complex] = {}
        for source in range(self.n_sites):
            x, y = source % self.lx, source // self.lx
            for dx, dy in directions:
                stepped = self._step(x, y, dx, dy)
                if stepped is None:
                    continue
                target, phase = stepped
                key = (source, target, kind)
                if source != target:
                    # Small periodic lattices can map +x and -x to the same
                    # target. They are distinct bonds and their twist phases
                    # must be summed, not silently deduplicated.
                    accumulated[key] = accumulated.get(key, 0.0j) - hopping * phase
        edges = [
            DirectedEdge(source, target, kind_name, amplitude)
            for (source, target, kind_name), amplitude in accumulated.items()
        ]
        edge_map = {(e.source, e.target, e.hop_type): e for e in edges}
        for edge in edges:
            reverse = edge_map.get((edge.target, edge.source, edge.hop_type))
            if reverse is None or abs(reverse.amplitude - edge.amplitude.conjugate()) > 1e-10:
                raise ValueError("directed hopping graph is not Hermitian")
        return edges

    def _build_local_neighbors(self) -> tuple[torch.Tensor, torch.Tensor]:
        rows = []
        for site in range(self.n_sites):
            neighbors = [site]
            neighbors.extend(e.target for e in self.nn_edges if e.source == site)
            rows.append(sorted(set(neighbors)))
        width = max(map(len, rows))
        padded = []
        masks = []
        for site, row in enumerate(rows):
            padding = width - len(row)
            padded.append(row + [site] * padding)
            masks.append([True] * len(row) + [False] * padding)
        return torch.tensor(padded, dtype=torch.long), torch.tensor(masks, dtype=torch.bool)

    @staticmethod
    def _best_divisor(length: int, target: int, maximum: int) -> int:
        desired = min(max(1, round(length / max(target, 1))), maximum)
        divisors = [d for d in range(1, maximum + 1) if length % d == 0]
        return min(divisors, key=lambda d: (abs(d - desired), d))

    def _build_blocks(self, target: int, maximum: int) -> list[list[int]]:
        bx = self._best_divisor(self.lx, target, maximum)
        by = self._best_divisor(self.ly, target, maximum)
        blocks = []
        for y0 in range(0, self.ly, by):
            for x0 in range(0, self.lx, bx):
                blocks.append([
                    self.site(x, y) for y in range(y0, y0 + by) for x in range(x0, x0 + bx)
                ])
        if sorted(s for block in blocks for s in block) != list(range(self.n_sites)):
            raise AssertionError("plaquette blocks must cover every site exactly once")
        return blocks


def interleaved_occupancy(config: torch.Tensor) -> torch.Tensor:
    up, down = SiteStateCodec.decode(config)
    return torch.stack((up, down), dim=-1).reshape(-1)


def exact_fermion_hopping_sign(config: torch.Tensor, spin: int, source: int, target: int) -> int:
    spin_offset = 0 if spin == UP else 1
    source_orb, target_orb = 2 * source + spin_offset, 2 * target + spin_offset
    occ = interleaved_occupancy(config)
    lo, hi = sorted((source_orb, target_orb))
    parity = int(occ[lo + 1:hi].sum()) & 1
    return -1 if parity else 1


def basis_reorder_phase(config: torch.Tensor) -> int:
    up, down = SiteStateCodec.decode(config)
    up_sites = torch.nonzero(up, as_tuple=False).flatten().tolist()
    down_sites = torch.nonzero(down, as_tuple=False).flatten().tolist()
    grouped = [2 * s for s in up_sites] + [2 * s + 1 for s in down_sites]
    inversions = sum(grouped[i] > grouped[j] for i in range(len(grouped)) for j in range(i + 1, len(grouped)))
    return -1 if inversions & 1 else 1


def connected_moves(config: torch.Tensor, geometry: LatticeGeometry) -> tuple[float, list[HamiltonianTerm]]:
    SectorValidator.validate(config, geometry.cfg.n_up, geometry.cfg.n_down)
    up, down = SiteStateCodec.decode(config)
    diagonal = float(geometry.cfg.U * torch.sum(up * down).item())
    terms: list[HamiltonianTerm] = []
    for edge in geometry.nn_edges + geometry.nnn_edges:
        for spin, occ in ((UP, up), (DOWN, down)):
            if int(occ[edge.source]) and not int(occ[edge.target]):
                sign = exact_fermion_hopping_sign(config, spin, edge.source, edge.target)
                terms.append(HamiltonianTerm(
                    SiteStateCodec.move_spin(config, spin, edge.source, edge.target),
                    edge.amplitude * sign, spin, edge.source, edge.target, edge.hop_type,
                ))
    return diagonal, terms


def random_sector_configs(num: int, cfg: HamiltonianConfig, device: torch.device,
                          generator: torch.Generator) -> torch.Tensor:
    configs = []
    for _ in range(num):
        up = torch.zeros(cfg.n_sites, dtype=torch.long, device=device)
        down = torch.zeros_like(up)
        up[torch.randperm(cfg.n_sites, generator=generator, device=device)[:cfg.n_up]] = 1
        down[torch.randperm(cfg.n_sites, generator=generator, device=device)[:cfg.n_down]] = 1
        configs.append(SiteStateCodec.encode(up, down))
    return torch.stack(configs)


def diverse_sector_configs(
    num: int,
    cfg: HamiltonianConfig,
    device: torch.device,
    generator: torch.Generator,
) -> tuple[torch.Tensor, list[str]]:
    """Overdispersed legal starts spanning charge and spin sectors."""

    if num <= 0:
        raise ValueError("number of diverse configurations must be positive")

    def encode_sites(up_sites: list[int], down_sites: list[int]) -> torch.Tensor:
        up = torch.zeros(cfg.n_sites, dtype=torch.long, device=device)
        down = torch.zeros_like(up)
        up[up_sites] = 1
        down[down_sites] = 1
        config = SiteStateCodec.encode(up, down)
        SectorValidator.validate(config, cfg.n_up, cfg.n_down)
        return config

    def translate(config: torch.Tensor, dx: int, dy: int) -> torch.Tensor:
        translated = torch.empty_like(config)
        for source in range(cfg.n_sites):
            x, y = source % cfg.lx, source // cfg.lx
            target = ((x + dx) % cfg.lx) + cfg.lx * ((y + dy) % cfg.ly)
            translated[target] = config[source]
        return translated

    modes = (
        "random_sector",
        "minimum_doublon",
        "maximum_doublon",
        "neel",
        "anti_neel",
    )
    configs = []
    labels = []
    for chain_id in range(num):
        mode = modes[chain_id % len(modes)]
        if mode == "random_sector":
            config = random_sector_configs(1, cfg, device, generator)[0]
        elif mode == "minimum_doublon":
            order = torch.randperm(
                cfg.n_sites, generator=generator, device=device
            ).tolist()
            up_sites = order[:cfg.n_up]
            disjoint = order[cfg.n_up:]
            down_sites = disjoint[:cfg.n_down]
            if len(down_sites) < cfg.n_down:
                down_sites += up_sites[:cfg.n_down - len(down_sites)]
            config = encode_sites(up_sites, down_sites)
        elif mode == "maximum_doublon":
            order = torch.randperm(
                cfg.n_sites, generator=generator, device=device
            ).tolist()
            shared = min(cfg.n_up, cfg.n_down)
            shared_sites = order[:shared]
            cursor = shared
            up_extra = cfg.n_up - shared
            down_extra = cfg.n_down - shared
            up_sites = shared_sites + order[cursor:cursor + up_extra]
            cursor += up_extra
            down_sites = shared_sites + order[cursor:cursor + down_extra]
            config = encode_sites(up_sites, down_sites)
        else:
            even = [
                site for site in range(cfg.n_sites)
                if ((site % cfg.lx) + (site // cfg.lx)) % 2 == 0
            ]
            even_sites = set(even)
            odd = [site for site in range(cfg.n_sites) if site not in even_sites]
            up_order, down_order = (
                (even + odd, odd + even)
                if mode == "neel" else (odd + even, even + odd)
            )
            config = encode_sites(
                up_order[:cfg.n_up], down_order[:cfg.n_down]
            )
        if mode != "random_sector" and cfg.periodic:
            orbit_index = chain_id // len(modes)
            config = translate(
                config,
                orbit_index % cfg.lx,
                (orbit_index // cfg.lx) % cfg.ly,
            )
            label = f"{mode}_translated"
        else:
            label = mode
        configs.append(config)
        labels.append(label)
    return torch.stack(configs), labels

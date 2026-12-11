from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from statistics import NormalDist
from typing import Mapping

import numpy as np


@dataclass(frozen=True)
class ObservableChainDiagnostics:
    """JSON-safe diagnostics for one scalar observable across persistent chains."""

    chains: int
    draws_per_chain: int
    iact: float | None
    ess: float | None
    split_rhat: float | None
    bulk_split_rhat: float | None
    folded_split_rhat: float | None
    within_chain_variance: float | None
    between_chain_variance: float | None
    unique_values: int
    estimate_available: bool
    status: str

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def _as_chain_matrix(values: np.ndarray) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("chain traces must have shape [num_chains, draws_per_chain]")
    return matrix


def _autocovariance_fft(centered: np.ndarray) -> np.ndarray:
    """Unbiased autocovariance for each chain, averaged over chains."""

    _, draws = centered.shape
    fft_size = 1 << max(1, (2 * draws - 1).bit_length())
    transformed = np.fft.rfft(centered, n=fft_size, axis=1)
    autocovariance = np.fft.irfft(
        transformed * np.conjugate(transformed), n=fft_size, axis=1
    )[:, :draws]
    autocovariance /= np.arange(draws, 0, -1, dtype=np.float64)[None, :]
    return autocovariance.mean(axis=0)


def integrated_autocorrelation_time(values: np.ndarray) -> float | None:
    """Estimate multi-chain IACT with Geyer's positive, monotone sequence.

    Between-chain disagreement is included through the over-dispersed variance
    estimate. This prevents separated chains from reporting a falsely large ESS.
    Negative-correlation speedups are deliberately not used to report ESS larger
    than the number of retained draws.
    """

    matrix = _as_chain_matrix(values)
    chains, draws = matrix.shape
    if chains < 1 or draws < 4 or not np.all(np.isfinite(matrix)):
        return None
    centered = matrix - matrix.mean(axis=1, keepdims=True)
    autocovariance = _autocovariance_fft(centered)
    within = float(matrix.var(axis=1, ddof=1).mean())
    between = (
        float(draws * matrix.mean(axis=1).var(ddof=1)) if chains > 1 else 0.0
    )
    variance_plus = ((draws - 1.0) / draws) * within + between / draws
    variance_scale = max(1.0, within, between / draws)
    if not math.isfinite(variance_plus) or variance_plus <= 1e-14 * variance_scale:
        return None
    rho = np.empty(draws, dtype=np.float64)
    rho[0] = 1.0
    rho[1:] = 1.0 - (within - autocovariance[1:]) / variance_plus
    rho[1:] = np.minimum(rho[1:], 1.0)

    pair_sum = 0.0
    previous_pair = math.inf
    for lag in range(1, draws - 1, 2):
        pair = float(rho[lag] + rho[lag + 1])
        if not math.isfinite(pair) or pair <= 0:
            break
        pair = min(pair, previous_pair)
        pair_sum += pair
        previous_pair = pair

    iact = 1.0 + 2.0 * pair_sum
    return float(min(max(iact, 1.0), draws))


def _average_ranks(flat_values: np.ndarray) -> np.ndarray:
    order = np.argsort(flat_values, kind="mergesort")
    ranks = np.empty(len(flat_values), dtype=np.float64)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and flat_values[order[stop]] == flat_values[order[start]]:
            stop += 1
        average_rank = 0.5 * ((start + 1) + stop)
        ranks[order[start:stop]] = average_rank
        start = stop
    return ranks


def _rank_normalize(values: np.ndarray) -> np.ndarray:
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    ranks = _average_ranks(flat)
    probabilities = (ranks - 3.0 / 8.0) / (len(flat) + 1.0 / 4.0)
    normal = NormalDist()
    normalized = np.fromiter(
        (normal.inv_cdf(float(probability)) for probability in probabilities),
        dtype=np.float64,
        count=len(probabilities),
    )
    return normalized.reshape(values.shape)


def _split_chains(values: np.ndarray) -> np.ndarray | None:
    chains, draws = values.shape
    half = draws // 2
    if chains < 2 or half < 4:
        return None
    return np.concatenate((values[:, :half], values[:, -half:]), axis=0)


def _classical_rhat(split_values: np.ndarray) -> float | None:
    _, draws = split_values.shape
    chain_means = split_values.mean(axis=1)
    within = float(split_values.var(axis=1, ddof=1).mean())
    between = float(draws * chain_means.var(ddof=1))
    scale = max(1.0, float(np.ptp(split_values)) ** 2)
    tolerance = 1e-14 * scale
    if within <= tolerance:
        return None
    variance = ((draws - 1.0) / draws) * within + between / draws
    rhat = math.sqrt(max(variance / within, 0.0))
    return float(rhat) if math.isfinite(rhat) else None


def rank_normalized_split_rhat(
    values: np.ndarray,
) -> tuple[float | None, float | None, float | None]:
    """Return max(bulk, folded), bulk, and folded rank-normalized split-R-hat."""

    matrix = _as_chain_matrix(values)
    split = _split_chains(matrix)
    if split is None or not np.all(np.isfinite(split)):
        return None, None, None
    bulk = _classical_rhat(_rank_normalize(split))
    folded_values = np.abs(split - np.median(split))
    folded = _classical_rhat(_rank_normalize(folded_values))
    available = [value for value in (bulk, folded) if value is not None]
    combined = max(available) if available else None
    return combined, bulk, folded


def diagnose_chain_observable(
    values: np.ndarray, min_draws: int = 32
) -> ObservableChainDiagnostics:
    """Diagnose one scalar trace without treating unavailable estimates as good."""

    if min_draws < 8:
        raise ValueError("min_draws must be at least 8 for split-chain diagnostics")
    matrix = _as_chain_matrix(values)
    chains, draws = matrix.shape
    finite = bool(np.all(np.isfinite(matrix)))
    unique_values = int(len(np.unique(matrix))) if finite else 0

    within = None
    between = None
    if finite and chains > 0 and draws > 1:
        within = float(matrix.var(axis=1, ddof=1).mean())
        between = float(draws * matrix.mean(axis=1).var(ddof=1)) if chains > 1 else None

    common = {
        "chains": chains,
        "draws_per_chain": draws,
        "within_chain_variance": within,
        "between_chain_variance": between,
        "unique_values": unique_values,
    }
    unavailable = {
        "iact": None,
        "ess": None,
        "split_rhat": None,
        "bulk_split_rhat": None,
        "folded_split_rhat": None,
        "estimate_available": False,
    }
    if chains < 2:
        return ObservableChainDiagnostics(**common, **unavailable, status="insufficient_chains")
    if draws < min_draws:
        return ObservableChainDiagnostics(**common, **unavailable, status="insufficient_draws")
    if not finite:
        return ObservableChainDiagnostics(**common, **unavailable, status="nonfinite_trace")
    if unique_values <= 1:
        return ObservableChainDiagnostics(**common, **unavailable, status="constant_trace")

    variance_scale = max(
        1.0,
        0.0 if within is None else within,
        0.0 if between is None else between / draws,
    )
    if (
        within is not None
        and between is not None
        and within <= 1e-14 * variance_scale
        and between > 1e-14 * variance_scale
    ):
        return ObservableChainDiagnostics(
            **common, **unavailable, status="chains_stuck_at_different_values"
        )

    iact = integrated_autocorrelation_time(matrix)
    split_rhat, bulk_rhat, folded_rhat = rank_normalized_split_rhat(matrix)
    if iact is None:
        status = "zero_within_chain_variance"
    elif split_rhat is None:
        status = "split_rhat_unavailable"
    else:
        status = "ok"
    estimate_available = status == "ok"
    ess = float(chains * draws / iact) if iact is not None else None
    return ObservableChainDiagnostics(
        **common,
        iact=iact,
        ess=ess,
        split_rhat=split_rhat,
        bulk_split_rhat=bulk_rhat,
        folded_split_rhat=folded_rhat,
        estimate_available=estimate_available,
        status=status,
    )


def diagnose_chain_traces(
    traces: Mapping[str, np.ndarray], min_draws: int = 32
) -> dict[str, dict[str, object]]:
    if not traces:
        raise ValueError("at least one observable trace is required")
    shapes = {_as_chain_matrix(values).shape for values in traces.values()}
    if len(shapes) != 1:
        raise ValueError("all observable traces must use the same [chains, draws] shape")
    return {
        name: diagnose_chain_observable(values, min_draws=min_draws).as_dict()
        for name, values in traces.items()
    }

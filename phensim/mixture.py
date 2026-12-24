"""Mixture effects and low-rank LD for fine-mapping and annotation studies.

Effects come from a variance mixture in which each variant has its own
component probabilities, for example from an annotation. LD blocks are stored
as int8 factors, so a panel of a million variants needs no dense LD.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np

from phensim.sumstats import (Seed, _count, _default_stream, _effects_vector,
                              _sample_size)

__all__ = ["LowRankBlock", "simulate_mixture_effects", "simulate_lowrank_ld",
           "simulate_lowrank_sumstats"]

_SEED_MIXTURE = _default_stream(8)
_SEED_LOWRANK_LD = _default_stream(9)
_SEED_LOWRANK_SUMSTATS = _default_stream(10)


def simulate_mixture_effects(
    probabilities: np.ndarray,
    variances: Sequence[float],
    seed: Seed = _SEED_MIXTURE,
    *,
    effect_seed: Seed = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Draw each variant's mixture component, then its effect.

    ``probabilities`` is ``(m, C)``, one row per variant summing to one.
    ``variances`` holds the effect variance of each component; zero is a
    point mass at zero. Returns ``(beta, component)``.

    ``effect_seed`` draws the effect sizes from a stream of their own, so
    one causal pattern can carry several sets of effects.
    """
    P = np.asarray(probabilities)
    variances = np.asarray(variances, dtype=float)
    if P.ndim != 2 or P.shape[0] < 1 or not 2 <= P.shape[1] <= 256:
        raise ValueError("probabilities must be an (m, C) matrix with 2 to 256 components")
    if variances.shape != (P.shape[1],) or not np.all(np.isfinite(variances) & (variances >= 0)):
        raise ValueError("variances must hold one finite nonnegative value per component")
    if not np.all(P >= 0) or not np.allclose(P.sum(axis=1), 1.0, rtol=0, atol=1e-5):
        raise ValueError("each row of probabilities must be nonnegative and sum to one")
    rng = np.random.default_rng(seed)
    boundaries = np.cumsum(P[:, :-1], axis=1)
    component = np.sum(rng.random(P.shape[0])[:, None] > boundaries, axis=1).astype(np.uint8)
    if effect_seed is not None:
        rng = np.random.default_rng(effect_seed)
    beta = rng.standard_normal(P.shape[0]) * np.sqrt(variances[component])
    return beta, component


@dataclass(frozen=True)
class LowRankBlock:
    """Correlations ``R = scale^2 F F' + diag(residual)`` with a unit diagonal."""

    factor: np.ndarray      # (k, r) int8
    scale: float
    residual: np.ndarray    # (k,) float32, nonnegative

    def dense(self) -> np.ndarray:
        """The ``k x k`` correlation matrix, for small blocks."""
        F = self.factor * float(self.scale)
        R = F @ F.T
        R[np.diag_indices_from(R)] += self.residual
        return R


def simulate_lowrank_ld(
    m: int,
    block_size: int,
    rank: int,
    seed: Seed = _SEED_LOWRANK_LD,
) -> list:
    """Random low-rank LD: a list of ``(LowRankBlock, ix)`` covering ``0..m-1``.

    Factor entries are uniform integers in -127..127. Each block is scaled so
    that its largest row has unit norm, and a diagonal residual fills the
    rest. The correlations have no distance decay, so this is a compact test
    input rather than a model of human LD.
    """
    m, block_size, rank = _count("m", m), _count("block_size", block_size), _count("rank", rank)
    if min(m, block_size, rank) < 1:
        raise ValueError("m, block_size and rank must be positive")
    rng = np.random.default_rng(seed)
    blocks = []
    for start in range(0, m, block_size):
        ix = np.arange(start, min(start + block_size, m))
        factor = rng.integers(-127, 128, size=(ix.size, min(rank, ix.size)),
                              dtype=np.int16).astype(np.int8)
        factor[np.all(factor == 0, axis=1), 0] = 1
        norm2 = np.einsum("ij,ij->i", factor, factor, dtype=np.int64)
        scale = 1.0 / 127.0
        largest = scale * scale * norm2.max()
        if largest > 1.0:
            scale /= np.sqrt(largest)
        residual = np.maximum(1.0 - scale * scale * norm2, 0.0).astype(np.float32)
        blocks.append((LowRankBlock(factor, float(scale), residual), ix))
    return blocks


def simulate_lowrank_sumstats(
    beta: np.ndarray,
    blocks: Sequence[Tuple[LowRankBlock, np.ndarray]],
    n,
    seed: Seed = _SEED_LOWRANK_SUMSTATS,
) -> np.ndarray:
    """``R beta + N(0, R / n)``, as :func:`simulate_sumstats`, on low-rank LD.

    Works on the factors and never forms ``R``. ``n`` is a scalar or one
    sample size per variant.
    """
    m = sum(np.size(ix) for _, ix in blocks)
    order = np.concatenate([np.asarray(ix) for _, ix in blocks]) if blocks else np.empty(0, int)
    if m == 0 or not np.array_equal(np.sort(order), np.arange(m)):
        raise ValueError("LD blocks must cover every index in 0..m-1 exactly once")
    beta = _effects_vector(beta, m)
    n = np.broadcast_to(_sample_size(n, m), m)
    rng = np.random.default_rng(seed)
    bhat = np.empty(m)
    for R, ix in blocks:
        F = R.factor * float(R.scale)
        noise = F @ rng.standard_normal(F.shape[1])
        noise += np.sqrt(R.residual) * rng.standard_normal(len(F))
        bhat[ix] = F @ (F.T @ beta[ix]) + R.residual * beta[ix] + noise / np.sqrt(n[ix])
    return bhat

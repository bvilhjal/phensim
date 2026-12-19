"""Kinship estimators: additive GRM, IBS, LOCO and windowed splits."""

from __future__ import annotations

import numpy as np

__all__ = [
    "grm",
    "ibs_kinship",
    "iter_loco_kinships",
    "loco_kinships",
    "windowed_kinships",
]


_TILE_CELLS = 2**21  # 16 MiB of float64, or a single column for larger n


def _tile_width(n):
    return max(1, _TILE_CELLS // n)


def _genotype_matrix(G) -> np.ndarray:
    """Validate without widening a whole numeric panel.

    Entries must be finite or missing (negative/NaN); infinities are
    rejected. At least one sample and one variant are required.
    """
    Gd = np.asarray(G)
    if Gd.dtype.kind not in "biuf":
        Gd = np.asarray(Gd, dtype=np.float64)
    if Gd.ndim != 2 or Gd.shape[0] < 1 or Gd.shape[1] < 1:
        raise ValueError("G must be a non-empty sample-major genotype matrix")
    if Gd.dtype.kind == "f":
        width = _tile_width(Gd.shape[0])
        for start in range(0, Gd.shape[1], width):
            if np.isinf(Gd[:, start:start + width]).any():
                raise ValueError("genotypes must be finite (missing: negative or NaN)")
    return Gd


def _emmax_scale(K: np.ndarray) -> np.ndarray:
    """Scale an owned Gram in place to mean off-diagonal 0, mean diagonal 1."""
    if K.ndim != 2 or K.shape[0] != K.shape[1] or K.shape[0] < 2:
        raise ValueError(
            "scaled kinship needs a square matrix of at least two samples")
    if not np.isfinite(K.min()) or not np.isfinite(K.max()):
        raise ValueError("kinship matrix must be finite")
    n = K.shape[0]
    off = (K.sum() - np.trace(K)) / (n * (n - 1))
    K -= off
    diag = np.trace(K) / n
    if diag <= 0:
        raise ValueError(
            "kinship has no positive diagonal scale; genotypes may be monomorphic")
    K /= diag
    return K


def _called_standardized(G: np.ndarray, overwrite: bool = False, block: int = 2048,
                         *, moments=None):
    """Per-variant Yang-2010 called-only standardized columns.

    Returns ``(Z, cnt)`` with ``Z`` float64 ``(n, m)`` (missing calls map
    to 0 in the standardized space) and ``cnt`` the per-variant called
    counts. One float64 working matrix, standardized in place (``G``
    itself when ``overwrite`` and it is float64), with the variance
    reduced in column blocks; per column the arithmetic and summation
    order are unchanged for varying columns. Constant called columns are
    exactly zero, including fractional dosages with centering roundoff.
    """
    if overwrite and isinstance(G, np.ndarray) and G.dtype == np.float64:
        Z = G
    else:
        Z = np.array(G, dtype=np.float64)
    # An int8 constant centres exactly, even with missing calls. Its sum
    # is exact in float64 up to 2**46 samples.
    hard = isinstance(G, np.ndarray) and G.dtype == np.int8 and Z.shape[0] <= 2**46
    miss = Z < 0
    if not hard:
        miss |= np.isnan(Z)
    has_miss = bool(miss.any())
    if has_miss:
        Z[miss] = 0.0
    cnt = Z.shape[0] - miss.sum(axis=0)
    mean = np.where(cnt > 0, Z.sum(axis=0) / np.maximum(cnt, 1), 0.0)
    Z -= mean
    if has_miss:
        Z[miss] = 0.0
    ss = np.empty(Z.shape[1])
    for a in range(0, Z.shape[1], block):
        Zb = Z[:, a:a + block]
        if not hard:
            called = ~miss[:, a:a + block]
            varies = (np.min(Zb, axis=0, where=called, initial=np.inf)
                      < np.max(Zb, axis=0, where=called, initial=-np.inf))
            # A constant fractional dosage can leave a nonzero centering residue.
            Zb[:, ~varies] = 0.0
        ss[a:a + block] = (Zb * Zb).sum(axis=0)
    std = np.sqrt(ss / np.maximum(cnt, 1))
    if moments is not None:
        moments[0], moments[1] = mean, std
    Z /= np.where(std > 0, std, 1.0)
    return Z, cnt


def _add_gram(K, Z):
    """Add Z Z' without a second full matrix, mirroring off-diagonal blocks."""
    width = _tile_width(Z.shape[0])
    for start in range(0, Z.shape[0], width):
        rows = slice(start, start + width)
        X = Z[rows]
        K[rows, rows] += X @ X.T
        if start:
            K[rows, :start] += X @ Z[:start].T
            K[:start, rows] = K[rows, :start].T


def _gram(G, moments=None, cols=None):
    """Unnormalized Gram. Save column moments on the full pass and reuse
    them for subsets, even when gathering columns changes the memory order.
    """
    width = _tile_width(G.shape[0])
    m = G.shape[1] if cols is None else len(cols)
    K = None
    for start in range(0, m, width):
        span = slice(start, start + width)
        if cols is None:
            stats = None if moments is None else moments[:, span]
            Z, _ = _called_standardized(G[:, span], moments=stats)
        else:
            ix = cols[span]
            if ix[-1] - ix[0] + 1 == len(ix):
                ix = slice(ix[0], ix[-1] + 1)
                Z = np.array(G[:, ix], dtype=np.float64)
            else:
                Z = np.asarray(G[:, ix], dtype=np.float64)  # gather owns the data
            mean, std = moments[:, ix]
            miss = ~(Z >= 0)
            Z -= mean
            Z[miss] = 0.0
            Z[:, std == 0] = 0.0
            Z /= np.where(std > 0, std, 1.0)
        if K is None:
            K = Z @ Z.T
        else:
            _add_gram(K, Z)
        del Z
    return K


def grm(G: np.ndarray, scale: bool = True) -> np.ndarray:
    """GRM with Yang-2010 called-only standardization.

    ``G`` is a sample-major (n, m) dosage matrix; per variant the
    column is standardized over called genotypes (missing = NaN or negative)
    and no-calls contribute zero. Divide by all m variants, then optionally
    scale to mean diagonal 1 and mean off-diagonal 0.
    """
    Gd = _genotype_matrix(G)
    K = _gram(Gd)
    K /= Gd.shape[1]
    return _emmax_scale(K) if scale else K


def ibs_kinship(G: np.ndarray, scale: bool = True) -> np.ndarray:
    """Identity-by-state similarity: mean fraction of shared genotypes.

    Diploid-aware via one-hot GEMMs per genotype value (0/1/2 matched
    pairs count once; missing calls are skipped in the denominator per
    pair). Called values must be hard calls 0, 1 or 2; fractional dosages
    raise ``ValueError``. Before scaling, identical complete calls give 1;
    the baseline for unrelated pairs is below that and depends on the
    genotype and allele-frequency spectrum.

    Pairs without joint calls get zero before scaling. Pairwise denominators
    and EMMAX scaling need not preserve positive semidefiniteness. Use
    :func:`grm` as a trait-simulation kinship.
    """
    Gd = _genotype_matrix(G)
    n, m = Gd.shape
    # Each 0/1 dot product counts at most 2**24 calls, exactly in float32.
    # The total across tiles can be larger, so accumulate in float64.
    width = min(_tile_width(n), 2**24)
    S, C = np.zeros((n, n)), None
    H = np.empty((n, min(m, width)), dtype=np.float32)
    for start in range(0, m, width):
        g = Gd[:, start:start + width]
        called = g >= 0  # also false for NaNs
        hard = ((~called | (g == 0) | (g == 1) | (g == 2)).all()
                if g.dtype.kind == "f" else g.max() <= 2)
        if not hard:
            raise ValueError(
                "ibs_kinship needs hard calls: called genotypes must be 0, 1 or 2 "
                "(missing: negative or NaN)")
        h = H[:, :g.shape[1]]
        if not called.all():
            if C is None:
                C = np.full_like(S, start)  # all earlier tiles were complete
            h[:] = called
            _add_gram(C, h)
        elif C is not None:
            C += g.shape[1]
        for a in (0, 1, 2):
            np.equal(g, a, out=h)
            _add_gram(S, h)
    if C is not None:
        np.maximum(C, 1, out=C)  # no joint calls implies zero matches
    S /= m if C is None else C
    return _emmax_scale(S) if scale else S


def _complement_gram(full, part, out, remaining, variable):
    if variable == 0:
        # Do not normalize subtraction roundoff for a constant complement.
        out.fill(0)
    else:
        np.subtract(full, part, out=out)
        out /= remaining
    return out


def iter_loco_kinships(
    G: np.ndarray,
    chromosomes: np.ndarray,
    *,
    scale: bool = True,
):
    """Yield ``(chrom, K_loco)`` leave-one-chromosome-out kinships lazily.

    Compute :func:`loco_kinships` one chromosome at a time, keeping the
    full cross-product and forming each chromosome's Gram in tiles.
    Keep the inputs unchanged while iterating.
    """
    Gd = _genotype_matrix(G)
    chromosomes = np.asarray(chromosomes)
    m = Gd.shape[1]
    if chromosomes.shape != (m,):
        raise ValueError(
            "chromosomes must be a 1-D array with one entry per variant")
    if np.issubdtype(chromosomes.dtype, np.number) and not np.isfinite(chromosomes).all():
        raise ValueError("chromosome labels must be finite")
    chroms = np.unique(chromosomes)
    if chroms.size < 2:
        raise ValueError("LOCO kinships need at least two chromosomes")
    moments = np.empty((2, m))
    Kfull = _gram(Gd, moments)
    n_variable = np.count_nonzero(moments[1])
    for c in chroms:
        cols = np.flatnonzero(chromosomes == c)
        if not cols.size:
            raise ValueError("chromosome labels must be finite")
        Kloco = _gram(Gd, moments, cols)
        count = np.count_nonzero(moments[1, cols])
        _complement_gram(Kfull, Kloco, Kloco, m - cols.size, n_variable - count)
        yield c, _emmax_scale(Kloco) if scale else Kloco
        del Kloco


def loco_kinships(
    G: np.ndarray,
    chromosomes: np.ndarray,
    *,
    scale: bool = True,
) -> dict:
    """Leave-one-chromosome-out kinships by additive subtraction.

    With ``K`` and ``K_c`` the unscaled GRMs (``scale=False``) for all
    variants and chromosome ``c``, the unscaled LOCO matrix is
    ``(m K - m_c K_c) / (m - m_c)``. With ``scale=True``, EMMAX scaling
    follows the subtraction. ``chromosomes`` is the per-variant
    chromosome label array, which must name at least two chromosomes.
    Returns ``{chrom: K_loco}``; :func:`iter_loco_kinships` yields the
    same pairs lazily.
    """
    return dict(iter_loco_kinships(G, chromosomes, scale=scale))


def windowed_kinships(
    G: np.ndarray,
    window_size: int,
    jump_size: int,
    *,
    scale: bool = True,
):
    """Local (window) and global (rest) kinship pairs along the genome.

    Yields ``(window_index, K_local, K_global)`` for windows of
    ``window_size`` variants every ``jump_size`` variants; both
    accumulate the same globally standardized columns. Before scaling,
    ``(span * K_local + (m-span) * K_global) / m`` is the full GRM,
    including when windows overlap or leave gaps. A window must leave
    at least one variant outside it. Keep G unchanged while iterating.
    """
    Gd = _genotype_matrix(G)
    m = Gd.shape[1]
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer))
           or v < 1 for v in (window_size, jump_size)):
        raise ValueError("window_size and jump_size must be positive")
    if window_size >= m:
        raise ValueError("window_size must leave variants outside the window")
    moments = np.empty((2, m))
    Kfull = _gram(Gd, moments)
    n_variable = np.count_nonzero(moments[1])
    for wi, start in enumerate(range(0, m, jump_size)):
        stop = min(start + window_size, m)
        span = stop - start
        Kloc = _gram(Gd, moments, range(start, stop))
        count = np.count_nonzero(moments[1, start:stop])
        Krest = _complement_gram(Kfull, Kloc, np.empty_like(Kfull), m - span, n_variable - count)
        Kloc /= span
        if scale:
            Kloc = _emmax_scale(Kloc)
            Krest = _emmax_scale(Krest)
        yield wi, Kloc, Krest
        del Kloc, Krest

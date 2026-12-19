"""Numerical and workspace bounds for tiled kinship and trait draws."""

import math
from statistics import NormalDist
import tracemalloc

import numpy as np
import pytest

import phensim as p
import phensim.kinship as kin


def _peak(draw):
    tracemalloc.start()
    try:
        result = draw()
        return result, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("draw", [
    p.grm, p.ibs_kinship,
    lambda G: next(p.iter_loco_kinships(G, np.arange(G.shape[1]) % 3)),
    lambda G: next(p.windowed_kinships(G, 9000, 9000)),
    lambda G: p.simulate_trait(G, seed=3),
    lambda G: p.simulate_correlated_traits(G, seed=3),
], ids=["grm", "ibs", "loco", "window", "trait", "pair"])
def test_default_workspace_smaller_than_one_float64_panel(draw):
    G = np.random.default_rng(42).integers(3, size=(256, 24576), dtype=np.int8)
    G.flags.writeable = False
    _, peak = _peak(lambda: draw(G))
    # A full float64 panel would take 48 MiB, a float32 indicator 24 MiB.
    assert peak < (16 if draw is p.ibs_kinship else 40) * 2**20


def test_sorted_pedigree_needs_only_one_dense_matrix():
    pedigree = p.simulate_pedigree(60, seed=14)
    A, peak = _peak(lambda: p.kinship_from_pedigree(*pedigree))
    assert peak < 1.3 * A.nbytes
    # Reversing the list forces parent sorting and the final permutation.
    reverse = p.kinship_from_pedigree(*(col[::-1] for col in pedigree))
    np.testing.assert_array_equal(A, reverse[::-1, ::-1])


def test_ibs_exact_counts_across_float32_limit():
    m = 2**24 + 1
    G = np.zeros((3, m), dtype=np.int8)
    G[1, -1] = 2
    G[2, -2] = -1  # the first incomplete tile comes after many complete ones
    a, b = (m - 1) / m, (m - 2) / (m - 1)
    np.testing.assert_array_equal(p.ibs_kinship(G, scale=False), [[1, a, 1], [a, 1, b], [1, b, 1]])


def test_ibs_indicator_workspace():
    G = np.random.default_rng(5).integers(-1, 3, size=(128, 8192), dtype=np.int8)
    _, peak = _peak(lambda: p.ibs_kinship(G))
    assert peak < 8 * G.size  # even one float64 indicator would exceed this


@pytest.mark.parametrize("layout", ["C", "F"])
def test_tiled_kinships_match_direct_sums(monkeypatch, layout):
    # Force short tiles, including the sample dimension of the Gram products.
    monkeypatch.setattr(kin, "_TILE_CELLS", 65)
    G = np.array(np.random.default_rng(11).integers(-1, 3, (11, 37)), dtype=float, order=layout)
    G[0] = np.nan
    G[:, 4] = -1
    G.flags.writeable = False
    ok = G >= 0
    both = ok[:, None] & ok[None, :]
    num = (both & (G[:, None] == G[None, :])).sum(axis=2)
    np.testing.assert_array_equal(p.ibs_kinship(G, scale=False), num / np.maximum(both.sum(2), 1))

    Z = np.zeros_like(G)
    for j in range(G.shape[1]):
        called = G[ok[:, j], j]
        if called.size and called.std() > 0:
            Z[ok[:, j], j] = (called - called.mean()) / called.std()

    def oracle(cols):
        x = Z[:, cols]
        return x @ x.T / x.shape[1]

    np.testing.assert_allclose(p.grm(G, scale=False), oracle(slice(None)), rtol=1e-13, atol=1e-14)
    chrom = np.arange(G.shape[1]) % 3
    for c, K in p.loco_kinships(G, chrom, scale=False).items():
        np.testing.assert_allclose(K, oracle(chrom != c), rtol=1e-13, atol=1e-14)
    for i, local, rest in list(p.windowed_kinships(G, 13, 10, scale=False)):
        mask = np.zeros(chrom.size, dtype=bool)
        mask[i * 10:i * 10 + 13] = True
        np.testing.assert_allclose(local, oracle(mask), rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(rest, oracle(~mask), rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize("draw", [p.simulate_trait, p.simulate_correlated_traits])
def test_tiled_background_preserves_innovations(monkeypatch, draw):
    G = np.random.default_rng(5).integers(3, size=(47, 111), dtype=np.int8)
    rng = np.random.default_rng(32)
    dense = draw(G, seed=rng)
    after = rng.standard_normal()
    monkeypatch.setattr(kin, "_TILE_CELLS", 240)
    rng = np.random.default_rng(32)
    tiled = draw(G, seed=rng)
    assert rng.standard_normal() == after
    for key in dense:
        np.testing.assert_allclose(tiled[key], dense[key], rtol=2e-13, atol=2e-13)


@pytest.mark.parametrize("gxe", [False, True])
def test_cancelling_causal_scores(gxe):
    x = np.repeat(np.arange(3), [909, 90, 1])
    G = np.column_stack([x, 2 - x])

    def draw(seed):
        if gxe:
            return p.simulate_gxe_trait(G, seed=seed)
        return p.simulate_binary_trait(G, architecture="qtl", effect_dist="equal",
                                       causal=[0, 1], seed=seed)

    with pytest.raises(ValueError, match="nonconstant causal score"):
        draw(1)
    if not gxe:  # opposite signs add when dosages are complementary
        assert draw(2)["q"].var() == pytest.approx(.5)
    G[0, 0] = 1
    tr = draw(1)
    Z = ((G - G.mean(0)) / G.std(0))[:, tr["causal"]]
    if gxe:
        Z *= tr["environment"][:, None]
    b = tr["interaction_effects" if gxe else "effects"]
    score = tr["interaction" if gxe else "q"]
    np.testing.assert_allclose(Z @ b, score, atol=1e-13)
    assert score.var() == pytest.approx(.2 if gxe else .5)


@pytest.mark.parametrize("K,P,h2", [(1e-110, 1e-110, .2), (1e-200, .5, .2),
                                    (5e-324, .5, .2), (5e-324, 5e-324, 5e-324)])
def test_liability_conversion_avoids_tail_underflow(K, P, h2):
    t = NormalDist().inv_cdf(K)
    log_z = -0.5 * (t * t + math.log(2 * math.pi))
    expected = math.exp(math.log(h2) + 2 * (math.log(K) + math.log1p(-K) - log_z)
                        - math.log(P) - math.log1p(-P))
    result = p.h2_liability([0, h2], K, prop_cases=P)
    np.testing.assert_allclose(result, [0, expected], rtol=1e-12, atol=0)

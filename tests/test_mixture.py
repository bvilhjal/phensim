import numpy as np
import pytest

import phensim


def _probabilities(m, seed=0):
    x = np.random.default_rng(seed).standard_normal(m)
    causal = 1 / (1 + np.exp(3 - 1.5 * x))
    return np.column_stack((1 - causal, 0.8 * causal, 0.2 * causal))


def test_mixture_effects_follow_the_probabilities_and_variances():
    P = _probabilities(200_000)
    beta, component = phensim.simulate_mixture_effects(P, [0.0, 0.01, 1.0], seed=1)
    counts = np.bincount(component, minlength=3)
    expected = P.sum(axis=0)
    sd = np.sqrt((P * (1 - P)).sum(axis=0))
    assert np.all(np.abs(counts - expected) < 4 * sd)
    assert np.all(beta[component == 0] == 0)
    for c, variance in ((1, 0.01), (2, 1.0)):
        assert np.var(beta[component == c]) == pytest.approx(variance, rel=0.06)
    # The annotation carries the signal: likely variants are causal more often.
    likely = P[:, 0] < np.median(P[:, 0])
    assert np.mean(component[likely] > 0) > 3 * np.mean(component[~likely] > 0)


def test_effect_seed_redraws_effects_on_one_causal_pattern():
    P = _probabilities(2_000)
    a, ca = phensim.simulate_mixture_effects(P, [0, 0.1, 1], seed=3, effect_seed=4)
    b, cb = phensim.simulate_mixture_effects(P, [0, 0.1, 1], seed=3, effect_seed=5)
    assert np.array_equal(ca, cb) and not np.array_equal(a, b)
    again, _ = phensim.simulate_mixture_effects(P, [0, 0.1, 1], seed=3, effect_seed=4)
    assert np.array_equal(a, again)


@pytest.mark.parametrize("P, variances", [
    (np.full((4, 2), 0.4), [0, 1]), (np.full((4, 2), 0.5), [0, -1]),
    (np.full((4, 2), 0.5), [0, 1, 2]), (np.array([[1.5, -0.5]]), [0, 1]),
    (np.full(4, 0.25), [0, 1]), (np.full((4, 2), np.nan), [0, 1])])
def test_mixture_effects_refuse_malformed_input(P, variances):
    with pytest.raises(ValueError):
        phensim.simulate_mixture_effects(P, variances)


def test_lowrank_ld_is_a_compact_correlation_matrix():
    blocks = phensim.simulate_lowrank_ld(130, 50, 8, seed=2)
    assert [ix.size for _, ix in blocks] == [50, 50, 30]
    for block, ix in blocks:
        R = block.dense()
        assert block.factor.dtype == np.int8 and block.factor.shape == (ix.size, 8)
        assert np.allclose(np.diag(R), 1, atol=1e-6)
        assert np.linalg.eigvalsh(R)[0] > -1e-10
        assert np.max(block.scale ** 2 * np.sum(block.factor.astype(float) ** 2, axis=1)) == pytest.approx(1)


def test_lowrank_sumstats_have_mean_r_beta_and_covariance_r_over_n():
    blocks = phensim.simulate_lowrank_ld(12, 12, 3, seed=5)
    R = blocks[0][0].dense()
    beta = np.linspace(-1, 1, 12)
    n = np.full(12, 50.0)
    n[6:] = 200.0
    rng = np.random.default_rng(7)
    draws = np.array([phensim.simulate_lowrank_sumstats(beta, blocks, n, seed=rng)
                      for _ in range(20_000)])
    cov = R / np.sqrt(np.outer(n, n))
    assert np.allclose(draws.mean(axis=0), R @ beta, atol=5 * np.sqrt(cov.diagonal() / 20_000).max())
    assert np.allclose(np.cov(draws.T), cov, atol=0.05 * cov.max())
    assert np.allclose(phensim.simulate_lowrank_sumstats(beta, blocks, 1e30), R @ beta, atol=1e-10)


def test_lowrank_sumstats_refuse_blocks_that_do_not_tile():
    blocks = phensim.simulate_lowrank_ld(20, 10, 2)
    for bad in (blocks[:0], blocks[1:], blocks + blocks[:1]):
        with pytest.raises(ValueError, match="exactly once"):
            phensim.simulate_lowrank_sumstats(np.zeros(20), bad, 100)


def test_omitted_seeds_are_reproducible_and_separate():
    P = np.tile([0.0, 1.0], (500, 1))
    beta, _ = phensim.simulate_mixture_effects(P, [0, 1])
    assert np.array_equal(beta, phensim.simulate_mixture_effects(P, [0, 1])[0])
    blocks = [(phensim.LowRankBlock(np.zeros((500, 1), np.int8), 1.0, np.ones(500, np.float32)),
               np.arange(500))]
    noise = phensim.simulate_lowrank_sumstats(beta, blocks, 1) - beta
    assert abs(np.corrcoef(beta, noise)[0, 1]) < 0.2

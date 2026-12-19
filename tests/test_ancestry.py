"""Multi-population and admixture simulators against their defining models."""
from importlib.util import find_spec

import numpy as np
import pytest

import phensim

@pytest.mark.parametrize("label", [np.nan, np.inf, -np.inf])
def test_nonfinite_admixture_chromosomes_rejected(label):
    with pytest.raises(ValueError, match="finite"):
        phensim.simulate_admixed(4, np.full((2, 3), .3), [3], [.5, .5], chromosome=[1., label, 2.])


def test_zero_ancestry_proportions_cannot_be_drawn():
    class UpperTail(np.random.Generator):
        def random(self, size=None):
            return np.full(size, np.nextafter(1., 0.))
    alpha = np.array([[.1, .2, .3, 0.], [0., .1, .2, .3], [.1, 0., .2, 0.]])
    _, local = phensim.simulate_admixed(3, np.full((4, 2), .3), [2], alpha,
                                       seed=UpperTail(np.random.PCG64(1)))
    np.testing.assert_array_equal(local, np.broadcast_to(np.array([2, 3, 2])[:, None, None], (3, 2, 2)))


def test_split_coalescent_grows_until_unrounded_target(monkeypatch):
    from types import SimpleNamespace
    msprime = pytest.importorskip("msprime")
    actual_ancestry, actual_mutations = msprime.sim_ancestry, msprime.sim_mutations
    lengths = []
    def ancestry(**kwargs):
        lengths.append(kwargs["sequence_length"])
        return actual_ancestry(**kwargs)
    def mutations(*args, **kwargs):
        ts = actual_mutations(*args, **kwargs)
        # First attempt has 12 common sites: enough for m'=10, not m=15.
        count = 12 if len(lengths) == 1 else 15
        variants = [SimpleNamespace(genotypes=np.tile([0, 1], 4),
                     site=SimpleNamespace(position=float(j))) for j in range(count)]
        return SimpleNamespace(variants=lambda **kw: iter(variants), tables=ts.tables, samples=ts.samples)
    monkeypatch.setattr(msprime, "sim_ancestry", ancestry)
    monkeypatch.setattr(msprime, "sim_mutations", mutations)
    out = phensim.simulate_split_coalescent([2, 2], 15, 10, fst=.1, seed=3)
    assert len(lengths) == 2 and lengths[1] > lengths[0]
    assert out["G"].shape == (4, 10)
    np.testing.assert_array_equal(out["positions"], np.arange(10))

BACKENDS = ["numba", pytest.param("msprime", marks=pytest.mark.skipif(
    find_spec("msprime") is None, reason="msprime backend not installed"))]


def _adjacent_r(G, block):
    """Mean adjacent-variant correlation inside blocks of length ``block``."""
    X = G.astype(float)
    Z = (X - X.mean(0)) / X.std(0)
    r = np.mean(Z[:, :-1] * Z[:, 1:], axis=0)
    return r[np.arange(r.size) % block != block - 1].mean()


def test_drift_frequencies_variance_controls_and_seed():
    p = np.full(40_000, 0.4)
    f = phensim.drift_frequencies(40_000, 3, fst=[0.0, 0.05, 0.2], ancestral=p,
                                  min_freq=0, seed=4)
    assert f.shape == (3, 40_000) and f.dtype == np.float64
    np.testing.assert_array_equal(f[0], p)
    for row, F in zip(f[1:], [0.05, 0.2]):
        assert abs(np.var(row) / (0.4 * 0.6) - F) < 0.04 * F
        assert abs(row.mean() - 0.4) < 0.005
    normal = phensim.drift_frequencies(40_000, 1, 0.05, ancestral=p, model="normal", seed=4)
    assert abs(np.var(normal) / 0.24 - 0.05) < 0.002
    clipped = phensim.drift_frequencies(5_000, 2, 0.5, seed=1)
    assert clipped.min() >= 0.01 and clipped.max() <= 0.99
    np.testing.assert_array_equal(clipped, phensim.drift_frequencies(5_000, 2, 0.5, seed=1))


def test_populations_are_sequential_ar1_draws_with_own_ld():
    freqs = phensim.drift_frequencies(120, 2, 0.1, seed=2)
    sizes = [np.array([30, 30, 60]), np.array([10] * 12)]
    G, labels = phensim.simulate_populations([40, 25], freqs, sizes, rho=[0.9, 0.2], seed=8)
    rng = np.random.default_rng(8)
    first, _ = phensim.simulate_ar1_blocks(40, sizes[0], maf=freqs[0], rho=0.9,
                                           method="scan", seed=rng)
    second, _ = phensim.simulate_ar1_blocks(25, sizes[1], maf=freqs[1], rho=0.2,
                                            method="scan", seed=rng)
    np.testing.assert_array_equal(G, np.vstack([first, second]))
    np.testing.assert_array_equal(labels, np.repeat([0, 1], [40, 25]))
    H, _ = phensim.simulate_populations([40, 25], freqs, sizes, rho=[0.9, 0.2],
                                        phased=True, seed=8)
    np.testing.assert_array_equal(H.sum(axis=1), G)
    shared, _ = phensim.simulate_populations([3000, 3000], freqs, [20] * 6,
                                             rho=[0.9, 0.3], seed=1)
    assert _adjacent_r(shared[:3000], 20) > _adjacent_r(shared[3000:], 20) + 0.2


def test_admixture_ld_matches_pulse_theory():
    # One-SNP blocks: every correlation is admixture LD. Under the pulse,
    # corr(d) = delta^2 a(1-a) exp(-T d / 100) / (pbar (1 - pbar)).
    m = 600
    freqs = np.vstack([np.full(m, 0.9), np.full(m, 0.1)])
    H, local = phensim.simulate_admixed(8_000, freqs, [1] * m, [0.5, 0.5],
                                        generations=10, cm=0.02, phased=True, seed=3)
    X = H.reshape(-1, m).astype(float)
    for d in (1, 100, 300):
        r = np.mean([np.corrcoef(X[:, j], X[:, j + d])[0, 1] for j in range(0, m - d, 23)])
        assert abs(r - 0.64 * np.exp(-0.1 * d * 0.02)) < 0.02
    A = local.reshape(-1, m)
    switches = (np.diff(A, axis=1) != 0).sum(axis=1).mean()
    assert abs(switches / (0.1 * (m - 1) * 0.02 * 0.5) - 1) < 0.08
    assert abs((A == 0).mean() - 0.5) < 0.02


def test_individual_proportions_and_chromosome_restarts():
    freqs = phensim.drift_frequencies(200, 3, 0.1, seed=5)
    alpha = np.tile([[1, 0, 0], [0, 0, 1], [0.2, 0.3, 0.5]], (1000, 1))
    G, local = phensim.simulate_admixed(3000, freqs, [20] * 10, alpha, generations=6,
                                        cm=0.5, chromosome=np.repeat([1, 2], 100), seed=9)
    assert G.shape == (3000, 200) and local.shape == (3000, 2, 200)
    assert G.dtype == local.dtype == np.int8
    assert np.all(local[0::3] == 0) and np.all(local[1::3] == 2)
    mixed = local[2::3]
    np.testing.assert_allclose(np.bincount(mixed.ravel(), minlength=3) / mixed.size,
                               [0.2, 0.3, 0.5], atol=0.02)
    # A vanishing pulse: one ancestry per chromosome, independent across them.
    _, still = phensim.simulate_admixed(4000, freqs[:2], [20] * 10, [0.5, 0.5],
                                        generations=1e-9, cm=0.5,
                                        chromosome=np.repeat([1, 2], 100), seed=2)
    assert np.all(still[:, :, :100] == still[:, :, :1])
    assert np.all(still[:, :, 100:] == still[:, :, 100:101])
    assert abs(np.mean(still[:, :, 0] == still[:, :, 100]) - 0.5) < 0.03


def test_tracts_follow_their_population_model():
    freqs = phensim.drift_frequencies(400, 2, 0.1, seed=1)
    pure, _ = phensim.simulate_admixed(5000, freqs, [20] * 20, [1, 0],
                                       generations=1e-9, rho=[0.9, 0.3], seed=5)
    pop, _ = phensim.simulate_populations([5000], freqs[:1], [20] * 20, rho=0.9, seed=6)
    assert abs(_adjacent_r(pure, 20) - _adjacent_r(pop, 20)) < 0.02
    assert np.mean(np.abs(pure.mean(0) / 2 - freqs[0])) < 0.01
    G, local = phensim.simulate_admixed(4000, freqs, [20] * 20, [0.5, 0.5],
                                        generations=4, rho=[0.9, 0.3], phased=True, seed=7)
    for k in range(2):
        hits = (local == k)
        observed = (G * hits).sum(axis=(0, 1)) / hits.sum(axis=(0, 1))
        assert np.mean(np.abs(observed - freqs[k])) < 0.02
    dosages, again = phensim.simulate_admixed(4000, freqs, [20] * 20, [0.5, 0.5],
                                              generations=4, rho=[0.9, 0.3], seed=7)
    np.testing.assert_array_equal(G.sum(axis=1), dosages)
    np.testing.assert_array_equal(local, again)


@pytest.mark.parametrize("call", [
    lambda: phensim.drift_frequencies(10, 2, fst=1.0),
    lambda: phensim.drift_frequencies(10, 2, fst=[0.1, 0.2, 0.3]),
    lambda: phensim.drift_frequencies(10, 2, ancestral=np.r_[np.zeros(1), np.full(9, .5)]),
    lambda: phensim.drift_frequencies(10, 2, model="logit"),
    lambda: phensim.drift_frequencies(10, 2, min_freq=0.5),
    lambda: phensim.simulate_populations(5, np.full((1, 10), .3), [10]),
    lambda: phensim.simulate_populations([5, 5], np.full((1, 10), .3), [10]),
    lambda: phensim.simulate_populations([5], np.full((1, 10), .3), [4, 5]),
    lambda: phensim.simulate_populations([5], np.full((1, 10), 1.2), [10]),
    lambda: phensim.simulate_populations([5, 5], np.full((2, 10), .3), [10], rho=[.5, 2]),
    lambda: phensim.simulate_admixed(5, np.full((2, 10), .3), [10], [.5, .5, 0]),
    lambda: phensim.simulate_admixed(5, np.full((2, 10), .3), [10], [-1, 2]),
    lambda: phensim.simulate_admixed(5, np.full((2, 10), .3), [10], [.5, .5], generations=0),
    lambda: phensim.simulate_admixed(5, np.full((2, 10), .3), [10], [.5, .5], cm=-1),
    lambda: phensim.simulate_admixed(5, np.full((2, 10), .3), [10], [.5, .5],
                                     cm=np.arange(10.)[::-1]),
    lambda: phensim.simulate_admixed(5, np.full((2, 10), .3), [10], [.5, .5],
                                     chromosome=[1, 1, 2, 2, 1, 1, 1, 1, 1, 1]),
])
def test_invalid_ancestry_inputs(call):
    with pytest.raises(ValueError):
        call()


def test_split_coalescent_divergence_and_local_ancestry():
    pytest.importorskip("msprime")
    out = phensim.simulate_split_coalescent(
        [300, 300, 300], 3000, 200, fst=0.1, admixed=300, proportions=[0.2, 0.3, 0.5],
        generations=8, seed=11)
    G, pop, local = out["G"], out["population"], out["local_ancestry"]
    assert G.shape == (1200, 3000) and G.dtype == np.int8 and local.shape == (300, 2, 3000)
    np.testing.assert_array_equal(pop, np.repeat([0, 1, 2, 3], 300))
    assert np.all(np.diff(out["positions"]) > 0) and len(out["blocks"]) == 15
    p = np.stack([G[pop == k].mean(0) / 2 for k in range(3)])
    for a, b in [(0, 1), (0, 2), (1, 2)]:
        x, y = p[a], p[b]
        num = (x - y) ** 2 - x * (1 - x) / 599 - y * (1 - y) / 599
        # A few Mb hold few independent genealogies: 20 seeds span 0.08-0.15.
        assert 0.05 < num.sum() / (x * (1 - y) + y * (1 - x)).sum() < 0.2
    np.testing.assert_allclose(np.bincount(local.ravel(), minlength=3) / local.size,
                               [0.2, 0.3, 0.5], atol=0.06)
    # Admixed individuals homozygous for ancestry 2 carry its frequencies.
    both = (local[:, 0] == 2) & (local[:, 1] == 2)
    est = (G[pop == 3] * both).sum(0) / np.maximum(both.sum(0), 1) / 2
    keep = both.sum(0) > 30
    assert keep.sum() > 1000 and np.corrcoef(est[keep], p[2][keep])[0, 1] > 0.9
    again = phensim.simulate_split_coalescent(
        [300, 300, 300], 3000, 200, fst=0.1, admixed=300, proportions=[0.2, 0.3, 0.5],
        generations=8, seed=11)
    np.testing.assert_array_equal(G, again["G"])
    np.testing.assert_array_equal(local, again["local_ancestry"])
    plain = phensim.simulate_split_coalescent([50, 50], 400, 100, fst=0.05, seed=3)
    assert plain["local_ancestry"] is None and plain["G"].shape == (100, 400)


@pytest.mark.parametrize("kwargs", [
    {"n": [100]}, {"fst": 0}, {"fst": 1},
    {"admixed": 10}, {"admixed": 10, "proportions": [1, 0, 0]},
    {"admixed": 10, "proportions": [.5, .5], "generations": 5000},
    {"admixed": -1}, {"block_size": 500},
])
def test_invalid_split_coalescent_inputs(kwargs):
    args = {"n": [20, 20], "m": 400, "block_size": 100, "fst": 0.1}
    args.update(kwargs)
    with pytest.raises(ValueError):
        phensim.simulate_split_coalescent(args.pop("n"), args.pop("m"), **args)


def bipred_block_genome(rep, nb, block_size, seq_len, mut_rate, min_maf, n, backend):
    """bipred benchmarks/_block_genome.py ``genome``: its draw loop verbatim."""
    cols = []
    for b in range(nb):
        mut = mut_rate
        for _ in range(4):                   # bump density until the segment fills
            Gb = phensim.simulate_by_mutation_rate(
                n, seq_len, mut_rate=mut, min_maf=min_maf,
                seed=rep * nb + b + 1, backend=backend)
            if Gb.shape[1] >= block_size:
                break
            mut *= 1.6
        if Gb.shape[1] < block_size:
            raise RuntimeError("segment produced too few SNPs; raise MUT_RATE")
        cols.append(Gb[:, :block_size])
    return np.concatenate(cols, axis=1)


@pytest.mark.parametrize("backend", BACKENDS)
def test_genome_contract_determinism_and_errors(backend):
    if backend == "numba" and not phensim.HAVE_NUMBA:
        pytest.skip("numba not installed")
    G, blocks, chrom = phensim.simulate_genome(
        60, 130, 4, seq_len=0.5e6, mut_rate=3e-8, min_maf=0.02,
        seed=3, backend=backend)
    assert G.shape == (60, 130) and G.dtype == np.int8
    np.testing.assert_array_equal(chrom, np.repeat([1, 2, 3, 4], [33, 33, 32, 32]))
    assert [b.size for b in blocks] == [33, 33, 32, 32]
    assert np.concatenate(blocks).tolist() == list(range(130))
    again = phensim.simulate_genome(60, 130, 4, seq_len=0.5e6, mut_rate=3e-8,
                                    min_maf=0.02, seed=3, backend=backend)
    np.testing.assert_array_equal(G, again[0])
    af = G.mean(0) / 2
    assert ((af > 0.02) & (af < 0.98)).all()
    other = phensim.simulate_genome(60, 130, 4, seq_len=0.5e6, mut_rate=3e-8,
                                    min_maf=0.02, seed=4, backend=backend)
    assert not np.array_equal(G, other[0])
    for kwargs in (dict(n_chromosomes=131), dict(mut_rate=0), dict(seq_len=0.5),
                   dict(seed=-1), dict(seed=2**31), dict(seed=2**30)):
        call = dict(seed=1, backend=backend)
        call.update(kwargs)
        with pytest.raises(ValueError):
            phensim.simulate_genome(10, 100, call.pop("n_chromosomes", 2), **call)


@pytest.mark.parametrize("backend", BACKENDS)
def test_genome_matches_bipred_block_genome_bit_for_bit(backend):
    if backend == "numba" and not phensim.HAVE_NUMBA:
        pytest.skip("numba not installed")
    # rep 0 is the first replicate of every family genome(rep) loop
    for rep in (0, 3):
        expected = bipred_block_genome(rep, 4, 50, 0.5e6, 3e-8, 0.02, 100, backend)
        G, blocks, chrom = phensim.simulate_genome(
            100, 200, 4, seq_len=0.5e6, mut_rate=3e-8, min_maf=0.02,
            seed=rep, backend=backend)
        np.testing.assert_array_equal(G, expected)
        assert [b.size for b in blocks] == [50] * 4


@pytest.mark.parametrize("backend", BACKENDS)
def test_genome_cross_chromosome_ld_is_exactly_noise(backend):
    # The defining gate: chromosomes never recombine, so correlations between
    # them are pure sampling noise at the 1/(n-1) r^2 level, while adjacent
    # variants share a genealogy (LD whose sign varies, so compare r^2).
    if backend == "numba" and not phensim.HAVE_NUMBA:
        pytest.skip("numba not installed")
    n = 400
    G, blocks, chrom = phensim.simulate_genome(n, 480, 8, seed=2, backend=backend)
    Z = G.astype(float)
    Z = (Z - Z.mean(0)) / Z.std(0)
    R = Z.T @ Z / n
    adjacent = R[np.arange(479), np.arange(1, 480)][chrom[:-1] == chrom[1:]]
    cross = []
    for i, c in enumerate(chrom):
        later = chrom[i + 1:] != c
        if later.any():
            cross.append(R[i, i + 1:][later])
    cross = np.concatenate(cross)
    assert np.mean(adjacent**2) > 0.05
    assert np.mean(adjacent**2) > 10 * np.mean(cross**2)
    assert abs(np.mean(cross**2) - 1 / (n - 1)) < 0.2 / (n - 1)
    assert abs(cross.mean()) < 0.02


def _corr_blocks(G, block=20):
    """Sample-correlation LD blocks of one genotype matrix."""
    Z = G.astype(float)
    Z = (Z - Z.mean(0)) / np.where(Z.std(0) > 0, Z.std(0), 1.0)
    R = Z.T @ Z / Z.shape[0]
    m = G.shape[1]
    return [(R[i:i + block, i:i + block], np.arange(i, min(i + block, m)))
            for i in range(0, m, block)]


def test_meta_sumstats_stream_ivw_and_signal():
    # Two populations with genuinely different LD (their own AR(1) strength).
    freqs = phensim.drift_frequencies(120, 2, 0.05, seed=6)
    Ga, _ = phensim.simulate_populations([2000], freqs[:1], [20] * 6, rho=0.9, seed=1)
    Gb, _ = phensim.simulate_populations([2000], freqs[1:], [20] * 6, rho=0.2, seed=2)
    blocks = [_corr_blocks(Ga), _corr_blocks(Gb)]
    beta_a = phensim.simulate_effects(blocks[0], 0.4, n_causal=10, seed=3)
    beta_b = phensim.simulate_effects(blocks[1], 0.3, n_causal=10, seed=4)
    out = phensim.simulate_meta_sumstats([beta_a, beta_b], blocks,
                                         [40_000, 10_000], seed=9)
    rng = np.random.default_rng(9)
    expect_a = phensim.simulate_sumstats(beta_a, blocks[0], 40_000, seed=rng)
    expect_b = phensim.simulate_sumstats(beta_b, blocks[1], 10_000, seed=rng)
    np.testing.assert_array_equal(out["bhat"][0], expect_a)
    np.testing.assert_array_equal(out["bhat"][1], expect_b)
    np.testing.assert_allclose(out["meta"], 0.8 * expect_a + 0.2 * expect_b)
    np.testing.assert_allclose(out["weights"], np.full((2, 120), [[0.8], [0.2]]))
    # With near-infinite samples each population recovers its own R beta.
    big = phensim.simulate_meta_sumstats([beta_a, beta_b], blocks,
                                         [10**12, 10**12], seed=1)
    for row, beta, bl in zip(big["bhat"], (beta_a, beta_b), blocks):
        signal = np.concatenate([R @ beta[ix] for R, ix in bl])
        np.testing.assert_allclose(row, signal, atol=1e-5)


def test_meta_sumstats_noise_moment():
    # Under zero effects the meta variance is sum(w_k^2 / n_k) = 1 / sum(n_k):
    # inverse-variance weighting on the oracle scale.
    m = 4000
    eye = [(np.eye(1), np.array([j])) for j in range(m)]
    out = phensim.simulate_meta_sumstats(
        [np.zeros(m), np.zeros(m), np.zeros(m)], [eye] * 3,
        [20_000, 5_000, 5_000], seed=3)
    assert out["bhat"].shape == (3, m) and out["meta"].shape == (m,)
    assert abs(out["bhat"][0].var() - 1 / 20_000) < 0.1 / 20_000
    assert abs(out["bhat"][1].var() - 1 / 5_000) < 0.1 / 5_000
    assert abs(out["meta"].var() - 1 / 30_000) < 0.1 / 30_000


@pytest.mark.parametrize("call", [
    lambda: phensim.simulate_meta_sumstats([np.zeros(10)], [[(np.eye(1), np.array([0]))]] * 2, 100),
    lambda: phensim.simulate_meta_sumstats([np.zeros(10)] * 2, [[(np.eye(1), np.array([0]))]], 100),
    lambda: phensim.simulate_meta_sumstats([np.zeros(10), np.zeros(9)],
                                           [[(np.eye(1), np.array([0]))]] * 2, 100),
    lambda: phensim.simulate_meta_sumstats([np.zeros(10)] * 2,
                                           [[(np.eye(1), np.array([0]))]] * 2, [100]),
    lambda: phensim.simulate_meta_sumstats([np.zeros(10)] * 2,
                                           [[(np.eye(1), np.array([0]))]] * 2, [100, -5]),
    lambda: phensim.simulate_meta_sumstats([np.zeros(10)] * 2,
                                           [[(np.eye(1), np.array([0]))]] * 2, 100,
                                           factors=[None]),
])
def test_invalid_meta_sumstats_inputs(call):
    with pytest.raises(ValueError):
        call()


def test_meta_weights_follow_supplied_factor_variances():
    m = 64
    blocks = [(np.eye(m), np.arange(m))]
    out = phensim.simulate_meta_sumstats([np.zeros(m)] * 2, [blocks] * 2, 10_000, seed=1,
                                         factors=[[np.eye(m)], [2 * np.eye(m)]])
    np.testing.assert_allclose(out["weights"], np.repeat([[.8], [.2]], m, axis=1))
    np.testing.assert_allclose(out["meta"], np.einsum("km,km->m", out["weights"], out["bhat"]))
    zero = np.eye(m)
    zero[3, 3] = 0.0
    with pytest.raises(ValueError, match="zero row"):
        phensim.simulate_meta_sumstats([np.zeros(m)] * 2, [blocks] * 2, 10_000,
                                       factors=[[zero], None])


def test_meta_sizes_mix_scalars_and_vectors():
    blocks = [(np.eye(3), np.arange(3))]
    out = phensim.simulate_meta_sumstats([np.zeros(3)] * 2, [blocks] * 2,
                                         [1000, np.array([1000., 3000., 1000.])], seed=0)
    np.testing.assert_allclose(out["weights"][0], [.5, .25, .5])


def test_admixture_labels_fit_int8():
    with pytest.raises(ValueError, match="128"):
        phensim.simulate_admixed(2, np.full((129, 4), .3), [4], np.ones(129))

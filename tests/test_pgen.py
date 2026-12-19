"""Generator regressions against the untiled draws and unfiltered coalescent."""

import inspect
import tracemalloc
import weakref

import numpy as np
import pytest

import phensim as p
from phensim import _coalescent as coal, hapnest


def _peak(draw):
    tracemalloc.start()
    try:
        out = draw()
        return out, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_separate_defaults_and_explicit_zero():
    functions = (p.simulate_independent, p.simulate_population_structure, p.simulate_ar1_blocks,
                 p.realistic_block_sizes, p.simulate_haplotype_blocks, p.drift_frequencies,
                 p.simulate_populations, p.simulate_admixed, p.iter_hapnest)
    defaults = [inspect.signature(f).parameters["seed"].default for f in functions]
    assert len({np.random.default_rng(s).bytes(16) for s in defaults + [0]}) == len(defaults) + 1
    m = 4096
    for kw in ({}, {"seed": 0}):
        f = p.drift_frequencies(m, fst=0, **kw)
        np.testing.assert_array_equal(f, p.drift_frequencies(m, fst=0, **kw))
        _, local = p.simulate_admixed(1, f, [m], [.5, .5], cm=.5, **kw)
        # Reusing seed 0 makes the first haplotype's junction uniforms
        # exactly the uniforms used to draw ancestral allele frequencies.
        switches = np.diff(local[0, 0]) != 0
        low = f[0, 1:] < .05 + .9 * (-np.expm1(-.05))
        assert switches.any()
        assert bool(switches[~low].any()) == (not kw)


def test_split_event_error_is_specific(monkeypatch):
    with pytest.raises(ValueError, match="128 source populations"):
        p.simulate_split_coalescent([1] * 129, 1, 1, admixed=1, proportions=[1] * 129)
    msprime = pytest.importorskip("msprime")
    error = msprime._msprime.InputError("Cannot have more than 100 populations in one event.")

    def reject(**kwargs):
        raise error

    monkeypatch.setattr(msprime, "sim_ancestry", reject)
    with pytest.raises(ValueError, match="100 source populations") as exc:
        p.simulate_split_coalescent([1] * 100, 1, 1, seed=7)
    assert exc.value.__cause__ is error
    error = msprime._msprime.InputError("unrelated error")
    with pytest.raises(type(error), match="unrelated"):
        p.simulate_split_coalescent([1, 1], 1, 1, seed=7)


@pytest.mark.parametrize("kind", ["independent", "structured", "phased"])
def test_binomial_tiles_match_whole_panel(kind):
    n, m = 1027, 1024
    rng, ref = np.random.default_rng(0), np.random.default_rng(0)
    if kind == "independent":
        G, peak = _peak(lambda: p.simulate_independent(n, m, seed=rng))
        f = np.where(ref.random(m) < .5, .7, .3)
        expected = ref.binomial(2, f[None, :], size=(n, m))
    else:
        phased = kind == "phased"
        (G, labels), peak = _peak(lambda: p.simulate_population_structure(
            n, m, fst=0, phased=phased, seed=rng))
        f = np.clip(.3 + ref.normal(0, .05, m), .05, .95)
        np.testing.assert_array_equal(labels, ref.integers(0, 3, n))
        expected = ref.binomial(1 if phased else 2, f, size=G.shape)
    assert G.dtype == np.int8 and peak < G.nbytes + 8_000_000
    np.testing.assert_array_equal(G, expected)
    assert rng.bytes(64) == ref.bytes(64)


@pytest.mark.parametrize("rate", [0., .05, 1.])
def test_founder_tiles_preserve_mutation_draws(rate):
    n, m, b = 1051, 523, 512
    rng, ref = np.random.default_rng(8), np.random.default_rng(8)
    G, peak = _peak(lambda: p.simulate_haplotype_blocks(n, m, b, mutation_rate=rate, seed=rng))
    assert peak < G.nbytes + 5_000_000
    for start in range(0, m, b):
        founders = ref.binomial(1, .3, (20, min(m-start, b)))
        hap = founders[ref.integers(0, 20, (n, 2))]
        flip = ref.random(hap.shape) < rate
        np.testing.assert_array_equal(G[:, start:start+b], np.where(flip, 1-hap, hap).sum(axis=1))
    assert rng.bytes(64) == ref.bytes(64)


def test_coalescent_selects_before_dosage_fill(monkeypatch):
    n = 12
    rng, ref = np.random.default_rng(8), np.random.default_rng(8)
    seed = int(ref.integers(1, 2**31-1))
    raw, _, af = coal.simulate_dosages(n, 1e6, recomb_rate=0, seed=seed)
    np.testing.assert_array_equal(af, raw.mean(axis=0) / 2)
    cutoff = 1 / (2*n)
    expected = raw[:, (af > cutoff) & (af < 1-cutoff)]
    widths = []
    build = coal._build_dosages

    def observe(*args):
        widths.append(args[-1].shape[1])
        return build(*args)

    monkeypatch.setattr(coal, "_build_dosages", observe)
    G, _ = p.simulate_coalescent(n, 21, 4, recomb_rate=0, min_maf=cutoff, seed=rng, backend="numba")
    np.testing.assert_array_equal(G, expected[:, :20])
    assert G.flags.c_contiguous and rng.bytes(64) == ref.bytes(64)
    assert widths == [20]
    # Enough for the rounded panel, one short of the requested count.
    failed, pos, freq = coal.simulate_dosages(
        n, 1e6, recomb_rate=0, seed=seed, min_maf=cutoff, target=(expected.shape[1]+1, 20))
    assert failed.shape == (n, 0) and pos.size == freq.size == 0
    empty = p.simulate_by_mutation_rate(n, 1e4, mut_rate=0, seed=1, backend="numba")
    assert empty.shape == (n, 0) and widths == [20]


def test_cholesky_reuses_only_consecutive_widths(monkeypatch):
    widths = []
    factor = np.linalg.cholesky

    def observe(corr):
        widths.append(len(corr))
        return factor(corr)

    monkeypatch.setattr(np.linalg, "cholesky", observe)
    p.simulate_ar1_blocks(4, [7, 7, 5, 5, 7], seed=2)
    assert widths == [7, 5, 7]


@pytest.mark.parametrize("cm", [0., .01, 1000.])
def test_admixture_matches_all_site_choices(cm):
    n, m, k = 512, 100, 64
    alpha = np.random.default_rng(3).random((n, k))
    alpha[:, -1] = 0
    f = np.broadcast_to(np.arange(k)[:, None] % 2, (k, m))
    rng, ref = np.random.default_rng(1), np.random.default_rng(1)
    (G, local), peak = _peak(lambda: p.simulate_admixed(n, f, [m], alpha, cm=cm, phased=True, seed=rng))
    assert peak < 6_000_000  # the full (2n, m, K-1) comparison alone would exceed this
    jump = ref.random((2*n, m)) < np.r_[1., -np.expm1(-np.diff(np.arange(m)*cm)*10/100)]
    cuts = np.cumsum(alpha / alpha.sum(axis=1, keepdims=True), axis=1)[:, :-1]
    cuts[:, -1] = 1
    pick = (ref.random((2*n, m, 1)) >= cuts.repeat(2, axis=0)[:, None]).sum(axis=2)
    ref.standard_normal((2*n, m))
    for j in range(1, m):
        pick[:, j] = np.where(jump[:, j], pick[:, j], pick[:, j-1])
    np.testing.assert_array_equal(local, pick.reshape(n, 2, m))
    np.testing.assert_array_equal(G, local % 2)
    assert rng.bytes(64) == ref.bytes(64)


@pytest.mark.parametrize("cv", [0., .9, 5., 1e160])
def test_block_repair_matches_cyclic_order(cv):
    m, b = 512, 256
    rng, ref = np.random.default_rng(5), np.random.default_rng(5)
    sizes = p.realistic_block_sizes(m, b, cv=cv, seed=rng)
    if cv > 1e154:
        logw = np.sqrt(2*np.log(cv)) * ref.standard_normal(b)
        w = np.exp(logw - logw.max())
    else:
        sigma = np.sqrt(np.log(1 + cv*cv))
        w = ref.lognormal(-.5*sigma*sigma, sigma, size=b)
    expected = np.maximum(1, np.round(w / w.sum() * m)).astype(np.int64)
    drift = int(expected.sum()) - m
    order = np.argsort(expected)
    i = 0
    while drift:
        j = order[-1-i%b] if drift > 0 else order[i%b]
        if drift < 0 or expected[j] > 1:
            expected[j] -= np.sign(drift)
            drift -= np.sign(drift)
        i += 1
    np.testing.assert_array_equal(sizes, expected)
    assert rng.bytes(64) == ref.bytes(64)


def test_hapnest_materializer_releases_copied_batches(monkeypatch):
    def batches(H, n, *args):
        for i in range(n):
            batch = np.full((1, 3), i, dtype=np.int8)
            refs.append(weakref.ref(batch))
            yield batch
            del batch
            assert refs[-1]() is None

    refs = []
    monkeypatch.setattr(hapnest, "iter_hapnest", batches)
    H = np.zeros((1, 2, 3), dtype=np.int8)
    single = p.simulate_hapnest(H, 1, None, None)
    assert single is refs[0]()
    out = np.empty((3, 3), dtype=np.int8)
    assert p.simulate_hapnest(H, 3, None, None, out=out) is out
    np.testing.assert_array_equal(out, [[0]*3, [1]*3, [2]*3])

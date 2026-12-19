"""Regression cases for LD, GWAS and PLINK I/O."""

import math
import os

import numpy as np
import pytest

import phensim
import phensim.io as plink
import phensim.sumstats as stats


@pytest.mark.parametrize("prepared", [False, True])
def test_genetic_correlation_near_null_float32(prepared):
    haplotypes = np.repeat([[0, 0], [0, 1], [1, 0], [1, 1]], [20, 2, 15, 12], axis=0)
    genotypes = np.column_stack((haplotypes.sum(axis=1), haplotypes))
    centered = genotypes - genotypes.mean(axis=0)
    standardized = centered / centered.std(axis=0)
    R = np.corrcoef(genotypes.T).astype(np.float32)
    assert np.linalg.eigvalsh(R.astype(float))[0] < 0
    null = centered.std(axis=0) * [-1., 1., 1.]
    signal = np.array([0.0002, 0., 0.])
    a, b = signal + null, signal - null
    expected = np.corrcoef(standardized @ a, standardized @ b)[0, 1]
    blocks = [(R, np.arange(3))]
    if prepared:
        blocks = phensim.prepare_blocks(blocks)
    actual = phensim.genetic_correlation(a, b, blocks)
    assert -1 <= actual <= 1
    assert actual == pytest.approx(expected, abs=1e-6)


def test_genetic_correlation_null_score_is_undefined():
    R = np.ones((8, 8), dtype=np.float32)
    a = np.tile([1., -1.], 4)
    assert np.isnan(phensim.genetic_correlation(a, np.ones(8), [(R, np.arange(8))]))


@pytest.mark.parametrize("scale", [1e-100, 1e100])
def test_genetic_correlation_preserves_scale_for_orthogonal_scores(scale):
    a, b = np.eye(2) * scale
    assert phensim.genetic_correlation(a, b, [(np.eye(2), np.arange(2))]) == 0.0


def test_meta_factor_iterators_match_sequences():
    blocks = [(np.eye(3), np.array([2, 0, 1]))]
    ns = np.array([[10_000., 20_000., 30_000.], [40_000., 20_000., 10_000.]])
    F = np.diag([2., 3., 1.])
    betas = [np.zeros(3)] * 2
    fit = phensim.simulate_meta_sumstats(betas, [blocks] * 2, ns, seed=3,
                                        factors=[None, [F]])
    precision = ns / np.array([[1., 1., 1.], [9., 1., 4.]])
    np.testing.assert_allclose(fit["weights"], precision / precision.sum(axis=0))
    np.testing.assert_allclose(fit["meta"], (fit["weights"] * fit["bhat"]).sum(axis=0))

    lazy = phensim.simulate_meta_sumstats(betas, [blocks] * 2, ns, seed=3,
                                         factors=[None, iter([F])])
    for key in fit:
        np.testing.assert_array_equal(lazy[key], fit[key])
    with pytest.raises(ValueError, match="zero row"):
        phensim.simulate_meta_sumstats(betas, [blocks] * 2, ns, seed=3,
                                        factors=[None, iter([np.diag([0., 1., 1.])])])


def test_exact_ld_validation_skips_band_allclose(monkeypatch):
    ix = np.arange(6)
    R = 0.6 ** np.abs(ix[:, None] - ix[None, :])
    allclose = np.allclose
    shapes = []

    def tracked(x, y, *args, **kwargs):
        shapes.append(np.shape(x))
        return allclose(x, y, *args, **kwargs)

    monkeypatch.setattr(np, "allclose", tracked)
    assert stats._as_blocks([(R, ix)])[0][0] is R
    assert shapes == [(6,)]
    almost = R.copy()
    almost[0, 1] = np.nextafter(almost[0, 1], 1)
    np.testing.assert_array_equal(stats._as_blocks([(almost, ix)])[0][0],
                                  (almost + almost.T) / 2)
    for bad in (np.nan, np.inf, -np.inf, 1.25):
        invalid = R.copy()
        invalid[0, 1] = invalid[1, 0] = bad
        with pytest.raises(ValueError):
            stats._as_blocks([(invalid, ix)])


def test_effect_psd_verdict_skips_eigenvectors(monkeypatch):
    singular = [(np.ones((8, 8)), np.arange(8))]
    kwargs = dict(architecture="polygenic", seed=1)
    expected = phensim.simulate_effects(phensim.prepare_blocks(singular), .3, **kwargs)
    expected_pair = phensim.simulate_effects_pair(phensim.prepare_blocks(singular),
                                                  .2, .3, .4, p=.6, seed=3)

    def unexpected(*args, **kwargs):
        pytest.fail("effect scaling only needs a PSD verdict")

    monkeypatch.setattr(np.linalg, "eigh", unexpected)
    np.testing.assert_array_equal(phensim.simulate_effects(singular, .3, **kwargs), expected)
    np.testing.assert_array_equal(
        phensim.simulate_effects_pair(singular, .2, .3, .4, p=.6, seed=3), expected_pair)
    indefinite = [(np.array([[1., .8, .8], [.8, 1., 0.], [.8, 0., 1.]]), np.arange(3))]
    with pytest.raises(ValueError, match="positive semidefinite"):
        phensim.simulate_effects(indefinite, .3, **kwargs)


def test_prepared_jitter_reuses_factor_and_matches_raw(monkeypatch):
    blocks = [(np.ones((4, 4), dtype=np.float32), np.array([1, 3, 0, 2]))]
    beta = np.array([.01, -.02, .03, -.01])
    n = np.arange(100, 500, 100)
    jitter = 1e-4
    prepared = phensim.prepare_blocks(blocks, jitter=jitter)
    assert phensim.prepare_blocks(prepared, jitter=jitter) is prepared
    assert phensim.prepare_blocks(prepared) is prepared

    def draws(ld, shift):
        return [
            phensim.simulate_sumstats(beta, ld, n, seed=4, jitter=shift),
            *phensim.simulate_sumstats_pair(beta, -beta, ld, n, n_b=250,
                                           noise_correlation=.3, seed=2, jitter=shift),
            phensim.shake_ld(ld, 15, seed=8, jitter=shift)[0][0],
        ]

    expected = {shift: draws(blocks, shift) for shift in (0., jitter, 2 * jitter)}
    for shift in (0., jitter, 2 * jitter):
        for got, want in zip(draws(prepared, shift), expected[shift]):
            np.testing.assert_array_equal(got, want)

    def unexpected(*args, **kwargs):
        pytest.fail("prepared jitter should reuse its factor")

    monkeypatch.setattr(np.linalg, "cholesky", unexpected)
    for got, want in zip(draws(prepared, jitter), expected[jitter]):
        np.testing.assert_array_equal(got, want)


def test_prepared_float32_snapshot_preserves_precision_and_rng():
    ix = np.arange(5)
    R = (0.6 ** np.abs(ix[:, None] - ix[None, :])).astype(np.float32)
    blocks = [(R, ix)]
    beta = np.arange(5) / 100
    expected = phensim.simulate_sumstats(beta, blocks, 1000, seed=41)
    prepared = phensim.prepare_blocks(blocks)
    stored, indices, factor = prepared[0]
    assert stored.dtype == np.float32
    assert factor.dtype == np.float64
    assert not any(arr.flags.writeable for arr in (stored, indices, factor))
    np.testing.assert_allclose(factor @ factor.T, R, atol=1e-15, rtol=0)
    R[:] = 0
    ix[:] = 0
    np.testing.assert_array_equal(phensim.simulate_sumstats(beta, prepared, 1000, seed=41),
                                  expected)


def _ols_oracle(g, y):
    called = (g >= 0) & np.isfinite(g)
    x, y = g[called].astype(float), y[called]
    x, y = x - x[0], y - y[0]
    r = np.corrcoef(x, y)[0, 1]
    se = math.sqrt((1 - r**2) / (len(x) - 2))
    t = r / se
    return r, se, t, math.erfc(abs(t) / math.sqrt(2))


@pytest.mark.parametrize("shift", [1e6, 1e8])
def test_gwas_called_subset_cancellation(shift):
    g = np.array([0., 1., 2., 2., -1., np.nan, -1., np.nan])
    y = np.array([shift, shift + .1, shift + .2, shift + .4, *([-shift] * 4)])
    got = phensim.gwas_scan(g[:, None], y)
    np.testing.assert_allclose([got[k][0] for k in ("beta", "se", "z", "p")],
                               _ols_oracle(g, y), rtol=2e-14)


def test_gwas_complete_integer_tile_against_ols(monkeypatch):
    rng = np.random.default_rng(6)
    G = rng.integers(0, 3, (501, 6), dtype=np.int8)
    G[:, -1] = 2
    y = rng.normal(size=G.shape[0])
    oracle = np.array([_ols_oracle(g, y) for g in G.T[:-1]])

    def unexpected(*args, **kwargs):
        pytest.fail("complete integer tile should not build called-sample masks")

    monkeypatch.setattr(stats, "_called_varies", unexpected)
    got = phensim.gwas_scan(G, y)
    np.testing.assert_allclose(np.column_stack(list(got.values()))[:-1], oracle, atol=1e-14)
    assert all(np.isnan(x[-1]) for x in got.values())


def _triple(prefix):
    return {path.suffix: path.read_bytes()
            for path in prefix.parent.glob(prefix.name + ".*") if path.is_file()}


@pytest.mark.parametrize("overwrite", [False, True])
def test_plink_late_encoding_failure(tmp_path, monkeypatch, overwrite):
    prefix = tmp_path / "panel"
    G = np.array([[0, 2], [1, 1], [2, 0]])
    if overwrite:
        plink.write_plink(G, prefix)
    before = _triple(prefix)
    encode = plink._encode_bed
    calls = []

    def broken(*args):
        calls.append(1)
        if len(calls) == 2:
            raise OSError("injected late encoding failure")
        return encode(*args)

    monkeypatch.setattr(plink, "_encode_bed", broken)
    with pytest.raises(OSError, match="injected"):
        plink.write_plink(G[::-1], prefix, position=[3, 4],
                          sample_ids=["a", "b", "c"], block_size=1)
    assert _triple(prefix) == before
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(prefix.name + s for s in before)


@pytest.mark.parametrize("overwrite", [False, True])
@pytest.mark.parametrize("suffix", [".fam", ".bim", ".bed"])
def test_plink_replace_failure(tmp_path, monkeypatch, overwrite, suffix):
    prefix = tmp_path / "panel"
    G = np.array([[0, 2], [1, 1], [2, 0]])
    if overwrite:
        plink.write_plink(G, prefix)
    before = _triple(prefix)
    replace = os.replace
    failed = []

    def broken(src, dst, *args, **kwargs):
        if str(dst) == str(prefix) + suffix and not failed:
            failed.append(suffix)
            raise OSError("injected replace failure")
        return replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "replace", broken)
    with pytest.raises(OSError, match="injected"):
        plink.write_plink(G[::-1], prefix, position=[3, 4],
                          sample_ids=["a", "b", "c"], block_size=1)
    assert _triple(prefix) == before
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(prefix.name + s for s in before)


@pytest.mark.parametrize("suffix", [".fam", ".bim", ".bed"])
def test_plink_backup_failure(tmp_path, monkeypatch, suffix):
    prefix = tmp_path / "panel"
    G = np.array([[0, 2], [1, 1], [2, 0]])
    plink.write_plink(G, prefix)
    before = _triple(prefix)
    replace = os.replace

    def broken(src, dst, *args, **kwargs):
        if str(src) == str(prefix) + suffix:
            raise OSError("injected backup failure")
        return replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "replace", broken)
    with pytest.raises(OSError, match="injected"):
        plink.write_plink(G[::-1], prefix, position=[3, 4], sample_ids=["a", "b", "c"])
    assert _triple(prefix) == before
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(prefix.name + s for s in before)


def test_plink_failed_rollback_has_no_readable_triple(tmp_path, monkeypatch):
    prefix = tmp_path / "panel"
    G = np.array([[0, 2], [1, 1], [2, 0]])
    plink.write_plink(G, prefix)
    before = _triple(prefix)
    replace = os.replace

    def broken(src, dst, *args, **kwargs):
        if str(dst) == str(prefix) + ".bim":
            raise OSError("persistent BIM replace failure")
        return replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "replace", broken)
    with pytest.raises(OSError, match="recover"):
        plink.write_plink(G[::-1], prefix, position=[3, 4], sample_ids=["a", "b", "c"])
    assert not (tmp_path / "panel.bed").exists()
    assert before[".bed"] in [path.read_bytes() for path in tmp_path.rglob("*")
                              if path.is_file()]


def test_plink_interrupt_after_bed_rename(tmp_path, monkeypatch):
    prefix = tmp_path / "panel"
    G = np.array([[0, 2], [1, 1], [2, 0]])
    plink.write_plink(G, prefix)
    before = _triple(prefix)
    replace = os.replace
    bed_interrupt = False

    def interrupt(src, dst, *args, **kwargs):
        nonlocal bed_interrupt
        replace(src, dst, *args, **kwargs)
        if str(dst) == str(prefix) + ".bed" and not bed_interrupt:
            bed_interrupt = True
            raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", interrupt)
    with pytest.raises(KeyboardInterrupt):
        plink.write_plink(G[::-1], prefix, position=[3, 4], sample_ids=["a", "b", "c"])
    assert _triple(prefix) == before


@pytest.mark.parametrize("kwargs", [
    {"sample_ids": [0]},
    {"sample_ids": ["0"]},
    {"position": [2**31 - 1]},
    {"position": [float(2**31 - 1)]},
    {"position": np.array([2**31 - 1], dtype=np.float32)},
])
def test_plink_rejects_unreadable_metadata(tmp_path, kwargs):
    with pytest.raises(ValueError, match="sample_ids|base-pair"):
        plink.write_plink(np.zeros((1, 1), dtype=np.int8), tmp_path / "panel", **kwargs)
    assert list(tmp_path.iterdir()) == []


def test_plink_validates_each_genotype_tile_once(tmp_path, monkeypatch):
    G = np.array([[0., 2., np.nan], [1., -1., 1.], [2., 0., 2.]])
    check = plink._plink_genotypes
    widths = []

    def counted(tile):
        widths.append(tile.shape[1])
        return check(tile)

    monkeypatch.setattr(plink, "_plink_genotypes", counted)
    prefix = tmp_path / "panel"
    plink.write_plink(G, prefix, block_size=2)
    assert widths == [2, 1]
    assert (tmp_path / "panel.bed").read_bytes() == b"\x6c\x1b\x01\x38\x07\x39"

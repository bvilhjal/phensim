"""Regression probes for causal eligibility and the default structure axis."""

import numpy as np
import pytest

import phensim
from phensim import phenotypes as phen


@pytest.mark.parametrize("simulate", [phensim.simulate_trait,
    phensim.simulate_binary_trait, phensim.simulate_confounded_trait,
    phensim.simulate_gxe_trait, phensim.simulate_correlated_traits])
@pytest.mark.parametrize("dtype", [np.int8, np.float64])
def test_automatic_causal_variants_have_observed_variation(simulate, dtype):
    G = np.ones((30, 20), dtype=dtype)
    if dtype == np.float64:
        G[:, :10] = 0.1  # exact constancy, despite roundoff in centering
    G[:, 17] = np.arange(30) % 3
    for seed in range(8):
        tr = simulate(G, n_causal=1, seed=seed)
        np.testing.assert_array_equal(tr["causal"], [17])


def test_causal_count_is_capped_at_variable_columns():
    G = np.tile([0, 1, 2, 0], (30, 1))
    G[:, 2] = np.arange(30) % 3
    tr = phensim.simulate_trait(G, architecture="qtl", n_causal=20)
    np.testing.assert_array_equal(tr["causal"], [2])
    assert tr["q"].var() == pytest.approx(0.5)


@pytest.mark.parametrize("causal", [[0], [0, 2]])
def test_explicit_constant_causal_column_is_rejected(causal):
    G = np.tile([0.1, 1, 2], (30, 1))
    G[:, 2] = np.arange(30) % 3
    with pytest.raises(ValueError, match="causal.*constant"):
        phensim.simulate_trait(G, architecture="qtl", causal=np.array(causal))


def test_no_variable_causal_columns_has_actionable_error():
    with pytest.raises(ValueError, match="polymorphic causal variant"):
        phensim.simulate_trait(np.ones((20, 5)), architecture="qtl")
    tr = phensim.simulate_trait(np.ones((20, 5)), h2=0)
    assert tr["causal"].size == 0
    np.testing.assert_array_equal(tr["liability"], tr["e"])


@pytest.mark.parametrize("h2,interaction_h2", [(0.5, 0.2), (0.2, 0.2), (0.5, 0)])
def test_gxe_zero_causal_error_names_components(h2, interaction_h2):
    G = phensim.simulate_independent(30, 20)
    with pytest.raises(ValueError, match="additive or interaction variance"):
        phensim.simulate_gxe_trait(G, h2=h2, interaction_h2=interaction_h2, n_causal=0)


def test_default_environment_is_invariant_to_eigenvector_sign(monkeypatch):
    G = phensim.simulate_independent(30, 50)
    kwargs = dict(h2=0, n_causal=0, seed=23)
    expected = phensim.simulate_confounded_trait(G, **kwargs)
    real_eigh = np.linalg.eigh

    def flipped(*args, **kwargs):
        lam, U = real_eigh(*args, **kwargs)
        U[:, -1] *= -1
        return lam, U

    monkeypatch.setattr(np.linalg, "eigh", flipped)
    actual = phensim.simulate_confounded_trait(G, **kwargs)
    for key in ("structure", "liability", "y"):
        np.testing.assert_array_equal(actual[key], expected[key])
    axis = real_eigh(phensim.grm(G))[1][:, -1]
    axis *= np.sign(axis[np.argmax(np.abs(axis))])
    np.testing.assert_allclose(expected["structure"],
        np.sqrt(0.6) * (axis - axis.mean()) / axis.std())


def test_binary_threshold_uses_the_small_tail(monkeypatch):
    liability = np.array([7.1, 7.4, 8.0])
    monkeypatch.setattr(phen, "simulate_trait", lambda *a, **k: {"liability": liability})
    tr = phensim.simulate_binary_trait(None, prevalence=1e-13)
    np.testing.assert_array_equal(tr["case_control"], [0, 1, 1])


def test_supplied_kinship_scale_is_retained():
    G = phensim.simulate_independent(30, 20)
    kwargs = dict(architecture="infinitesimal", h2=0.5, n_causal=0, seed=11)
    base = phensim.simulate_trait(G, K=np.eye(30), **kwargs)
    scaled = phensim.simulate_trait(G, K=3 * np.eye(30), **kwargs)
    np.testing.assert_allclose(scaled["u"], np.sqrt(3) * base["u"], rtol=1e-14)


@pytest.mark.parametrize("rg", [-1., .6, 1.])
def test_correlated_background_preserves_gaussian_factor_draws(rg):
    # Orthogonal contrasts with unequal multiplicities give a structured,
    # rank-two genetic covariance. Random SD normalization changes its shape.
    a = np.tile([0, 0, 2, 2], 10)
    b = np.tile([0, 2, 0, 2], 10)
    G = np.column_stack([a] * 9 + [b])
    n, m = G.shape
    Z = (G - G.mean(0)) / G.std(0)
    F = np.column_stack([np.sqrt((n - 1) / (n * m)) * Z,
                         np.full(n, 1 / np.sqrt(n))])
    np.testing.assert_allclose(F @ F.T, phensim.grm(G), atol=1e-14)
    rng = np.random.default_rng(77)
    shared = F @ rng.standard_normal(m + 1)
    independent = F @ rng.standard_normal(m + 1)
    tr = phensim.simulate_correlated_traits(G, rg=rg, n_causal=1, seed=77)
    np.testing.assert_allclose(tr["u_a"], shared, atol=1e-14)
    np.testing.assert_allclose(tr["u_b"], rg * shared + np.sqrt(1 - rg**2) * independent,
                               atol=1e-14)


@pytest.mark.parametrize("trait", [
    {"case_control": np.array([0, 1, 0, 1, 0])},                    # no liability
    {"liability": np.zeros(5)},                                     # no case_control
    {"case_control": np.array([0, 1, 2, 0, 1]),
     "liability": np.zeros(5)},                                     # value 2
    {"case_control": np.array([0, 1, 0.5, 0, 1]),
     "liability": np.zeros(5)},                                     # fractional
    {"case_control": np.array([0, 1, np.nan, 0, 1]),
     "liability": np.zeros(5)},                                     # NaN
    {"case_control": np.array([0, 1, 0, 0, 1]),
     "liability": np.zeros(6)},                                     # length mismatch
    {"case_control": np.array([0, 1, 0, 0, 1]),
     "liability": np.array([0., 1., np.nan, 0., 1.])},              # NaN liability
    {"case_control": np.ones((5, 1), dtype=int),
     "liability": np.zeros(5)},                                     # 2-D vector
])
def test_ascertain_rejects_bad_trait_dicts(trait):
    with pytest.raises(ValueError):
        phensim.ascertain_case_control(trait, 1, 1)


@pytest.mark.parametrize("n_cases,n_controls", [
    (-1, 1), (1, -1), (1.5, 1), (1, 0.5), (True, 1), (np.nan, 1),
])
def test_ascertain_rejects_bad_counts(n_cases, n_controls):
    trait = {"case_control": np.array([0, 1, 0, 1, 0]),
             "liability": np.arange(5.0)}
    with pytest.raises(ValueError, match="nonnegative integer"):
        phensim.ascertain_case_control(trait, n_cases, n_controls)


def test_ascertain_allows_zero_counts_and_vector_input():
    trait = {"case_control": np.array([0, 1, 0, 1, 0]),
             "liability": np.arange(5.0)}
    out = phensim.ascertain_case_control(trait, 0, 2, seed=1)
    assert out["index"].size == 2 and out["case_control"].sum() == 0
    vec = phensim.ascertain_case_control(np.array([0, 1, 0, 1, 0]), 1, 2, seed=1)
    assert vec["index"].size == 3 and "liability" not in vec


def test_constant_exposures_are_not_standardized():
    # Centering 0.1s leaves roundoff (SD ~1e-17) that standardized to -1s.
    G = np.random.default_rng(0).integers(0, 3, (1000, 20)).astype(np.int8)
    E = np.full(1000, 0.1)
    with pytest.raises(ValueError, match="constant"):
        phensim.simulate_gxe_trait(G, E, h2=.5, interaction_h2=.2, n_causal=1)
    with pytest.raises(ValueError, match="constant"):
        phensim.simulate_confounded_trait(G, environment=E)
    small = 1e3 + 1e-6 * np.random.default_rng(1).standard_normal(1000)
    tr = phensim.simulate_gxe_trait(G, small, h2=.5, interaction_h2=.2, n_causal=1)
    np.testing.assert_allclose(tr["environment"], (small - small.mean()) / small.std(), atol=1e-5)


def test_intercept_kinship_axis_needs_an_explicit_environment():
    n = 100
    G = np.random.default_rng(2).integers(0, 3, (n, 20)).astype(np.int8)
    for dtype in (np.float64, np.float32):
        with pytest.raises(ValueError, match="intercept"):
            phensim.simulate_confounded_trait(G, K=(0.8 * np.eye(n) + 0.2).astype(dtype))


@pytest.mark.parametrize("cases", [np.inf, np.nan])
def test_effective_size_needs_finite_counts(cases):
    with pytest.raises(ValueError, match="finite"):
        phensim.n_eff_case_control(cases, 500)

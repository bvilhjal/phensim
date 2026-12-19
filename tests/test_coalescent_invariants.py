"""Linked-segment invariants and a bounded independent coalescent comparison."""

import inspect
import sys

import numpy as np
import pytest

from phensim import _coalescent as coal


def _hudson_buffers():
    """Generously sized work buffers for a direct ``_hudson`` call."""
    S, E, N, C = 8192, 32768, 8192, 2048
    return [np.empty(S), np.empty(S), np.empty(S, dtype=np.int64), np.empty(S, dtype=np.int64),
            np.empty(S, dtype=np.int64), np.empty(S, dtype=np.int64),
            np.empty(C, dtype=np.int64), np.empty(C, dtype=np.int64), np.zeros(C), np.zeros(C+1),
            np.empty(E), np.empty(E), np.empty(E, dtype=np.int64), np.empty(E, dtype=np.int64), np.empty(N)]


def _lineage_invariant_observer(fn):
    """``sys.settrace`` observer asserting the linked-segment and
    recombination-weight invariants at every event boundary of ``fn``.
    Returns ``(trace, state)`` with counters in ``state``."""
    lines, first = inspect.getsourcelines(fn)
    event_line = first + next(i for i, line in enumerate(lines) if line.strip() == "while num_lineages > 1:")
    state = {"observations": 0, "previous_count": 4, "recombinations": 0}

    def trace(frame, event, arg):
        if frame.f_code is fn.__code__ and event == "line" and frame.f_lineno == event_line:
            s = frame.f_locals
            k = s["num_lineages"]
            state["recombinations"] += k > state["previous_count"]
            state["previous_count"] = k
            spans = []
            for slot in range(k):
                head = node = int(s["slot_head"][slot])
                assert s["seg_prev"][head] == -1
                while s["seg_next"][node] != -1:
                    following = int(s["seg_next"][node])
                    assert s["seg_prev"][following] == node
                    assert s["seg_right"][node] <= s["seg_left"][following]
                    node = following
                assert s["slot_tail"][slot] == node
                span = s["seg_right"][node] - s["seg_left"][head]
                np.testing.assert_allclose(s["slot_link"][slot], span, atol=1e-8)
                spans.append(span)
            np.testing.assert_allclose(s["total_links"], sum(spans), atol=1e-7)
            # Fenwick's last slot is the total because capacity is a power of 2.
            np.testing.assert_allclose(s["fw"][-1], sum(spans), atol=1e-7)
            state["observations"] += 1
        return trace

    return trace, state


@pytest.mark.parametrize("seed", [1, 17])
def test_hudson_lineage_tails_and_recombination_weights(seed):
    # Observe the reference Python body between events. No production debug
    # branch or full-ARG instrumentation is needed in the compiled hot loop.
    fn = getattr(coal._hudson, "py_func", coal._hudson)
    trace, state = _lineage_invariant_observer(fn)
    previous_trace, random_state = sys.gettrace(), np.random.get_state()
    sys.settrace(trace)
    try:
        status, _, _ = fn(4, 100000., 1e-8, 10000., seed, *_hudson_buffers())
    finally:
        sys.settrace(previous_trace)
        np.random.set_state(random_state)
    assert status == 0 and state["observations"] > 5 and state["recombinations"] > 0


@pytest.mark.parametrize("forced", [0.0, np.nextafter(1.0, 0.0), "past-tail"])
def test_hudson_breakpoint_endpoint_draws(forced):
    """Endpoint breakpoint draws clamp to the representable interior.

    ``np.random.random`` is intercepted only at the breakpoint draw line
    of the reference Python body. A 0.0 draw lands exactly on
    ``left(head)``; a largest-sub-1 draw can round up onto
    ``right(tail)``, and ``'past-tail'`` pushes the draw to a quotient
    that lands strictly above it. Without the interior clamp these used
    to walk off the segment list and index the arrays at -1. The lineage
    invariants must still hold at every event boundary.
    """
    fn = getattr(coal._hudson, "py_func", coal._hudson)
    lines, first = inspect.getsourcelines(fn)
    bp_line = first + next(
        i for i, line in enumerate(lines)
        if "np.random.random()" in line and "slot_link" in line)
    original_random = np.random.random
    breakpoint_draws = 0

    def guarded_random(*args, **kwargs):
        nonlocal breakpoint_draws
        caller = inspect.currentframe().f_back
        if caller.f_code is fn.__code__ and caller.f_lineno == bp_line:
            breakpoint_draws += 1
            if forced == "past-tail":
                s = caller.f_locals
                slot = s["slot"]
                hi = s["seg_right"][s["slot_tail"][slot]]
                quotient = (hi - s["lo_pos"]) / s["slot_link"][slot]
                return np.nextafter(np.nextafter(quotient, np.inf), np.inf)
            return forced
        return original_random(*args, **kwargs)

    trace, state = _lineage_invariant_observer(fn)
    previous_trace, random_state = sys.gettrace(), np.random.get_state()
    np.random.random = guarded_random
    sys.settrace(trace)
    try:
        status, _, _ = fn(4, 100000., 1e-8, 10000., 3, *_hudson_buffers())
    finally:
        sys.settrace(previous_trace)
        np.random.random = original_random
        np.random.set_state(random_state)
    assert breakpoint_draws > 0
    assert status == 0 and state["observations"] > 5 and state["recombinations"] > 0


def _summaries(G, pos):
    af = G.mean(0)/2
    common = (af >= 0.1) & (af <= 0.9)
    X, pos = G[:, common].astype(float), pos[common]
    sd = X.std(0)
    X, pos = X[:, sd > 0], pos[sd > 0]
    X = (X-X.mean(0))/X.std(0)
    i, j = np.triu_indices(X.shape[1], 1)
    r2 = (X.T @ X / X.shape[0])[i, j]**2
    distance = pos[j]-pos[i]
    return [G.shape[1], (2*af*(1-af)).sum(),
            r2[distance < 5000].mean(), r2[distance >= 20000].mean()]


@pytest.mark.parametrize("active", [1, 3, 5, 8])
def test_fenwick_draw_stays_in_active_slots(active):
    fw = np.zeros(17)
    weights = np.arange(1, active + 1, dtype=float)
    for slot, weight in enumerate(weights):
        coal._fw_update(fw, slot, weight)
    # A cleared high slot can retain a cancellation residual. The separately
    # accumulated total can also exceed the active tree sum by several ULPs.
    coal._fw_update(fw, active, 1e-12)
    total = weights.sum()
    for find in {coal._fw_find, getattr(coal._fw_find, "py_func", coal._fw_find)}:
        for value in [0., .5, total - .5, np.nextafter(total, np.inf)]:
            expected = min(np.searchsorted(np.cumsum(weights), value, side="right"), active - 1)
            assert find(fw, active, value) == expected


@pytest.mark.parametrize("right", [100000., 200000.])
def test_mutation_upper_tail_stays_on_its_branch(monkeypatch, right):
    left = 95000.
    edge_child, edge_parent = np.array([4, 0, 1]), np.array([5, 4, 4])
    edge_left, edge_right = np.full(3, left), np.full(3, right)
    times = np.array([0., 0., 0., 0., 1., 2.])
    pos, node = np.empty(3), np.empty(3, dtype=np.int64)
    fn = getattr(coal._draw_mutations, "py_func", coal._draw_mutations)
    monkeypatch.setattr(np.random, "poisson", lambda lam: 1)
    monkeypatch.setattr(np.random, "random", lambda: np.nextafter(1., 0.))
    random_state = np.random.get_state()
    try:
        status, count = fn(edge_child, edge_parent, edge_left, edge_right, times, 3, 1., 3, pos, node)
    finally:
        np.random.set_state(random_state)
    assert status == 0 and count == 3
    assert np.all((left <= pos) & (pos < right))
    dosage = np.zeros((2, 3), dtype=np.int8)
    bufs = [np.empty(6, dtype=np.int64) for _ in range(6)]
    coal._build_dosages(edge_child, edge_parent, edge_left, edge_right, 3,
                       np.arange(3), np.arange(3), pos, node, 3, 200000., 4, *bufs, dosage)
    np.testing.assert_array_equal(dosage, [[2, 1, 1], [0, 0, 0]])


@pytest.mark.slow
@pytest.mark.parametrize("recomb_rate", [0, 1e-8])
def test_msprime_site_diversity_and_ld_summaries(recomb_rate):
    """Selected distributional checks, not a claim of backend equivalence."""
    msprime = pytest.importorskip("msprime")
    builtin, reference = [], []
    for seed in range(1, 76):
        G, pos, _ = coal.simulate_dosages(20, 50000, recomb_rate=recomb_rate, seed=seed)
        builtin.append(_summaries(G, pos))
        ts = msprime.sim_ancestry(20, ploidy=2, population_size=10000, sequence_length=50000,
                                 recombination_rate=recomb_rate, discrete_genome=False, random_seed=seed)
        ts = msprime.sim_mutations(ts, rate=1e-8, discrete_genome=False,
                                  random_seed=seed+100000, model=msprime.BinaryMutationModel())
        H = ts.genotype_matrix()
        reference.append(_summaries((H[:, ::2] + H[:, 1::2]).T, ts.tables.sites.position))
    a, b = np.asarray(builtin), np.asarray(reference)
    difference = np.abs(a.mean(0)-b.mean(0))
    standard_error = np.sqrt((a.var(0, ddof=1)+b.var(0, ddof=1))/len(a))
    assert np.all(difference < 5*standard_error), (difference, standard_error)
    if recomb_rate > 0:
        assert a[:, 2].mean() > a[:, 3].mean()


# --------------------------------------------------------------------------- #
# Output properties (moved from ldpred3's benchmarks/tests/test_simulate.py,
# which tested this kernel before it moved here).
# --------------------------------------------------------------------------- #
needs_jit = pytest.mark.skipif(not coal.HAVE_NUMBA, reason="too slow without the Numba JIT")


def test_sites_are_segregating_and_in_physical_order():
    # A site fixed for the derived allele would need a mutation above an
    # MRCA, which the nsamp == 2n drop rule forbids.
    G, pos, af = coal.simulate_dosages(50, 1e5, seed=5)
    ac = G.sum(0)
    assert G.shape[1] > 0 and ac.min() >= 1 and ac.max() <= 2 * 50 - 1
    assert np.all(np.diff(pos) >= 0)
    np.testing.assert_array_equal(af, ac / 100)


@pytest.mark.numba
@needs_jit
def test_ld_decays_with_distance():
    G, pos, af = coal.simulate_dosages(300, 1e6, recomb_rate=1e-8, mut_rate=1e-8, seed=1)
    common = (af > 0.05) & (af < 0.95)
    X, P = G[:, common].astype(float), pos[common]
    X = (X - X.mean(0)) / X.std(0)
    idx = np.random.default_rng(0).integers(0, X.shape[1], size=(6000, 2))
    idx = idx[idx[:, 0] != idx[:, 1]]
    d = np.abs(P[idx[:, 0]] - P[idx[:, 1]])
    r2 = (X[:, idx[:, 0]] * X[:, idx[:, 1]]).mean(0) ** 2
    near, far = r2[d < 5e3].mean(), r2[d > 5e4].mean()
    assert near > 0.1 and near > far > 0.0


@pytest.mark.numba
@needs_jit
def test_buffers_grow_under_high_recombination():
    # rho ~ 8000 overflows the first segment/edge/node buffers; the retry
    # must still return a valid, sorted dosage matrix.
    G, pos, _ = coal.simulate_dosages(1000, 2e7, recomb_rate=1e-8, mut_rate=1e-8, seed=2)
    ac = G.sum(0)
    assert G.shape[0] == 1000 and G.shape[1] > 1000
    assert ac.min() >= 1 and ac.max() <= 2 * 1000 - 1
    assert np.all(np.diff(pos) >= 0)


@pytest.mark.numba
@needs_jit
def test_memory_scales_with_output_not_haplotypes():
    import tracemalloc

    coal.simulate_dosages(10, 1e5, seed=1)  # compile outside the measurement
    tracemalloc.start()
    G, _, _ = coal.simulate_dosages(2000, 2e6, seed=1)
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    # A dense float64 n-by-sites matrix alone would be 8x the int8 output,
    # and a 2n-wide haplotype matrix twice that again.
    assert G.shape[1] > 100 and peak < 6 * G.nbytes + 40 * 2**20


@pytest.mark.slow
def test_msprime_site_frequency_spectrum():
    """Folded SFS, diversity and site counts against msprime (continuous genome)."""
    msprime = pytest.importorskip("msprime")
    n, L, reps = 60, 2e5, 30

    def summary(G):
        two_n = 2 * G.shape[0]
        ac = G.sum(0)
        p = ac / two_n
        sfs = np.bincount(np.minimum(ac, two_n - ac), minlength=two_n // 2 + 1)[1:]
        return G.shape[1], np.sum(2 * p * (1 - p) * two_n / (two_n - 1)), sfs.astype(float)

    def aggregate(draw):
        S, pi, sfs = zip(*(summary(draw(seed)) for seed in range(1, reps + 1)))
        total = np.sum(sfs, axis=0)
        return np.mean(S), np.mean(pi), total / total.sum()

    def builtin(seed):
        return coal.simulate_dosages(n, L, recomb_rate=1e-8, mut_rate=1e-8, seed=seed)[0]

    def reference(seed):
        ts = msprime.sim_ancestry(n, ploidy=2, population_size=10_000, sequence_length=L,
                                  recombination_rate=1e-8, discrete_genome=False, random_seed=seed)
        ts = msprime.sim_mutations(ts, rate=1e-8, discrete_genome=False,
                                   random_seed=seed + 100_000,  # never the ancestry seed
                                   model=msprime.BinaryMutationModel())
        H = ts.genotype_matrix()
        return (H[:, 0::2] + H[:, 1::2]).T

    S_b, pi_b, sfs_b = aggregate(builtin)
    S_r, pi_r, sfs_r = aggregate(reference)
    theta = 4 * 10_000 * 1e-8 * L
    assert abs(pi_b - theta) / theta < 0.15 and abs(pi_r - theta) / theta < 0.15
    assert abs(S_b - S_r) / S_r < 0.10
    assert np.abs(sfs_b[:6] - sfs_r[:6]).max() < 0.02
    assert np.abs(sfs_b - sfs_r).sum() < 0.15


@pytest.mark.slow
def test_msprime_site_counts_match_the_conditional_tree_length():
    # Given the tree, the site count is Poisson(mu * L * tree length). Reusing
    # the ancestry seed for mutations gave a residual of +.23 (SE .02) here.
    msprime = pytest.importorskip("msprime")
    from phensim.genotypes import _coalescent_dosages
    L, mu, reps = 2500, 1e-8, 2000
    residual = np.empty(reps)
    for s in range(1, reps + 1):
        dos, _af = _coalescent_dosages(2, L, recomb_rate=0.0, mut_rate=mu, Ne=10_000,
                                       seed=s, backend="msprime")
        ts = msprime.sim_ancestry(samples=2, ploidy=2, population_size=10_000,
                                  recombination_rate=0.0, sequence_length=L,
                                  discrete_genome=False, random_seed=s)
        residual[s - 1] = dos.shape[1] - mu * L * ts.first().total_branch_length
    assert abs(residual.mean()) < 4 * residual.std(ddof=1) / np.sqrt(reps)


@pytest.mark.parametrize("index,limit,status", [(0, 4, 1), (10, 1, 2), (14, 4, 3)])
def test_hudson_reports_exhausted_buffer(index, limit, status):
    buffers = _hudson_buffers()
    buffers[index] = buffers[index][:limit]
    # Force recombination first for the segment test and coalescence otherwise.
    rec = 1e-3 if status == 1 else 0.
    result = coal._call_random_kernel(coal._hudson, 4, 1e5, rec, 1e4, 7, *buffers)
    assert result[0] == status


def test_mutation_buffer_overflow_signals_retry():
    child, parent = np.array([0]), np.array([1])
    status, _ = coal._call_random_kernel(
        coal._draw_mutations, child, parent, np.array([0.]), np.array([1.]),
        np.array([0., 100.]), 1, 1., 7, np.empty(1), np.empty(1, dtype=np.int64))
    assert status == 1

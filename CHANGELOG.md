# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [1.2.0] - 2026-12-24

### Added

- `simulate_mixture_effects` draws effects from a variance mixture with its own
  component probabilities for each variant, for example from an annotation.
- `simulate_lowrank_ld` and `simulate_lowrank_sumstats` simulate GWAS effects
  under compact int8 low-rank LD. This code came from ldpred3-gwfm.

## [1.1.0] - 2026-12-20

Results can change when seeds are omitted, when msprime draws mutations
or when meta-analysis uses supplied noise factors. Tiled trait simulations
can also differ by floating-point roundoff.

### Fixed

- Liability-scale conversion preserves ordinary estimates and avoids
  division by zero when squaring a tiny prevalence or density underflows.
- Nine genotype and ancestry entry points now have separate reproducible
  default streams. Pass `seed=0` to replay their old defaults. To draw
  independent replicates, pass one advancing Generator across calls.
- `write_plink` stages all three files, publishes the BED last and attempts
  to restore the previous set on failure. Wait until the writer finishes
  before reading. IID `0` and positions outside 0–2,147,483,646 are rejected.
- GWAS recomputes unstable moments in the called samples. Genetic
  correlation uses LD factors near null directions. Meta-analysis accepts
  one-shot iterators of noise factors and reuses them for the weights.
- Summary-statistic functions that omit `seed` no longer share one stream.
  Every omitted seed was 0, so `simulate_effects` and `simulate_sumstats`
  called with defaults drew the same normal vector: with dense effects
  under identity LD the GWAS noise was parallel to the truth, which
  inflated the marginal signal (2.04x in the review's dense check) and let
  a score built from the GWAS effects
  reach the genetic R² ceiling (0.30 instead of 0.236 in the review's
  check). Each of `simulate_gaussian_individuals`, `simulate_effects`,
  `simulate_effects_pair`, `simulate_sumstats`, `simulate_sumstats_pair`,
  `shake_ld` and `simulate_meta_sumstats` now defaults to a fixed
  `SeedSequence` stream of its own, under a private 128-bit root that no
  ordinary seed or spawned child reaches. One
  integer passed to two functions still restarts one stream; the docs now
  say so and recommend one Generator or distinct integers.
- The msprime backend (`simulate_coalescent`, `simulate_by_mutation_rate`,
  `simulate_genome`, `simulate_split_coalescent`) seeded `sim_mutations`
  with the ancestry seed, which coupled mutation placement to the
  coalescent times and inflated site counts on short nonrecombining
  segments (+0.18 sites on a 1.0 expectation for one diploid). The mutation
  seed is now derived from the ancestry seed, so a seed still fixes the
  genealogy across mutation rates. Integer-seeded msprime draws change;
  bipred distinguishes the new `msprime-v3` draws from `msprime-v2`.
  Multipgs’ msprime results will change when its phensim pin moves. The built-in engine's draws are unchanged.
- `genetic_correlation` checks that raw LD blocks are positive
  semidefinite, as `simulate_effects` does. Thresholded LD returned
  "correlations" above one (1.167 in the review).
- `simulate_meta_sumstats` weights by inverse variance when noise
  `factors` are supplied: marker `j` has variance `(F F')_jj / n_j`, not
  `1 / n_j`. Sample-size weights were wrong for non-unit factor rows
  (weights .5/.5 instead of .8/.2 for factors `I` and `2I`). A zero factor
  row raises. It also accepts a mix of scalar and per-variant sample sizes.
- Trait simulators refuse constant components. Centering a constant
  exposure left roundoff that standardized to an arbitrary ±1 pattern, so
  `simulate_gxe_trait` built an interaction collinear with the additive
  QTL and `simulate_confounded_trait` returned negligible structure
  variance. A constant leading kinship eigenvector (e.g. `K = aI + bJ`) now
  asks for an explicit `environment` instead of becoming arbitrary
  structure.
- `shake_ld` rejects a supplied factor with a zero row, which returned a
  zero diagonal.
- `simulate_admixed` rejects more than 128 ancestries; local-ancestry labels
  are int8 and index 128 wrapped to -128.
- `n_eff_case_control` requires finite counts; infinite cases returned 4x the
  controls and NaN propagated.
- `simulate_pedigree` warns when sibling exclusion ends the lineage before
  `gens` generations; the pedigree and draw order are unchanged.
- `benchmarks/ld_decay_validation.py` no longer claims backend agreement
  when msprime is absent, and seeds its msprime mutations separately.

### Changed

- Genotype simulation, trait draws and kinship calculations use bounded
  tiles. The built-in coalescent constructs dosages only for retained sites.
  Prepared LD preserves float32 input storage and uses float64 arithmetic.
  `prepare_blocks(blocks, jitter=value)` can cache an extra factor for
  repeated draws at that jitter.
- `gwas_scan` converts genotypes to float64 in column tiles of about 16 MB
  instead of the whole panel: peak traced memory fell from 218 to 55 MB on
  2,048 x 4,096 int8 calls, 520 to 54 MB at 20,000 x 1,000 and 860 to
  80 MB at 1,000,000 x 32. Tiles are column-major, so the narrow tiles of
  biobank sample sizes run no slower (0.30 s against 0.43 s at
  1,000,000 x 32). Outputs agree to roundoff (within 1.2e-14).
- `simulate_genome` fills its output in place instead of holding every
  chromosome until a final concatenation: peak traced memory fell from 63
  to 37 MB at 1,000 x 22,000 over 22 chromosomes, with identical output.
- Documentation: the guide explains how to score simulated effects in
  PLINK (divide by the training dosage SD, `sum`, center) and restricts the
  fixed LD-decay statement to AR(1) blocks (haplotype-block LD does not
  decay within a block). The guide, technical reference and docstrings note
  that `simulate_split_coalescent`'s `fst` is the demographic target, which
  ascertained SNPs overestimate slightly, and the technical reference and
  `simulate_by_mutation_rate` that a higher mutation rate gives more
  variants in expectation. The
  report qualifies the null-scan calibration (λ_GC says nothing about the
  far tail; a nominal 5e-8 test rejects at 1.5e-7 with 200 calls) and
  `gwas_scan` documents exact Student tails, `df = (1 - beta**2) / se**2`.
  Corrected the HAPNEST reference title.
- The README opens with an install note and a first simulation that shows
  both routes to GWAS results, and lists the modules in one table; the
  per-function detail it repeated now lives only in the guide. Every guide
  example runs on its own, the guide gives advice on choosing an LD model
  and on reference-panel mismatch, and the stratification recipe moved
  there from the README. The technical reference lists all test files.
- CI runs the Python 3.9 floor job on ubuntu-24.04: `ubuntu-latest` is now
  Ubuntu 26.04, for which setup-python has no Python 3.9 build.

## [1.0.3] - 2026-11-20

Seeded simulator outputs are unchanged.

### Fixed

- `write_plink` gives every variant a unique ID: the second and later
  variants at one chromosome and position get `_2`, `_3`, ... appended.
  They previously shared `sim_<chr>_<pos>`, which PLINK's `--extract` and
  `--score` cannot tell apart.
- `ibs_kinship` rejects called values other than 0, 1 and 2. A fractional
  dosage matched no genotype class, so identical individuals scored 0.
- `simulate_trait` and the traits built on it warn when a supplied `K` has
  negative eigenvalues beyond roundoff, which are set to zero, and raise
  when `K` has no positive eigenvalue. A negated GRM previously gave an
  all-zero background without notice.

### Changed

- Clarified the general LD covariance-factor helper, shared the AR(1)
  innovation-SD definition between population simulators, and removed a
  repeated correlated-trait calculation. Added direct PD/singular factor
  coverage; public APIs are unchanged.
- CI and the package classifiers cover Python 3.14.
- Documented the seed contracts of the coalescent functions, that
  `simulate_by_mutation_rate` redraws mutations at each rate (a higher rate
  does not add to a lower rate's variants), that the scaled `ibs_kinship`
  is indefinite, and the PLINK variant IDs.
- Regenerated the technical report's measurements at this version; they
  were the 1.0.0.dev1 snapshot.

## [1.0.2] - 2026-10-30

### Changed

- Group regression tests by behavior and clarify that family parity oracles
  preserve historical benchmark draws. Simulator behavior is unchanged.

## [1.0.1] - 2026-10-29

### Changed

- Documentation now discloses that the code, tests, benchmarks and
  documentation were partially developed with AI assistance under human
  review.
- Streamlined the README, guide and technical report, and clarified the
  distinction between the current API documentation and the archived dev1
  measurements.
- Consolidated duplicate frequency-drift, kinship-complement and LD
  quadratic-form code, removed an unused normal-CDF helper, and reduced
  redundant test configurations. Public APIs and seeded outputs are
  unchanged.

## [1.0.0] - 2026-10-29

First public release, and the first version published anywhere: the
`1.0.0.dev1`–`dev9` development snapshots were private and never
released. Their entries are folded into this release below, newest
first, as dated review groups.

### Changed (2026-10-29 release preparation)

- Add trove classifiers to the package metadata; the report cover now
  names 1.0.0, while its measured evidence keeps its dev1 provenance
  labels. The 1.0.0 sdist and wheel are published on PyPI.
- Package metadata no longer names an author; the MIT copyright notice
  remains the only place one appears.
- The README gains a citation block and a reference list, and the
  technical reference closes with the primary sources for the models
  implemented (Balding–Nichols, Hudson, msprime, HAPNEST, GRM, EMMAX,
  liability conversion, RSS, MiXeR, SBayesS, LDAK, Henderson, Sved,
  Hill–Weir, PLINK).
- The archived HAPNEST preparation record names its reference input by
  its repository-relative path instead of a local checkout path; the
  pinned sha256 and every measurement are unchanged.

### Fixed (2026-10-28 kinship covariance and RNG isolation)

- Keep monomorphic LOCO/window complements exactly zero before scaling;
  normalized kinships reject them rather than amplifying subtraction roundoff.
  Small genuine dosage variation is retained.
- Preserve the Gaussian covariance K in bivariate background draws by removing
  their sample-SD normalization. Seeded bivariate results change; RNG consumption
  and causal selection do not. Historical evidence retains its original revision.
- Preserve the caller's global NumPy RNG when Numba is installed but JIT is
  disabled, while retaining the compiled kernels' direct path.

### Fixed (2026-10-17 numerical and pedigree review)

- Bound Fenwick lineage selection to active slots and keep mutation positions
  inside their half-open edge intervals when floating-point arithmetic rounds
  an upper-tail draw onto the right endpoint.
- Give constant called dosage columns exactly zero GRM weight, including
  fractional values and missing calls; retain arbitrarily small real variation.
- Place pedigree generations by exact relative parent-child offsets, allowing
  unrelated founders to enter later while rejecting incompatible matings.
- Grow split-coalescent segments to the requested `m` common SNPs before
  retaining the block-rounded count. Zero-proportion ancestries cannot be drawn.
- Reject nonfinite numeric chromosome labels, boolean paired-effect `p`, and
  `n_shared` alongside `p`. Invalid HAPNEST output leaves the caller's RNG intact.
- Normalize extreme finite log-normal block weights without squaring overflow;
  ordinary `cv` values retain their previous draws.
- Add focused regressions and complete the guide, technical reference and report
  API coverage. Report measurements retain their original dev1 provenance.

These repairs can change seeded results at the affected boundaries and for
previously misstandardized constant dosage columns. Source-based sibling cache
identities change; archived results and sibling CI pins retain their revisions.

### Added (2026-10-16 family simulation consolidation)

- `simulate_gaussian_individuals`: continuous Gaussian predictors from raw
  or prepared LD, preserving PPB's blockwise RNG protocol and singular support.
- `shake_ld(factors=...)`: reuse supplied covariance factors, including
  rectangular factors and clipped roots of indefinite LD. Existing calls keep
  their draw protocol. This permits consumers to cast one block at a time
  without retaining a genome's reference LD in float64.
- The source hashes used in benchmark provenance change; existing archived
  results retain their original sources and are not regenerated by this change.

### Added (2026-10-10 sibling migration support)

- `simulate_effects(p=...)`: a Bernoulli causal set -- each variant causal
  independently with probability `p`, a scalar or one value per variant
  (annotation-enriched) -- for the `sparse` and `equal` shapes, as
  `simulate_effects_pair` already had. The uniform draw is always taken
  (`p=1` included), so the draw order is that of ldpred3's benchmark
  `make_beta` copies, pinned bit for bit in `tests/test_family_parity.py`
  on float64 and float32 LD whenever a variant is selected. If none is,
  one variant with positive `p` is forced (those copies return zeros); a
  vector without a positive entry is refused. `n_causal` calls draw
  exactly as before.
- `simulate_genome` accepts `seed=0`: its chromosome seeds are
  `seed * n_chromosomes + c` with `c >= 1`, so 0 never reaches the backend.
  The family's `genome(rep)` loops start at rep 0; the bipred parity test
  now covers it. The seed upper bound is checked in Python integers, so a
  fixed-width numpy seed can no longer wrap past it.
- ltpred now uses phensim (its `[sim]` extra): its `simulate_pedigree` and
  Mendelian register draw call `simulate_pedigree` and `mendelian_draw`
  here, byte for byte as before. Frozen digests pin the RNG call sequence
  behind seeded pedigrees and a seeded Mendelian draw, and the Mendelian
  test now checks the exact law (`F F' = A` from unit innovations on an
  inbred pedigree) instead of a Monte Carlo covariance. ltpred keeps its
  own `pedigree_birth_times`, which places generation-skipping matings
  that this one refuses; a parity test pins the two on simulated pedigrees
  where ltpred is installed (the family env; CI skips it).
- `sumstats.py` and `__init__.py` changed, so gwfm's simulation-scope
  fingerprint moves; `pedigree.py` docstrings changed too, which moves
  ldpred3 run_all's phensim source identity. `genotypes.py`,
  `_coalescent.py` and `_numba.py` are byte-unchanged, so bipred's backend
  cache tags hold. No existing draw changes.

### Added (2026-10-08 independent-chromosome genomes and meta sumstats)

- `simulate_genome`: a genome of `n_chromosomes` independently seeded
  coalescent chromosomes, cross-chromosome LD exactly zero by construction.
  Chromosome `c` is seeded `seed * n_chromosomes + c`, so at bipred's
  `_block_genome` constants (`seq_len=0.6e6`, `mut_rate=3e-8`,
  `min_maf=0.02`, one block per chromosome) the draws are bit-identical to
  that benchmark genome -- pinned by a test on both backends. Returns
  `(G, blocks, chromosome)`; the chromosome labels feed `simulate_admixed`,
  `write_plink` and `loco_kinships`.
- `simulate_meta_sumstats`: per-population GWAS draws, each exactly
  `simulate_sumstats` under that population's own LD with independent
  sampling noise, plus the fixed-effect meta-analysis. On the standardized
  oracle scale `se^2 = 1/n`, so inverse-variance, sample-size and
  beta-based weighting coincide; the tests check the `1/sum(n_k)` noise
  moment and stream parity with sequential `simulate_sumstats` calls.
- Both live in `phensim.ancestry`, not `genotypes.py`/`sumstats.py`,
  because bipred and gwfm hash those files into frozen benchmark cache
  tags. `genotypes.py`, `sumstats.py`, `_coalescent.py` and `_numba.py`
  are byte-unchanged, so every existing draw and bipred's backend cache
  tags are untouched; only the lazy dispatch map (`phensim/__init__.py`,
  which gwfm's simulation scope also hashes) gains entries, as with the
  ancestry registration above. Sibling simulators are not migrated (the
  ppb / PLDSC / multipgs / LDpred3-atw two-population simulators keep
  their own draws until a rerun is due).

### Added (2026-10-08 several populations and admixture)

- `phensim.ancestry`, for the multi-population simulators that ppb, PLDSC,
  multipgs, mixmogam and LDpred3-atw each wrote for themselves:
  `drift_frequencies` (Balding–Nichols or normal drift, one F_ST per
  population), `simulate_populations` (exact sizes, per-population AR(1)
  `rho` and block lengths), `simulate_admixed` (pulse tracts along a
  genetic map with per-haplotype local ancestry) and
  `simulate_split_coalescent` (msprime split at a target F_ST, optional
  admixture pulse, local ancestry from a census).
- Tests check the drift variance, the pulse admixture-LD curve and
  junction rate, tract frequencies and LD, and coalescent F_ST and local
  ancestry. `genotypes.py` is unchanged, so no existing draw or sibling
  cache key moves; sibling simulators are not migrated.

### Fixed (2026-10-07 simulation edge cases)

- Automatic causal selection excludes columns without observed variation;
  explicit constant causal columns raise an actionable error. Selection is
  capped at the number of variable columns, with O(m) eligibility workspace.
- Pin the default confounding axis so its largest-magnitude eigenvector
  loading is positive. This removes sign ambiguity in the environmental
  component, without promising cross-LAPACK reproducibility of the background.
- Evaluate inverse-normal survival probabilities directly in the small tail,
  removing cancellation and the 1e-12 cutoff. AR(1) frequencies 0 and 1 use
  infinite thresholds; binary traits use the same stable survival quantile.
- Clarify the GxE zero-causal error and distinguish ancestry cycles from
  pedigrees that cannot satisfy the birth-time model's discrete generations.
- Document supplied kinship scaling, derived-allele coalescent coding, and
  PLINK scoring/recode allele selection; retain those existing conventions.
  An optional PLINK integration regression checks G-allele scores and dosages.

These fixes change seeded draws when causal eligibility, the default
confounding-axis sign, or extreme-tail thresholds change. Record the version
and source revision with new simulations; historical benchmarks retain their
original provenance.

### Added (2026-10-03 matched GWAS simulations)

- HAPNEST-model genotype expansion from phased reference arrays, including
  discrete donor populations, mutation-age filtering and chromosome resets.
  Optional Numba fuses segment generation and copying; `iter_hapnest` streams
  sample batches and `simulate_hapnest` accepts a writable memory map.
  NumPy/Numba and batch/output modes have exact seeded agreement tests.
- Phased output from AR(1) and population generators supplies small reference
  panels without inventing phase from unphased dosages. This remains a
  controlled LD model, not a demographic or empirical human reference.
- Opt-in `genotype_block_size` for trait/background generation preserves
  innovations and GRM covariance while bounding float64 workspace. PLINK
  output now validates and encodes variant tiles rather than a full payload.
- Reproducible time/RSS experiments through 100,000 synthetic samples,
  source snapshots, and a guide separating model support from future ABC,
  admixture and empirical-reference validation.
- Population simulations accept `fst=0` as a control and optional AR(1)
  `block_sizes`/`rho` for LD within populations. Existing positive-Fst,
  independent-marker seeded draws are unchanged.
- Confounded traits accept an explicit environmental exposure and the base
  trait's architecture, causal indices and effect distribution. Explicit
  exposures avoid constructing a dense kinship merely to define an axis.
  Component targets are documented separately from realized variance fractions.

### Fixed (2026-10-03 HAPNEST release review)

- Binary `uint64` reference haplotypes now work in the NumPy HAPNEST backend,
  matching Numba and the existing integer types. Conversion is limited to the
  current copied segment, retaining bounded memory for mapped references.
- Non-native-byte-order references use NumPy under `backend="auto"` without
  a full reference copy. Explicit Numba requests raise an actionable input
  error instead of a compiler typing failure.

### Changed (2026-10-03 ldpred3 clean-up)

- `simulate_ar1_blocks` accepts counted-allele frequencies in `[0, 1]`
  (was `[0, 0.5]`); the threshold model is exact for any frequency, and
  the family's example data and ppb draw them in `(0.1, 0.9)`. Seeded
  draws for previously valid input are unchanged.
- The coalescent output-property tests ldpred3 carried for this kernel
  moved here: segregating sites in physical order, LD decay with
  distance, buffer growth under high recombination, memory proportional
  to the output, and a folded-SFS comparison with msprime on a
  continuous genome (slow leg).

### Fixed (2026-10-03 peak memory)

- One data draw at n = 4,000, m = 50,000 (`simulate_coalescent` with
  the msprime backend, then `simulate_trait`) peaked at an 8.5 GB
  footprint; it now peaks at 2.5 GB. The msprime backend decodes int8
  dosages site by site instead of building tskit's int32 genotype
  matrix over every site. `_called_standardized` works on one float64
  matrix in place instead of four temporaries. Trait simulators keep
  integer genotypes as they are and convert only what they read. All
  draws are bit-identical (`tests/test_memory_lean.py`).

### Added (2026-10-03 shared summary-statistic simulators)

- `simulate_effects_pair` (shared Bernoulli causal set, or exact
  per-trait/shared counts with correlated shared effects, each trait
  pinned to its h2) and `genetic_correlation` (realized rg under the LD).
- `jitter=` and `factors=` on `simulate_sumstats` and
  `simulate_sumstats_pair` (noise from `chol(R + jitter I)` or caller
  factors, which may come from non-PSD thresholded LD), and per-trait
  sample sizes via `n_b=`.
- `shake_ld(shrink=, jitter=)`: panels shrunk toward I, drawn from the
  jittered factor.
- These reproduce the sibling benchmark simulators bit for bit (ldpred3
  `_metrics.sumstats`, `_realistic_ld.panel_genome`; bipred
  `rg_architectures.sim_effects`/`sumstats_pair`/`ref_panel`,
  `mixer_overlap._sim_mixture`), pinned by `tests/test_family_parity.py`,
  so they can migrate without re-freezing results.

### Changed (2026-10-03 shared summary-statistic simulators)

- `shake_ld` panels standardize as the family's benchmarks do,
  `(X - mean) / sd`, and no longer reset the diagonal to exactly 1 (it is
  1 to roundoff). Seeded panels move by about 1e-15; other seeded outputs
  are unchanged.

### Fixed (2026-10-03 follow-up review)

- `simulate_effects(architecture="maf")` scaled standardized effects by
  `[2f(1-f)]^(alpha/2)`, dropping the `+1` of the ldpred3 extraction
  source: `alpha=-1` gave a MAF-0.01 variant about 24x the standardized
  variance of a MAF-0.4 one instead of being flat. It now uses `[2f(1-f)]^((1+alpha)/2)`
  (per-allele variance proportional to `[2f(1-f)]^alpha`, ldpred3's `alpha` and
  SBayesS `S`); seeded `maf` draws change.
- Pedigree ids may be `0`/`"0"` again (as in ltpred, where they came from):
  `np.arange(n)` ids were rejected as missing. Only `None`, `""` and NaN
  ids are refused; a listed `0` resolves as a parent.
- `gwas_scan` tests constancy exactly on each variant's called values.
  Constant fractional dosages with missing calls returned pseudo-random
  finite statistics from cancellation roundoff (|z| up to ~1), and
  constant called phenotypes returned tiny ones; both are now NaN.
- LD validation judges float32 input at float32 precision (symmetry,
  unit diagonal and range at `max(1e-7, 4 eps)`, PSD clipping up to
  `k eps`). Valid float32 LD -- a singular panel, or entries one ulp
  off -- was rejected. float64 behaviour and seeded draws are unchanged.
- The coalescent seed is `None` or an integer in `[1, 2**31)` on both
  backends. The built-in kernel masked seeds to 31 bits, so `s` and
  `s + 2**31` silently gave identical replicates, while msprime rejected
  0 and seeds of `2**32` or more.

### Fixed (2026-10-03 adversarial review)

- Isolate the built-in coalescent's pure-Python fallback from the caller's
  global NumPy RNG state (saved and restored around every kernel call,
  including on errors; seeded output is unchanged), and clamp each
  recombination breakpoint to the representable interior of the lineage
  span so an endpoint draw can no longer walk off the segment list and
  index the segment arrays at -1.
- Request a continuous genome (`discrete_genome=False`) on the msprime
  backend for both ancestry and mutations, matching the built-in backend;
  seeded msprime outputs change.
- Warn once per call when pedigree parent columns reference unlisted ids
  (treated as unknown founders) in `kinship_from_pedigree`,
  `mendelian_draw` and `pedigree_birth_times`; require `mendelian_draw`
  innovations to be a finite length-`n` vector; validate
  `simulate_pedigree`'s `n_founder_pairs`, `gens` and `remarry`.
- `write_plink` validates the whole genotype matrix and all metadata --
  unique nonempty whitespace/control-free string sample ids, nonnegative
  integer chromosome codes or the X/Y/XY/MT labels, and nonnegative
  integral positions -- before opening any output file.
- Validate genotype matrices and EMMAX scaling in `phensim.kinship`
  (square finite `K`, positive post-offset mean diagonal), require at
  least two chromosomes for LOCO kinships, and correct the `ibs_kinship`
  docstring: the unrelated baseline depends on the genotype/allele-
  frequency spectrum; identical complete calls give 1 before scaling.
- Validate simulator arguments across `phensim.genotypes`: positive
  integer `n`/`m`/`n_pops`/`block_size`, `maf` in `[0, 0.5]`, `rho` in
  `[-1, 1]`, finite nonnegative coalescent rates, positive finite `Ne`,
  `min_maf` in `[0, 0.5)`, and `seq_len >= 1`. `simulate_coalescent`
  rejects `mut_rate=0` and `block_size > m` up front.
- `ascertain_case_control` requires a trait dict with both
  `case_control` and `liability`, an exact binary (0/1) case vector, a
  matching finite liability vector, and nonnegative integer counts; no
  rows are silently excluded or coerced.
- `write_plink` keeps the genotype matrix and positions in their
  original dtypes through validation: integer positions above `2**53`
  are preserved exactly instead of being rounded by a float64
  roundtrip, and integer positions that do not fit int64 are rejected.
- `iter_loco_kinships` forms each chromosome's Gram once (not twice)
  and rejects non-finite chromosome labels instead of silently dropping
  NaN-labelled variants from every leave-out set.
- `simulate_ar1_blocks` rejects block lengths, or a total length, that
  overflow the addressable size rather than wrapping to a negative
  allocation.
- `simulate_trait` raises a clear `ValueError` when a positive-QTL
  architecture is given zero causal variants (`n_causal=0` or an empty
  `causal`); zero remains valid there for infinitesimal and `h2=0`
  targets. `simulate_correlated_traits` always draws unit-variance QTL
  components, so `n_causal=0` raises unconditionally there.

### Added (2026-10-03 adversarial review)

- `simulate_ar1_blocks(method="scan")`: an opt-in O(nk) AR(1) forward
  recursion sampling the unjittered AR(1) covariance -- identical to the
  default's latent-Gaussian distribution up to its 1e-8 diagonal
  jitter -- with the same RNG call order but no per-block Cholesky
  factorization; deterministic at `rho = +/-1`. The default
  `method="cholesky"` is bit-identical.
- `phensim.kinship.iter_loco_kinships`: a lazy `(chrom, K_loco)`
  generator; `loco_kinships` is a dict over it and no longer retains one
  Gram matrix per chromosome.
- Matrix-free genetic backgrounds: `simulate_trait` (and the
  binary/GxE wrappers delegating to it) and `simulate_correlated_traits`
  draw `u ~ N(0, sigma2 K)` from `m + 1` innovations through an exact
  factor of the scaled GRM when `K` is omitted -- no `n x n` matrix or
  eigendecomposition. A supplied `K` keeps the eigendecomposition draw,
  and `simulate_confounded_trait` now computes that eigendecomposition
  once and shares it between the structure axis and the background.
- `prepare_blocks(blocks)`: validates and factors LD blocks once into
  a read-only snapshot; all four block consumers (`simulate_effects`,
  `simulate_sumstats`, `simulate_sumstats_pair`, `shake_ld`) accept it
  and skip re-validation and re-factorization. Raw `(R, ix)` lists keep
  working on every call.
- `shake_ld(chunk_size=...)`: opt-in accumulation of the Wishart
  reference panel in bounded row chunks (a centered one-pass moment
  update, `O(chunk * k + k^2)` storage). `None` or
  `chunk_size >= n_ref` is the bit-identical full-panel path; chunked
  draws consume the same RNG stream and can differ at roundoff.

### Changed (2026-10-03 adversarial review)

- `write_plink` encodes the BED payload with a vectorized 2-bit packing;
  output bytes are unchanged.
- `gwas_scan` computes p-values through a JIT-accelerated
  `_normal_pvalues` loop, bit-identical to the `math.erfc` comprehension
  it replaces (pure-Python fallback preserved).
- Seeded outputs change for phenotype draws that omit `K`:
  `simulate_trait`, `simulate_binary_trait`, `simulate_gxe_trait` and
  `simulate_correlated_traits` use the new matrix-free innovation
  layout. Supplied-`K` and `simulate_confounded_trait` seeded streams
  are preserved bit for bit. The default `simulate_ar1_blocks` stream
  and ordinary built-in-coalescent seeded draws are unchanged; the
  msprime continuous-genome change and the recombination endpoint clamp
  above are the documented exceptions.
- Provenance note for callers and sibling suites: callers passing their
  own `K` to the phenotype API see no drift; the sibling benchmark
  genotype/coalescent shims (ldpred3, gwfm, g2gfun, bipred, multipgs)
  re-export phensim genotypes, so only their *msprime-backend* seeded
  draws differ from earlier versions (continuous genome). Record the
  phensim version and source revision with benchmark results; historical
  seeded outputs are not evidence for the current simulator.

### Fixed (2026-10-02 adversarial review)

- Repair the built-in coalescent's right-lineage tail after recombination.
  Seeded recombining simulations change; historical benchmark outputs need
  their original version/source provenance and cannot be relabelled as current.
- Encode PLINK heterozygous, homozygous and missing calls correctly; reject
  fractional calls and mismatched metadata before opening output files.
- Correlate both genetic components in bivariate traits, and allocate GxE
  residual variance as `1-h2` with an independent RNG stream continuation.
- Return scaled QTL effects and inspectable liability components, including
  the scaling applied by confounded and GxE wrappers.
- Use per-variant complete-case OLS in `gwas_scan`; preserve infinite statistics
  for perfect association and mark untestable variants as NaN. P-values retain
  the documented large-sample normal approximation.
- Compute window-complement kinships from the full genotype cross-product;
  overlapping/gapped windows are correct and window matrices are streamed.
- Require exact LD index coverage and finite symmetric correlation blocks.
  Use a singular PSD eigenfactor without diagonal jitter, and reject materially
  indefinite LD. Validation follows LDpred3's bounded-memory conventions.
- Rename paired-GWAS noise control to `noise_correlation`; the old `overlap`
  keyword warns that it denotes noise correlation, not participant overlap.
- Preserve the final partial haplotype block, reject impossible block counts,
  and reject self-parent/co-parent generation cycles in birth-time assignment.
- Keep core tests active without msprime; add independent regression oracles,
  coalescent event invariants, selected msprime LD comparisons, and a NumPy-only
  Python/NumPy-floor CI job.

### Added (2026-10-02 cross-repo extraction)

- `phensim.genotypes.simulate_ar1_blocks` + `realistic_block_sizes`:
  the AR(1) latent-Gaussian block-LD simulator replicated across the
  ldpred3 / gwfm / g2gfun / ppb / PLDSC / aadgen suites, with its RNG
  call order preserved so ldpred3-lineage seeds reproduce bit for bit.
- `simulate_population_structure(model="balding-nichols")`: the exact
  BN drift distribution (previously the normal approximation only).
- `phensim.sumstats`: `simulate_effects` (sparse/polygenic/maf/equal
  architectures pinned to `beta'R beta = h2`), `simulate_sumstats`
  (the `R beta + N(0, R/n)` RSS oracle, scalar or per-variant N),
  `simulate_sumstats_pair` (sample-overlap-correlated noise),
  `gwas_scan` (marginal GWAS from genotypes) and `shake_ld` (Wishart
  reference-panel LD noise) — consolidated from ten-plus per-repo
  reimplementations.
- `phensim.phenotypes.ascertain_case_control` (exact-count case/control
  sampling) plus `n_eff_case_control` / `h2_liability` (Lee 2011),
  extracted from ldpred3.
- `phensim.pedigree`: `simulate_pedigree` (O(n) parent lookup; the
  ltpred original rescanned the id list per mating), 
  `pedigree_birth_times`, `kinship_from_pedigree` (dense A with
  inbreeding) and `mendelian_draw` (O(n)-storage draw with covariance
  A), extracted from ltpred.
- `phensim.kinship`: `ibs_kinship`, exact `loco_kinships` (additive
  subtraction), `windowed_kinships`, extracted from mixmogam.
- Floors relaxed to `python>=3.9` / `numpy>=1.20` so the extracted
  benchmark-suite code keeps running on ldpred3's floor CI leg, where it
  has always run as `benchmarks/_coalescent.py` + `simulate.py`.

### Changed

- Complete revision of the 2019 snippet repo (preserved under the
  `v0.1-legacy` tag) into an installable package.
- Genotype simulators: independent (fixed/SFS-shaped frequencies),
  population-structure (fst-diverged frequencies), haplotype-block
  founder copying, and a coalescent family with two backends (msprime;
  built-in Numba coalescent-with-recombination extracted from the
  ldpred3 benchmark suite, with a pure-Python fallback).
- Phenotype simulators: model-consistent quantitative traits (mixed /
  infinitesimal / QTL architectures through the GRM eigendecomposition),
  liability-threshold binary traits, structure-confounded traits, GxE
  interaction traits, and bivariate traits with target genetic
  correlation.
- `grm` kinship (Yang-2010 called-only standardization) and a PLINK 1
  binary writer.
- Test suite covering every simulator contract across backends; the old
  snippets had none.

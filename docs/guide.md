# phensim guide

phensim simulates genotypes with linkage disequilibrium (LD), phenotypes
with a known genetic architecture, GWAS summary statistics, pedigrees,
kinship matrices and PLINK files. Each simulator returns the values it drew
the data from, so a method can be scored against the truth. This guide
helps choose a model for each task and shows how to call it; the equations
behind each model are in [technical.md](technical.md), and the measured
validation is in the [technical report](../report/phensim_report.pdf).

Use the [source installation](../README.md#install) for this guide.
The examples use version 1.2.0. PyPI 1.0.1 predates the fix that separates
the default streams for effects and GWAS noise.

```sh
pip install -e ".[fast,msprime]"  # from this checkout's root
```

Each example below runs on its own after `import numpy as np` and
`import phensim`. Parts of the code, tests and
documentation were developed with AI assistance under human review; see the
README's *AI-assisted development* note.

## What it simulates

Table 1. Simulation tasks, public entrypoints and returned truth.

| Task | Functions | Ground truth returned |
|---|---|---|
| Genotypes without LD | `simulate_independent`, `simulate_population_structure` | population labels (structure) |
| Genotypes with block LD | `simulate_ar1_blocks`, `simulate_haplotype_blocks`, `realistic_block_sizes` | dosages and block indices, dosages alone, and block lengths, respectively |
| Genotypes from the coalescent | `simulate_coalescent`, `simulate_by_mutation_rate` | contiguous LD blocks; columns in physical order |
| Several populations, admixture | `drift_frequencies`, `simulate_populations`, `simulate_admixed`, `simulate_split_coalescent` | per-population frequencies; labels; local ancestry |
| Independent chromosomes | `simulate_genome` | chromosome labels; exact zero-LD chromosome blocks |
| Reference-based cohorts | `simulate_hapnest`, `iter_hapnest` | age-filtered copying from phased references, in sample batches |
| Continuous Gaussian predictors | `simulate_gaussian_individuals` | population covariance R, without sample rescaling |
| Quantitative traits | `simulate_trait` | `u`, `q`, `e`, `liability`, `causal`, `effects` |
| Case/control traits | `simulate_binary_trait`, `ascertain_case_control` | liability and case status; sampled indices |
| Confounding, GxE, two traits | `simulate_confounded_trait`, `simulate_gxe_trait`, `simulate_correlated_traits` | structure axis; interaction terms; `g_a`, `g_b` |
| GWAS summary statistics | `simulate_effects`, `simulate_effects_pair`, `simulate_sumstats`, `simulate_sumstats_pair`, `gwas_scan` | effects with `beta' R beta = h2`; realized `genetic_correlation` |
| Annotated or mixture effects | `simulate_mixture_effects` | `(beta, component)` |
| Compact low-rank LD | `simulate_lowrank_ld`, `simulate_lowrank_sumstats` | int8 factors; `R beta + N(0, R/n)` without forming `R` |
| Reference-panel LD | `shake_ld`, `prepare_blocks` | finite-panel noisy LD; validated, factored LD |
| Families | `simulate_pedigree`, `pedigree_birth_times`, `kinship_from_pedigree`, `mendelian_draw` | relationship matrix A; genetic values ~ N(0, A) |
| Kinship | `grm`, `ibs_kinship`, `loco_kinships`, `iter_loco_kinships`, `windowed_kinships` | — |
| Scale conversions | `h2_liability`, `n_eff_case_control` | — |
| Output | `write_plink` | `.bed/.bim/.fam` |

Discrete genotype simulators return sample-major `int8` dosages in {0, 1, 2},
or phased alleles when requested. The dosage counts the allele that
`write_plink` labels allele 2. Gaussian predictors are continuous float64 values.

## Choosing a genotype model

Table 2. Genotype models and their intended uses.

| Model | Use it when | Cost |
|---|---|---|
| `simulate_independent` | GWAS nulls and unit tests without LD | instant |
| `simulate_population_structure` | Stratification experiments with K populations drifted by `fst` | instant |
| `simulate_ar1_blocks` | Geometric latent correlation and fixed block boundaries | per block of width $k$: $O(k^3+nk^2)$ by default, $O(nk)$ with `method="scan"` |
| `simulate_haplotype_blocks` | Inexpensive haplotype sharing within blocks | one pass |
| `simulate_coalescent` | Recombination-driven LD and a coalescent allele-frequency spectrum at a target SNP count | seconds |
| `simulate_by_mutation_rate` | Scaling studies with a seed-fixed genealogy and mutation-rate-controlled SNP density | seconds |
| `simulate_hapnest` / `iter_hapnest` | Cohorts defined by a phased reference panel and mutation ages | $O(nm)$ copying and output, plus reference validation and a map search per segment |

```python
import numpy as np
import phensim

G, blocks = phensim.simulate_ar1_blocks(2000, [200] * 50, maf=0.3, rho=0.9, seed=1)
G, blocks = phensim.simulate_coalescent(2000, 10_000, 200, seed=1)        # built-in engine
G = phensim.simulate_by_mutation_rate(2000, 1e6, mut_rate=2e-8, seed=7,   # fixed 1 Mb segment
                                      backend="msprime")
```

Right-skewed block geometry is available through `realistic_block_sizes(m, n_blocks)`.
The coalescent has two backends: `"numba"` (built-in, also runs as pure
Python) and `"msprime"`. `"auto"` prefers Numba when it is installed. The
two backends draw from the same model but not the same events, so record
which one you used.

Which model to use depends on what the method under test assumes about LD.
AR(1) and haplotype blocks are cheap, and their block boundaries are known
exactly, which makes them a good choice for unit tests and for methods that
take LD blocks as given. On the other hand, their LD stops at the block
edges. Within an AR(1) block the latent correlation decays geometrically
with marker-index distance. Hard-call correlations also depend on allele
frequencies. A haplotype block
copies whole founder haplotypes, so all its pairs of sites are alike in
expectation and its LD does not decay with distance inside the block. The
founder simulator's blocks follow `block_size`, with a shorter final block
when needed. A method that is
sensitive to how LD decays with distance, such as one that chooses an LD
window, can therefore look better on block LD than on real data. In
practice, we recommend developing against AR(1) blocks and then checking
the conclusions on the coalescent, whose LD comes from recombination and
decays with physical distance.

## Reference-based cohorts and Gaussian predictors

`simulate_hapnest(reference, n, genetic_map, mutation_age)` copies from binary
phased references of shape `(reference_individuals, 2, variants)`. The map is in
cM and ages in generations. Use `out=` with a writable int8 memmap or consume
`iter_hapnest` batches to bound memory. Population labels restrict donor groups;
they describe discrete populations. See [hapnest.md](hapnest.md) for the copying
model, its limits and a complete example.

For experiments specified directly by LD, use
`simulate_gaussian_individuals(blocks, n, seed=1)`. It returns float64
`(n, m)` predictors with population covariance `R`, including singular LD.
Rows are independent; finite samples fluctuate around `R` without empirical
standardization. Raw and prepared blocks are accepted. These continuous
predictors cannot be written as PLINK hard calls.

## Several populations and admixture

For AR(1)-based populations, draw the frequencies once and reuse them for
reference panels, GWAS samples and admixed targets. Each population can have
its own `rho` and, in `simulate_populations`, its own block lengths:

```python
freqs = phensim.drift_frequencies(4000, 2, fst=[0.05, 0.15], seed=1)    # (2, m)
G, pop = phensim.simulate_populations([3000, 3000], freqs, [50] * 80,
                                      rho=[0.9, 0.5], seed=2)
alpha = np.random.default_rng(3).uniform(0.05, 0.95, 800)
G_adm, local = phensim.simulate_admixed(800, freqs, [50] * 80,
                                        np.c_[alpha, 1 - alpha],
                                        generations=8, cm=0.01, rho=[0.9, 0.5], seed=4)
```

`local` is `(n, 2, m)`, the ancestry of each haplotype at each variant.
With `phased=True`, let `H` be the returned phased alleles and let
`beta[k, j]` be the per-allele effect in ancestry `k` at variant `j`.
`(H * beta[local, np.arange(H.shape[-1])]).sum(axis=(1, 2))` gives one
genetic score per individual. Tract
length is set by `generations` and the map: junctions occur at rate
`generations` per Morgan, so pass a realistic `cm` map (or spacing) and
`chromosome` labels.

For LD that comes from a genealogy, `simulate_split_coalescent` splits K
populations at the time whose expected Hudson F_ST over all segregating
sites is the requested value (the returned SNPs, ascertained on pooled MAF,
read slightly higher) and can add an admixed population. It needs msprime; for any other demography, use
msprime directly.

```python
out = phensim.simulate_split_coalescent([2000, 2000], 10_000, 200, fst=0.12,
                                        admixed=1000, proportions=[0.8, 0.2],
                                        generations=10, seed=5)
out["G"], out["population"], out["local_ancestry"]   # admixed rows come last
```

## A genome of independent chromosomes

`simulate_genome` concatenates independently seeded coalescent chromosomes.
Population LD across chromosomes is therefore zero, although finite-sample
correlations remain, and each chromosome keeps its assigned share of `m`:

```python
G, blocks, chrom = phensim.simulate_genome(4000, 22_000, 22, seed=1)
# one 1000-SNP block per chromosome: the partition for block consumers
```

Chromosome `c` (counting from 1) is drawn with seed
`seed * n_chromosomes + c`, so `seed=0` is valid. The family's
`genome(rep)` benchmarks use that scheme. For bit parity, set
`min_maf=0.02, seq_len=0.6e6, mut_rate=3e-8, seed=rep` and use the matching
backend and draw protocol. With `seq_len=None`, the initial segment length
uses each chromosome's SNP target. Pass `chrom` as `chromosome=` to
`simulate_admixed` or `write_plink`, and as `chromosomes=` to `loco_kinships`.

## Meta-analysis summary statistics

`simulate_meta_sumstats` draws each population's GWAS under its own LD and
adds the fixed-effect meta-analysis. Sampling noise is independent across
populations. With default factors and zero jitter, the standardized oracle
has `se^2 = 1/n` and the inverse-variance weights are `n_k / sum(n)`.
A common jitter leaves those weights unchanged and scales the variances.
Supplied factors set variances through their squared row norms. A population
with supplied factors requires zero jitter.

```python
# two reference panels with different LD, and each ancestry's sample LD
freqs = phensim.drift_frequencies(2000, 2, fst=[0.05, 0.15], seed=1)
G, pop = phensim.simulate_populations([3000, 3000], freqs, [50] * 40,
                                      rho=[0.9, 0.5], seed=2)
blocks = [np.arange(s, s + 50) for s in range(0, 2000, 50)]
ld_pops = [[(np.corrcoef(G[pop == k][:, ix], rowvar=False), ix) for ix in blocks]
           for k in (0, 1)]

beta = phensim.simulate_effects(ld_pops[0], h2=0.2, n_causal=40, seed=3)
meta = phensim.simulate_meta_sumstats([beta, beta], ld_pops,
                                      n=[250_000, 80_000], seed=4)
meta["bhat"]    # (2, m) per-population marginal effects
meta["meta"]    # (m,) inverse-variance weighted combination
meta["weights"] # (2, m)
```

`ld_pops[k]` is ancestry k's LD, as one `(R, ix)` block list. The effects
come from the caller. Here both ancestries share one effect vector; for
ancestry-specific effects, pass correlated vectors instead, for example a
pair from `simulate_effects_pair`.

## Phenotypes

```python
G, blocks = phensim.simulate_coalescent(2000, 10_000, 200, seed=1)

tr = phensim.simulate_trait(G, h2=0.5, n_causal=20, architecture="mixed", seed=2)
tr["y"]          # standardized phenotype
tr["liability"]  # u + q + e on the raw scale
tr["u"], tr["q"] # infinitesimal background ~ N(0, h2/2 K) and QTL component
tr["causal"], tr["effects"]   # effects act on standardized causal columns

cc = phensim.simulate_binary_trait(G, prevalence=0.05, h2=0.5, seed=3)
study = phensim.ascertain_case_control(cc, n_cases=50, n_controls=200, seed=4)
pair = phensim.simulate_correlated_traits(G, h2_a=0.4, h2_b=0.6, rg=0.5, seed=5)
```

The architectures are:
- `mixed`: half of h2 from the kinship background, half from `n_causal` QTLs;
- `infinitesimal`: all of h2 from the background;
- `qtl`: all of h2 from the QTLs.

The background is drawn from the same scaled GRM a mixed model would fit.
Without a supplied `K` this needs no `n x n` matrix (see technical.md). A
supplied `K` should be positive semidefinite, such as `grm(G)` or a pedigree
`A`; negative eigenvalues beyond roundoff are set to zero with a warning. The
scaled `ibs_kinship` is indefinite, so it is not suitable here.
`simulate_gxe_trait` adds genotype-by-environment variance. Liability-scale
conversions follow Lee et al. (2011). `h2_liability` warns unless you pass the
study case fraction.

`simulate_confounded_trait` adds a non-genetic axis that tracks population
structure. To study stratification, we recommend drawing structured
genotypes with LD and passing the population labels as the exposure, with
`fst=0` as the control:

```python
G, labels = phensim.simulate_population_structure(
    3000, 2000, fst=0.1, model="balding-nichols", block_sizes=[50] * 40,
    rho=0.8, seed=1)
tr = phensim.simulate_confounded_trait(G, confounding_strength=0.2, h2=0.3,
                                       environment=labels, seed=2)
```

Block lengths must sum to `m`. Without `environment`, the leading
eigenvector of the kinship supplies the axis. Note that
`confounding_strength` sets a component target, not the realized share of
phenotypic variance: the exposure and the genetic values can covary, which
is exactly what makes structure a confounder.

## GWAS summary statistics under LD

LD is a list of `(R, indices)` blocks that tile `0..m-1`. Each `R` must be a
dense correlation matrix. Effects are on the standardized-genotype scale.
Here we take the LD from a simulated sample; any reference LD in the same
form works.

```python
G, blocks = phensim.simulate_coalescent(2000, 10_000, 200, seed=1)
blocks_R = [(np.corrcoef(G[:, ix], rowvar=False), ix) for ix in blocks]

ld = phensim.prepare_blocks(blocks_R)            # validate and factor once
beta = phensim.simulate_effects(ld, h2=0.3, n_causal=50, seed=1)
beta = phensim.simulate_effects(ld, h2=0.3, p=0.01, seed=1)    # each variant causal w.p. p
bhat = phensim.simulate_sumstats(beta, ld, n=50_000, seed=2)   # R beta + N(0, R/n)

# One advancing Generator also gives effects and noise separate draws:
# rng = np.random.default_rng(1)
# beta = phensim.simulate_effects(ld, h2=0.3, n_causal=50, seed=rng)
# bhat = phensim.simulate_sumstats(beta, ld, n=50_000, seed=rng)

# two traits: shared causal variants with correlated effects, each at its own h2
b1, b2 = phensim.simulate_effects_pair(ld, 0.3, 0.5, rho=0.6, p=0.05, seed=3)
b1, b2 = phensim.simulate_effects_pair(ld, rho=0.8, n_causal=(400, 200), n_shared=100, seed=3)
phensim.genetic_correlation(b1, b2, ld)          # realized rg under the LD
bh1, bh2 = phensim.simulate_sumstats_pair(b1, b2, ld, 40_000, noise_correlation=0.1,
                                          n_b=25_000, seed=4)

ref = phensim.shake_ld(ld, n_ref=500, shrink=0.05, seed=5)     # finite reference panel
```

Across populations rather than traits, `simulate_meta_sumstats` (previous
section) draws each ancestry's GWAS under its own LD and meta-analyses them.
Two options control the noise factor when the default is not appropriate:
- `jitter=1e-4` uses the Cholesky factor of `R + 1e-4 I`.
- `factors=[...]` supplies one factor per block, for example a clipped
  eigen-root of thresholded LD that is not positive semidefinite.

With these options and the matching input LD and seed, phensim reproduces
the historical family draws tested in `tests/test_family_parity.py`.

`simulate_effects(architecture="maf")` uses ldpred3's `alpha`: the per-allele
effect variance is proportional to `[2f(1-f)]^alpha`, so `alpha = -1` is flat
on the standardized scale.

`gwas_scan(G, y)` runs a marginal GWAS on individual-level data. It handles
missing calls per variant and returns NaN for untestable variants.

`simulate_mixture_effects` draws effects from a variance mixture in which each
variant has its own component probabilities, so an annotation can make some
variants more likely to be causal. Low-rank LD keeps large panels small: a
million variants at rank 8 take 12 MB.

```python
x = np.random.default_rng(1).standard_normal(100_000)          # an annotation
causal = 1 / (1 + np.exp(4 - 1.5 * x))
beta, component = phensim.simulate_mixture_effects(
    np.column_stack((1 - causal, causal)), variances=[0, 0.004], seed=2)
lowrank = phensim.simulate_lowrank_ld(100_000, block_size=500, rank=16, seed=3)
bhat = phensim.simulate_lowrank_sumstats(beta, lowrank, n=50_000, seed=4)
```

The two routes differ in what they assume. `simulate_sumstats` treats `R`
as the LD of the GWAS cohort itself, so a method that is given the same `R`
sees no mismatch between its LD and the data. That is the right baseline,
but it is optimistic: in practice the LD comes from a smaller reference
panel. To include that mismatch, give the method `shake_ld` output, or LD
from a separately simulated panel, while drawing the summary statistics
under the population `R`.

## Families and kinship

```python
ids, father, mother = phensim.simulate_pedigree(n_founder_pairs=150, gens=3, seed=1)  # gens is a maximum
A = phensim.kinship_from_pedigree(ids, father, mother)     # 2 x kinship, with inbreeding
a, diagA = phensim.mendelian_draw(ids, father, mother, seed=2)   # a ~ N(0, A), O(n) storage
years = phensim.pedigree_birth_times(ids, father, mother)

G, blocks, chrom = phensim.simulate_genome(1000, 5000, 5, seed=1)
K = phensim.grm(G)                                          # Yang-2010, mean diagonal 1
loco = phensim.loco_kinships(G, chrom)                      # {chromosome: matrix}, exact
```

Pedigree ids may be any hashable values, including `0`. A parent of `None`,
`""`, NaN, or an unlisted `0` means "unknown". Any other unlisted parent is
also treated as unknown, with a warning.

## Writing PLINK files

```python
G, blocks, chrom = phensim.simulate_genome(1000, 5000, 5, seed=1)
pos = np.concatenate([np.arange(1, (chrom == c).sum() + 1) * 1000 for c in np.unique(chrom)])
phensim.write_plink(G, "cohort", chromosome=chrom, position=pos,
                    sample_ids=[f"id{i}" for i in range(len(G))])   # cohort.bed/.bim/.fam
```

Negative values and NaN are written as missing. Fractional dosages are
rejected, because PLINK 1 stores hard calls. Variant IDs are
`sim_<chr>_<pos>`, with `_2`, `_3`, ... added to repeated positions so every ID
is unique. The FAM file uses family ID 0, unknown sex (0) and missing
phenotype (-9). Use a nonzero sample ID and a position from 0 (unknown)
through 2,147,483,646. Wait for `write_plink` to return before opening any
of the three files. The [writer stages the set](technical.md#plink-output)
and replaces the BED last.

The BIM alleles are `A G`, and phensim's dosage counts `G`. PLINK, however,
may choose a different counted allele when it loads the data. To score with
simulated effects in PLINK 1.9 `--score`, name `G` as the scored allele; to
get the same dosages back from `--recode A`, pass a variant-ID/`G` file to
`--recode-allele` (see [technical.md](technical.md#plink-output)).

Trait `effects` multiply standardized genotypes, not dosages. To reproduce
the simulated score `q` in PLINK, divide each effect by its dosage SD in the
training genotypes (`G[:, causal].std(0)`), add the `sum` modifier (PLINK
1.9 otherwise averages over alleles) and center the resulting `SCORESUM`.
For complete genotypes this recovers `q` to rounding; scoring the effects
as returned does not.

### Scanning an ascertained cohort

Select genotype rows with the sampled indices so that the binary phenotype
and genotype rows stay in the same order. `gwas_scan` fits marginal
standardized OLS for the sampled 0/1 phenotype. For PLINK 1.9's allelic
test, write a separate phenotype file with controls coded 1 and cases 2.

```python
G, blocks = phensim.simulate_coalescent(1000, 200, 200, seed=1)
cc = phensim.simulate_binary_trait(G, prevalence=0.10, h2=0.5, seed=2)
study = phensim.ascertain_case_control(cc, n_cases=50, n_controls=200, seed=3)
G_study = G[study["index"]]
y_study = study["case_control"]
scan = phensim.gwas_scan(G_study, y_study)

iids = [f"id{i}" for i in study["index"]]
phensim.write_plink(G_study, "study", sample_ids=iids)
with open("study.pheno", "w") as out:
    for iid, case in zip(iids, y_study):
        out.write(f"0 {iid} {int(case) + 1}\n")
```

```sh
plink --bfile study --pheno study.pheno --allow-no-sex --assoc --out study
```

With the FAM's unknown-sex code, `--allow-no-sex` keeps the supplied
phenotypes in the analysis. PLINK writes `study.assoc`.

## Reproducibility

- The summary-statistic functions accept integers, NumPy Generators,
  `SeedSequence` objects and `None`. Omit `seed` for a reproducible stream
  keyed to the function, or pass `None` for fresh entropy. In composed
  simulations, use one advancing Generator, distinct integers, or distinct
  children from `np.random.SeedSequence(1).spawn(2)`. Reusing the same
  integer or SeedSequence restarts its stream.
- The independent, structured, AR(1), founder, block-size, drift,
  discrete-population, admixed and HAPNEST simulators also use
  function-specific streams when you omit the seed. For these nine
  functions, pass `seed=0` to replay the previous defaults. Pedigree calls
  use fresh entropy by default.
- `simulate_by_mutation_rate` accepts an integer in `[1, 2**31)`.
  `simulate_genome` accepts a nonnegative integer satisfying
  `(seed + 1) * n_chromosomes <= 2**31 - 1`. Both accept `None` for fresh
  entropy. `simulate_coalescent` and `simulate_split_coalescent` draw
  replicate seeds from NumPy and also accept a Generator or SeedSequence.
- Seeded outputs can change between versions; `CHANGELOG.md` lists every
  change. Record `phensim.__version__` and the git revision with your results.
- Sibling caches also record source revisions. bipred hashes
  `_coalescent.py`, `genotypes.py` and `_numba.py`; gwfm additionally hashes
  `__init__.py`, `sumstats.py` and `_common.py`; ldpred3's run archives hash
  every module. Check these consumers before moving code between modules or
  changing a draw order.

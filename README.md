# phensim

We built phensim to test statistical-genetics methods against a known
truth. It simulates genotypes with linkage disequilibrium (LD), phenotypes
with a chosen genetic architecture, GWAS summary statistics, pedigrees and
kinship matrices, and every simulator returns what it drew the data from:
the causal variants and their effects, the genetic values, population labels
or local ancestry. A method can then be scored against those values rather
than against another method. The core package needs only NumPy. The LDpred3
family of packages (ldpred3, bipred, ldpred3-gwfm, g2gfun and multipgs) draws
its benchmark data from phensim.

## Install

Install from the checkout whose examples you are reading. The
[1.0.1 release](https://pypi.org/project/phensim/1.0.1/) can reuse the
simulated effects’ random draws for GWAS noise when both seeds are omitted.
[Commit 6519fefb](https://github.com/bvilhjal/phensim/commit/6519fefb3a1cd0b95e7018789b3863d79dab3af3)
separated those streams. Version 1.1.0 also assigns distinct default streams
to nine genotype and ancestry functions. Pass `seed=0` to those functions
to replay their old defaults. For independent replicates, pass an advancing
NumPy Generator. See the [seed conventions](docs/guide.md#reproducibility).

```sh
# From the root of this checkout
python -m pip install -e ".[fast,msprime,test,lint]"
```

The `fast` extra adds Numba, which compiles the built-in coalescent, the
HAPNEST copier and the GWAS p values. The `msprime` extra adds msprime as a second coalescent
backend; `simulate_split_coalescent` requires it. Without either extra,
everything else still runs, and the built-in coalescent runs as pure Python.
phensim needs Python 3.9 or later and NumPy 1.20 or later.

## A first simulation

```python
import numpy as np
import phensim

# 2,000 people, 10,000 common SNPs with coalescent LD, in 200-SNP blocks
G, blocks = phensim.simulate_coalescent(2000, 10_000, 200, seed=1)

# a trait with h2 = 0.5: half from a polygenic background, half from 20 QTLs
trait = phensim.simulate_trait(G, h2=0.5, n_causal=20, seed=2)
gwas = phensim.gwas_scan(G, trait["y"])
gwas["p"][trait["causal"]]              # p values at the true QTLs

# summary statistics for a GWAS of 100,000 people, drawn under the sample LD
ld = phensim.prepare_blocks([(np.corrcoef(G[:, ix], rowvar=False), ix) for ix in blocks])
beta = phensim.simulate_effects(ld, h2=0.3, n_causal=100, seed=3)
bhat = phensim.simulate_sumstats(beta, ld, n=100_000, seed=4)
```

The first call can spend time compiling Numba kernels. The example shows
the two routes to GWAS results.
The first is an individual-level study: a trait is simulated on the
genotypes, and `gwas_scan` runs the marginal regressions. The second skips
the individuals altogether. `simulate_sumstats` draws the marginal effects
from their sampling distribution, `bhat ~ N(R beta, R/n)` (Zhu and Stephens
2017), so its cost does not depend on the GWAS sample size. We recommend
the summary-level route when the method under test only sees summary
statistics, and the individual-level route when it also needs genotypes, or
when the finite-sample LD of the GWAS cohort matters.

## What it simulates

Table 1. Modules and their main functions.

| Module | What it simulates | Main functions |
|---|---|---|
| `phensim.genotypes` | independent SNPs, population structure, AR(1) LD blocks, founder-haplotype blocks, the coalescent with recombination | `simulate_independent`, `simulate_population_structure`, `simulate_ar1_blocks`, `simulate_haplotype_blocks`, `simulate_coalescent`, `simulate_by_mutation_rate` |
| `phensim.hapnest` | large cohorts copied from a phased reference panel (the HAPNEST model) | `simulate_hapnest`, `iter_hapnest` |
| `phensim.ancestry` | several populations, admixture with local ancestry, a genome of independent chromosomes, multi-ancestry meta-analysis | `drift_frequencies`, `simulate_populations`, `simulate_admixed`, `simulate_split_coalescent`, `simulate_genome`, `simulate_meta_sumstats` |
| `phensim.phenotypes` | quantitative and case/control traits, confounding, gene–environment interaction, two correlated traits, case/control sampling | `simulate_trait`, `simulate_binary_trait`, `simulate_confounded_trait`, `simulate_gxe_trait`, `simulate_correlated_traits`, `ascertain_case_control`, `h2_liability` |
| `phensim.sumstats` | effects and GWAS summary statistics under block LD, reference-panel LD noise, marginal GWAS | `simulate_effects`, `simulate_effects_pair`, `simulate_sumstats`, `simulate_sumstats_pair`, `shake_ld`, `gwas_scan` |
| `phensim.mixture` | effects from a variance mixture with per-variant probabilities, compact low-rank LD | `simulate_mixture_effects`, `simulate_lowrank_ld`, `simulate_lowrank_sumstats` |
| `phensim.pedigree` | multi-generation pedigrees, their relationship matrix and genetic values | `simulate_pedigree`, `kinship_from_pedigree`, `mendelian_draw`, `pedigree_birth_times` |
| `phensim.kinship` | genomic relationship matrices, including leave-one-chromosome-out | `grm`, `ibs_kinship`, `loco_kinships`, `windowed_kinships` |
| `phensim.io` | PLINK 1 binary files for external tools | `write_plink` |

Every function is importable from `phensim` directly. The coalescent has
two backends: a built-in engine (Hudson's coalescent with recombination,
compiled with Numba when it is installed) and msprime. They simulate the
same model but not the same events, so we recommend recording which one
was used.

## Conventions

A few conventions hold throughout, and most surprises come from forgetting
one of them.

- Genotypes are sample-major `(n, m)` `int8` dosages in {0, 1, 2}, with
  columns in physical order. In PLINK output the dosage counts BIM allele 2.
- Effects act on standardized genotypes, so the genetic variance of `beta`
  under LD `R` is `beta' R beta`, and `simulate_effects` scales it to `h2`.
- LD is a list of dense `(R, indices)` blocks that cover `0..m-1` exactly
  once. Each `R` must be a correlation matrix; singular ones are fine. When
  the same LD feeds several draws, `prepare_blocks` validates and factors it
  once. LDpred3's encoded or low-rank LD can be converted with
  `ldpred3.dense_ld`; phensim itself does not depend on LDpred3.
- The trait `y` is standardized, while `liability = u + q + e` keeps its raw
  scale: `u` is the polygenic background, `q` the QTL component and `e` the
  residual.
- To compose simulations, use distinct integer seeds, distinct spawned
  `SeedSequence` children, or one advancing `numpy.random.Generator`.
  Reusing an integer or `SeedSequence` restarts its stream. In the
  summary-statistic layer, omission selects a reproducible stream keyed to
  the function, while explicit `None` uses fresh entropy.
- For `simulate_by_mutation_rate` and `simulate_genome`, use an integer
  within the [coalescent seed limits](docs/technical.md#conventions), or
  `None` for fresh entropy.

## Documentation

- [docs/guide.md](docs/guide.md): how to choose a model, with an example
  for each task, including [case–control GWAS in phensim and PLINK](docs/guide.md#scanning-an-ascertained-cohort).
- [docs/technical.md](docs/technical.md): the models, algorithms, draw
  orders and validation tolerances.
- [docs/hapnest.md](docs/hapnest.md): large reference-based cohorts and how
  to keep their memory use bounded.
- [report/phensim_report.pdf](report/phensim_report.pdf): the technical
  report, which measures targets against realized values, compares the
  built-in coalescent with msprime, checks null calibration and gives
  indicative costs, all at the version it names. To rebuild it from the repo
  root, run `(cd report && tectonic phensim_report.tex)`. The report gives the
  dependencies and command for regenerating its saved evidence.

## Testing

```sh
pytest -q -m "not slow"     # core and regression tests; no msprime or Numba needed
pytest -q                   # adds the msprime comparisons over many seeds
ruff check .
```

CI runs the full suite and ruff on Python 3.11, 3.13 and 3.14, and the
fast leg on Python 3.9 with NumPy 1.20. The tests check the simulators
against independent calculations: BED files are decoded by hand, OLS is
recomputed with missing calls, variance components are reconstructed, and
the coalescent's internal invariants are checked at every event. The msprime
comparisons cover selected site-count, diversity and LD summaries; they do
not establish that the two backends are equivalent in general. Two
benchmark scripts go further: `benchmarks/coalescent_backend.py` compares
speed, peak memory and the site frequency spectrum across sizes, and
`benchmarks/ld_decay_validation.py` compares the LD-decay curve with
msprime and with the Sved and Hill–Weir expectations.

## Reproducibility

Seeded outputs can change between versions, and [CHANGELOG.md](CHANGELOG.md)
records each change. We therefore recommend storing `phensim.__version__`
and the git revision with any results. Version 1.0 replaced the 2019 snippet
repository (preserved under the `v0.1-legacy` tag), and its corrections to
the coalescent changed the seeded draws, so results from the legacy code
are not evidence about the current simulator. Bit parity with the sibling
packages' historical benchmark draws, with matching backend draw
protocols, is pinned in
`tests/test_family_parity.py`.

## Citation

If phensim contributes to your research, please cite the technical report
([report/phensim_report.pdf](report/phensim_report.pdf)) and the version
you used:

```bibtex
@misc{phensim,
  title        = {phensim: genotype, phenotype and summary-statistic
                  simulation for statistical genetics},
  author       = {{The phensim authors}},
  year         = {2026},
  howpublished = {Version 1.1.0 technical report and source code},
  url          = {https://github.com/bvilhjal/phensim}
}
```

## References

Primary sources for the models implemented; the algorithmic sources are
listed in [docs/technical.md](docs/technical.md).

- Balding & Nichols (1995), *Genetica* 96:3–12 — F_ST frequency drift.
- Hudson (1983), *Theor. Popul. Biol.* 23:183–201 — the coalescent with recombination.
- Kelleher et al. (2016), *PLoS Comput. Biol.* 12:e1004842, and
  Baumdicker et al. (2022), *Genetics* 220:iyab229 — msprime.
- Wharrie et al. (2023), *Bioinformatics* 39:btad535 — HAPNEST reference-based copying.
- Yang et al. (2010), *Nat. Genet.* 42:565–569 — the called-standardized GRM.
- Kang et al. (2010), *Nat. Genet.* 42:348–354 — the EMMAX kinship scaling.
- Lee et al. (2011), *Am. J. Hum. Genet.* 88:294–305 — liability-scale h² conversion.
- Zhu & Stephens (2017), *Ann. Appl. Stat.* 11:1561–1592 — the RSS model for summary statistics.
- Frei et al. (2019), *Nat. Commun.* 10:2417 — the MiXeR bivariate overlap truth.
- Zeng et al. (2018), *Nat. Genet.* 50:746–753 — the MAF-exponent effect architecture (SBayesS `S`).
- Speed et al. (2012), *Am. J. Hum. Genet.* 91:1011–1021 — LDAK-style variant weighting.
- Henderson (1976), *Biometrics* 32:69–83 — the tabular relationship matrix.
- Sved (1971), *Theor. Popul. Biol.* 2:125–141, and Hill & Weir (1988),
  *Theor. Popul. Biol.* 33:54–78 — LD-decay expectations used by the benchmarks.
- Purcell et al. (2007), *Am. J. Hum. Genet.* 81:559–575, and Chang et al.
  (2015), *GigaScience* 4:7 — PLINK.

## AI-assisted development

Parts of phensim's code, tests, benchmarks, documentation and technical
report were developed with the assistance of AI tools under human
direction, and were reviewed and tested before release. The software and
documentation are provided as-is under the MIT license;
[CHANGELOG.md](CHANGELOG.md) records the development and review history.

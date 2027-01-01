# Extended generalized Pareto models for right-censored survival data

Code for the paper

> Janotti, E., Henriques-Rodrigues, L. and Pedroso-de-Lima, A. C.
> *Extreme Quantile Estimation from Right-Censored Data with Semiparametric Generalized Pareto Models:
> Algorithms and a Monte Carlo Comparison.*

An earlier version is available as [arXiv:2609.28321](https://arxiv.org/abs/2609.28321)
(*Long-Term Tail Modeling in Survival Analysis via Extended Generalized Pareto Distributions*).

If you use this code, please cite the article (see `CITATION.cff`, or GitHub's "Cite this repository" button).

The survival function is modelled as F(x) = H(G_θ(x)), where G_θ is a generalized
Pareto distribution (GPD) with scale σ and extreme value index ξ, and H is a perturbation
distribution on [0, 1]. Three perturbations are implemented, all fitted to right-censored
data through Kaplan–Meier-based pseudo-observations within the same iterative procedure:

| Perturbation | Class | Estimation of H |
|---|---|---|
| Beta, H(u) = u^k | `Beta_one_parameter` | censored maximum likelihood |
| Bernstein polynomial of degree m | `Bernstein_interval_Censored` | Kaplan–Meier weights |
| Histogram with m bins | `Histogram_interval_Censored` | Kaplan–Meier weights |

The Bernstein model is also fitted by a Bayesian method (`simulation_misspecified/bayes_bern.py`),
with a Dirichlet(1, ..., 1) prior on the weights and a normal prior on ξ.

## Repository layout

```
egpd/models.py                       models and the iterative estimation procedure
simulation_misspecified/             main Monte Carlo study (Section 4)
  run_nongpd.py                        simulated data and the iterative and direct ML fits
  fastfit.py, check_fastfit.py         compiled likelihoods and their check against egpd/
  quantiles.py, pot.py                 extreme quantiles; peaks-over-threshold reference
  bayes_bern.py, run_bayes.py          Bayesian Bernstein sampler and its simulation study
  bayes_check.py, sbc_long.py          checks of the sampler (formulas, simulation-based calibration)
  bayes_prior.py, prior_cmp.py         sensitivity to the prior on ξ (Table S17)
  bern_ml.py, bern_ml_check.py,
  ml_table.py                          direct maximum likelihood for the Bernstein model (Table S18)
  claims.py, claims_bayes.py, claims_shapes.py,
  bayes_tables.py                      numbers quoted in the text
  sensitivity.py                       same sample, different fitted perturbation (Section 4.3)
simulation/                          complementary study with GPD data (Tables S1-S11)
applications/
  applications.py, bootstrap.py        iterative fits and bootstrap replicates
  tail_summaries.py                    survival beyond follow-up, quantiles, standard errors
  bayes_applications.py                Bayesian fits
paper/make_figs_tables.py            all figures and simulation tables of the paper
data/                                bladder and colon cancer data (R package survival)
results/                             stored output of the simulations and applications
```

## Installation

Tested with Python 3.13.

```bash
pip install -r requirements.txt
```

## Usage

```python
import numpy as np
from scipy.stats import CensoredData
from egpd import Semi_Ext_Gen_Pareto

data = CensoredData(uncensored=event_times, right=censoring_times)

model = Semi_Ext_Gen_Pareto()
model.fit(data, kernel="Beta")                 # or kernel="Bernstein" / "Histogram" with m=10
xi, _, sigma = model.Ѳ[-1]                     # final estimates (location is fixed at 0)
survival = 1 - model.cdf(np.array([1.0, 5.0]))
```

## Reproducing the paper

```bash
# Figures and tables from the stored results (written to figs/ and tabs/ in the current folder)
python paper/make_figs_tables.py

# Applications
python applications/applications.py --outdir figures   # iterative estimates
python applications/tail_summaries.py                  # quantiles and bootstrap standard errors
python applications/bayes_applications.py              # Bayesian fits

# Main simulation study (resumable; many hours)
cd simulation_misspecified
python run_nongpd.py --reps 500 --workers 6 --out full.csv
python quantiles.py full.csv q_full.csv
python pot.py pot_full.csv
python run_bayes.py bayes_full.csv 200 6               # about 9 hours with 6 processes
python bayes_prior.py bayes_sd3.csv 0 49 6 3 500       # prior N(0, 3^2)
python bern_ml.py bern_ml.csv 50 6 500                 # direct maximum likelihood
python prior_cmp.py && python ml_table.py              # Tables S17 and S18 (from the stored results)

# Complementary study with GPD data
python simulation/summary_tables.py results/simulation_results.csv.gz --outdir tables
python simulation/run_simulation.py --out simulation_results.csv
```

The stored files `results/misspecified_{fits,quantiles,pot,bayes}.csv.gz` correspond to
`full.csv`, `q_full.csv`, `pot_full.csv` and `bayes_full.csv`, with 8 significant digits.
The bimodal perturbation was run separately with the same code; setting the environment variable
`SHAPES`, for example `SHAPES=bimodal`, restricts any of the simulation scripts to the listed perturbations.

### Complementary study with GPD data

In the simulation output, the column `Censoring proportion` stores the proportion of
**events**; `summary_tables.py` reports the censoring proportion as one minus this value.
Columns `p*`, `b*` and `h*` hold (ξ, μ, σ) for the Beta, Bernstein and histogram models.

**Note on reproducibility.** The stored results were produced before a correction to the
numerical safeguard used when the GPD quantile function is not finite (pseudo-observations
are now truncated at 1 − 10⁻¹⁰ first, as described in the paper). Running the current code
reproduces the stored Beta and histogram estimates to machine precision; the Bernstein
estimates differ only in the fewer than 0.5% of fits (all with n ≤ 100) in which this
safeguard is triggered.

## Data

* **Bladder cancer recurrence** (Byar, 1980): distributed with the R package
  [`survival`](https://cran.r-project.org/package=survival) and included in `data/`.
* **Colon cancer** (Moertel et al., 1990): distributed with the R package `survival` and
  included in `data/`. The paper uses death from any cause (`etype == 2`), with the three
  treatment arms pooled.

All times are analysed in months. Earlier versions of this repository (and of the preprint) divided
the bladder cancer times, which are already in months, by 30. This changed the time axis and σ by
that factor, but not ξ or the fitted survival curves otherwise.

## Bootstrap standard errors

`applications/bootstrap.py` resamples the (time, event) pairs with replacement
(Efron, 1981), refits the three EGP models and prints bootstrap standard errors for ξ and σ,
together with the number of resamples that did not converge within the iteration limit
(`--max-iter`, default 101 as in the simulation; the paper's applications use 1000):

    python applications/bootstrap.py [--B 1000] [--cores N] [--out FILE] [--max-iter 1000]

Each dataset uses its own fixed random seed. The replicates used in the paper are in
`results/applications_bootstrap.csv.gz`; those of the bladder data were computed with the earlier
time scale, and σ was then multiplied by 30.

## License

MIT; see [`LICENSE`](LICENSE).

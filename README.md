# RegressionAndOtherStoriesTuringPluto.jl

[![Notebooks](https://github.com/RegressionAndOtherStoriesJulia/RegressionAndOtherStoriesTuringPluto.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/RegressionAndOtherStoriesJulia/RegressionAndOtherStoriesTuringPluto.jl/actions/workflows/CI.yml)

> **Status:** new. The chapter notebooks are not there yet: so far the project has one getting-started notebook. [docs/Todo.md](docs/Todo.md) lists the translation status of each notebook.

## Purpose

This project will work through the examples of [Regression and Other Stories](https://avehtari.github.io/ROS-Examples/) (ROS) by Andrew Gelman, Jennifer Hill and Aki Vehtari in Pluto notebooks, with the models written as [Turing.jl](https://github.com/TuringLang/Turing.jl) `@model` functions.

The models are translations of the Stan models in [RegressionAndOtherStoriesCmdStanPluto](https://github.com/RegressionAndOtherStoriesJulia/RegressionAndOtherStoriesCmdStanPluto.jl), the reference project, whose notebooks were checked against the book. Each translated notebook shows the Stan model, its Turing version and, at the end, both posteriors side by side, with the Stan model run through [CmdStan.jl](https://github.com/StanJulia/CmdStan.jl) v7. How Stan constructs map to Turing is described in [docs/Translation.md](docs/Translation.md).

Support functions, the Turing helpers (`turing_sample`, `posterior_df`, `turing_quap`, `pointwise_loglik`, …) and the ROS datasets come from RegressionAndOtherStoriesTuringPlutoSupport.jl. Plots use (Cairo)Makie.jl.

The project follows [StatisticalRethinkingTuringPluto](https://github.com/StatisticalRethinkingJulia/StatisticalRethinkingTuringPluto.jl), which does the same for *Statistical Rethinking*. The overview of all ROS projects is in [RegressionAndOtherStories.jl](https://github.com/RegressionAndOtherStoriesJulia/RegressionAndOtherStories.jl).

## Usage

The notebooks need:

* Julia 1.11 or later.
* For the Stan comparison cells, a CmdStan installation (≥ 2.40). Point CmdStan.jl to it with `ENV["CMDSTAN"]` (or `ENV["JULIA_CMDSTAN_HOME"]`), e.g. in `~/.julia/config/startup.jl`; see the CmdStan.jl README. The comparison runs only when the environment variable `ROS_STAN` is `true`; without it the notebooks need neither CmdStan.jl nor CmdStan. This project doesn't depend on CmdStan.jl: for the comparison, add it to your default environment (`julia -e 'using Pkg; Pkg.add("CmdStan")'`), which Julia stacks on the project's environment.

1. Clone this project into `~/.julia/dev` and install the dependencies. The support package, RegressionAndOtherStoriesTuringPlutoSupport.jl (version 0.1, which loads RegressionAndOtherStories.jl v2 with the datasets), is registered and is installed from the General registry:

```
$ cd ~/.julia/dev
$ git clone https://github.com/RegressionAndOtherStoriesJulia/RegressionAndOtherStoriesTuringPluto.jl.git RegressionAndOtherStoriesTuringPluto
$ cd RegressionAndOtherStoriesTuringPluto
$ julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

   To work on the support package itself, clone it next to this project and use that copy instead of the registered one:

```
$ julia --project=. -e 'using Pkg; Pkg.develop(path="../RegressionAndOtherStoriesTuringPlutoSupport")'
```

   `Pkg.free("RegressionAndOtherStoriesTuringPlutoSupport")` switches back to the registered version.

2. Start a Pluto notebook server from an environment that includes `Pluto`:

```
$ cd notebooks
$ julia

julia> using Pluto
julia> Pluto.run()
```

3. A Pluto page opens in your browser. Select a notebook in the `open a file` entry box, e.g. type `./ROS/`.

## Using Pluto's package management (or not!)

The notebooks start with `Pkg.activate(expanduser("~/.julia/dev/RegressionAndOtherStoriesTuringPluto"))`, so they run inside this project's environment instead of Pluto's built-in package manager. This requires the project to be cloned in `~/.julia/dev` as shown above. Switching between notebooks is also much faster this way.

## Notebooks

* `notebooks/ROS/00-Getting started.jl`: the election model of ROS chapter 7 (m7.1), translated to Turing.jl and compared with Stan. It shows the pattern the chapter notebooks will follow.
* `notebooks/ROS/01-Introduction.jl`: chapter 1: the simple causal regressions (m1.4.1, m1.4.2) and the helicopter regression (m1.5), translated to Turing.jl and compared with Stan.
* `notebooks/ROS/02.01-Data and Measurement.jl`: chapter 2: the HDI and income ranks regression (m2.1), translated to Turing.jl and compared with Stan, and the Pew survey plots.
* `notebooks/ROS/02.02-Health expenditure.jl`: chapter 2: the health expenditure example (no Stan models).
* `notebooks/ROS/03-Probability.jl`: chapter 3: the metabolic rate regression (m3.1, figure 3.5), translated to Turing.jl and compared with Stan.
* `notebooks/ROS/04-Statistical inference.jl`: chapter 4: the simulated regression (m4.1), translated to Turing.jl and compared with Stan.
* `notebooks/ROS/05-Simulation.jl`: chapter 5: simulation (no Stan models).
* `notebooks/ROS/06-Background on regression.jl`: chapter 6: fake-data, earnings, Pearson-Lee heights and exam regressions (m6.1 - m6.5), translated to Turing.jl and compared with Stan.
* `notebooks/ROS/07-Linear regression with single predictor.jl`: chapter 7: the election model (m7.1), its fake-data check and coverage simulation (m7.2), and comparisons as regressions (m7.3), translated to Turing.jl and compared with Stan.
* `notebooks/ROS/08-Fitting regression models.jl`: chapter 8: least squares, maximum likelihood and the flat-prior mode (as Stan's optimize), the election model with rstanarm-like priors (m8.1) and the Fibonacci example (m8.2), translated to Turing.jl and compared with Stan.
* `notebooks/ROS/09-Predictions and Bayesian inference.jl`: chapter 9: predictions, priors on the line at the mean of x (fit_ab, rstanarm's default and informative priors) and a flat-prior fit, translated to Turing.jl and compared with Stan.
* `notebooks/ROS/10.01-Linear regression with multiple predictors.jl`: chapter 10: regressions with several predictors and interactions (kid scores, earnings), with rstanarm's default priors, translated to Turing.jl and compared with Stan.
* `notebooks/ROS/10.02-Congressional elections and party identification.jl`: chapter 10: congressional elections and party identification, the same regression model, translated to Turing.jl and compared with Stan.
* `notebooks/ROS/11.01-Assumptions, diagnostics and model evaluation.jl`: chapter 11: residuals, posterior predictive checks and R², with the regression of chapter 10 plus its log likelihood, translated to Turing.jl and compared with Stan.
* `notebooks/ROS/11.02-Cross validation.jl`: chapter 11: Bayesian R², leave-one-out and 10-fold cross validation, with weakly informative and regularized horseshoe priors, translated to Turing.jl and compared with Stan.
* `notebooks/ROS/12.01-Transformations and regression.jl`: chapter 12: linear and log transformations, centring and standardizing, with the regression of chapter 10, translated to Turing.jl and compared with Stan.
* `notebooks/ROS/12.02-Building models and priors for coefficients.jl`: chapter 12: the mesquite and student-grades models, with default, scaled normal and regularized horseshoe priors and cross validation, translated to Turing.jl and compared with Stan.
* `notebooks/ROS/13.01-Logistic regression.jl`: chapter 13: logistic regression of the 1992 vote on income, with default and informative priors, translated to Turing.jl and compared with Stan.
* `notebooks/ROS/13.02-Logistic regression, arsenic wells.jl`: chapter 13: the arsenic wells logistic regressions, translated to Turing.jl and compared with Stan.
* `notebooks/ROS/14.01-Working with logistic regression.jl`: chapter 14: logistic regressions with interactions and centred predictors for the wells data, translated to Turing.jl and compared with Stan.
* `notebooks/ROS/14.02-Average predictive comparisons, residuals and separation.jl`: chapter 14: average predictive comparisons, binned residuals and separation, translated to Turing.jl and compared with Stan.
* `notebooks/ROS/15.01-Poisson, negative binomial and binomial regression.jl`: chapter 15: Poisson and negative binomial regression with exposure (roaches) and binomial regression (basketball), translated to Turing.jl and compared with Stan.
* `notebooks/ROS/15.02-Probit, ordered logit and robit regression.jl`: chapter 15: probit, ordered logistic regression for the storable votes and robit regression, translated to Turing.jl and compared with Stan.
* `notebooks/ROS/15.03-Choice models and beyond generalized linear models.jl`: chapter 15: choice models, the two-part earnings model and a zero-inflated negative binomial for the roaches, translated to Turing.jl and compared with Stan.
* `notebooks/ROS/16.01-Statistical power and sample size.jl`: chapter 16: statistical power and sample size (no Stan models).
* `notebooks/ROS/16.02-Interactions and fake-data simulation.jl`: chapter 16: interactions and fake-data simulation of an experiment, translated to Turing.jl and compared with Stan.
* `notebooks/ROS/17.01-Poststratification.jl`: chapter 17: poststratification of a poll and of a fake-data logistic regression, translated to Turing.jl and compared with Stan.
* `notebooks/ROS/17.02-Missing-data imputation.jl`: chapter 17: missing-data imputation for the Social Indicators Survey, translated to Turing.jl and compared with Stan.
* `notebooks/ROS/18-Causal inference and randomized experiments.jl`: chapter 18: causal inference and randomized experiments (no Stan models).
* `notebooks/ROS/19.01-Causal inference using regression, Electric Company.jl`: chapter 19: the Electric Company experiment, effects by grade with and without the pre-test, translated to Turing.jl and compared with Stan.
* `notebooks/ROS/19.02-Interpreting regression coefficients and post-treatment variables.jl`: chapter 19: survey incentives and post-treatment variables, translated to Turing.jl and compared with Stan.
* `notebooks/ROS/20.01-Observational studies, imbalance and overlap.jl`: chapter 20: observational studies of the Electric Company supplement, imbalance and overlap, translated to Turing.jl and compared with Stan.
* `notebooks/ROS/20.02-Child care, subclassification, matching and weighting.jl`: chapter 20: child care, subclassification, matching and weighting (no Stan models).
* `notebooks/ROS/21.01-Instrumental variables.jl`: chapter 21: instrumental variables, translated to Turing.jl and compared with Stan.
* `notebooks/ROS/21.02-Regression discontinuity and within-group comparisons.jl`: chapter 21: regression discontinuity and within-group comparisons, translated to Turing.jl and compared with Stan.
* `notebooks/ROS/22-Advanced regression and multilevel models.jl`: chapter 22: advanced regression and multilevel models (golf putting, P-splines, scalability), translated to Turing.jl and compared with Stan.
* `notebooks/ROS/Appendix A.jl`: Appendix A: computing in R, the optimisation example translated to Turing.jl and compared with Stan.

The chapter notebooks will follow the RegressionAndOtherStoriesCmdStanPluto notebooks (chapters 1 to 22 and appendix A); see [docs/Todo.md](docs/Todo.md).

## Testing

`test/runtests.jl` runs every notebook, each in its own Julia process, and records one test per notebook:

```
$ julia --project=. test/runtests.jl
```

`ROS_NOTEBOOKS` (run only notebooks whose path contains this text; several texts can be given, separated by commas, e.g. `ROS/11,ROS/12`), `ROS_NTASKS` (notebooks run at once, default 4), `ROS_TIMEOUT` (seconds per notebook, default 2400), `ROS_STAN` (`true`: also run the Stan comparisons) and `ROS_SLOW` (`true`: also run the slow notebooks listed in `test/slow_notebooks.txt`, which are otherwise skipped unless `ROS_NOTEBOOKS` is set; `false` skips them also then) control the run. The test runs the cells in the order they are saved in the file, so a cell must come after the cells it uses.

On GitHub, the Notebooks workflow (`.github/workflows/CI.yml`) runs the notebooks, with the Stan comparisons, on every push to `main` and on every pull request, split over 4 jobs that run in parallel (chapters 0–10, 11–12, 13–15 and 16–22 with appendix A); the slow notebooks (those over about 12 minutes, listed in `test/slow_notebooks.txt`) are left out there. A weekly run (Sundays) and runs started by hand (Actions > Notebooks > Run workflow) include them and get a 180-minute limit per job instead of 90. If a job fails, its notebook logs are attached to the run. It checks out the support package and RegressionAndOtherStories.jl next to this project, installs CmdStan, and adds CmdStan.jl to the default environment.

`test/check_notebook.jl` runs one notebook and prints its comparison with Stan:

```
$ ROS_STAN=true julia --project=. test/check_notebook.jl "notebooks/ROS/00-Getting started.jl"
```

The tests of the Turing helpers are in RegressionAndOtherStoriesTuringPlutoSupport.jl.

## Acknowledgements

Of course, without the excellent textbook by Andrew Gelman, Jennifer Hill and Aki Vehtari, and their examples and data in [ROS-Examples](https://github.com/avehtari/ROS-Examples), this project would not have been possible.

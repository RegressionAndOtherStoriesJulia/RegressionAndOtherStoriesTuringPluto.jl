# Todo: translation status

The models of the RegressionAndOtherStoriesCmdStanPluto notebooks (`notebooks/ROS`) will be translated to Turing.jl one notebook at a time. Every translated notebook will end with the Stan version of its models and a `compare_with_stan` table; a translation counts as done when the posterior means agree with Stan's within about 0.1 posterior sd (|z| < 0.1).

The table lists each CmdStan notebook; ticked notebooks are translated, with the largest \|z\| against Stan.

| CmdStan notebook | Status |
|:--|:--|
| 00-Getting started | [x] m7.1 (ROS chapter 7), compared with Stan (largest \|z\| 0.01) |
| 01-Introduction | [x] m1.4.1, m1.4.2, m1.5, compared with Stan (largest \|z\| 0.05). As in the CmdStan notebook, the data of figure 1.5 are simulated with another seed, so the slopes are 7.0 and 3.3 instead of the book's 5.8 and 2.7 |
| 02.01-Data and Measurement | [x] m2.1, compared with Stan (largest \|z\| 0.04) |
| 02.02-Health expenditure | [x] no Stan models; ported unchanged |
| 03-Probability | [x] m3.1, compared with Stan (largest \|z\| 0.02); a and b about 1.2 and 0.74, the line of figure 3.5 |
| 04-Statistical inference | [x] m4.1, compared with Stan (largest \|z\| 0.04); recovers the simulated a = 1, b = 2, sigma = 0.2 |
| 05-Simulation | [x] no Stan models; ported unchanged |
| 06-Background on regression | [x] m6.1 - m6.5, compared with Stan (largest \|z\| 0.068); earnings and heights fits as in the book |
| 07-Linear regression with single predictor | [x] m7.1 - m7.3.2, compared with Stan (largest \|z\| 0.10, b of m7.2: the same model as m7.1 on fake data, so Monte Carlo noise); m7.1 = 46.3 + 3.05 x as in the book |
| 08-Fitting regression models | [x] m8.1, m8.2, compared with Stan (largest \|z\| 0.09); the flat-prior mode (turing_quap, as Stan optimize) equals least squares, sigma the ML estimate |
| 09-Predictions and Bayesian inference | [x] m9.prior (election, weight, sex ratio) and m9.flat, compared with Stan (largest \|z\| 0.047); the weight regression 153.4 + 4.95 (height - 66), sigma 29.0, as the book |
| 10.01-Linear regression with multiple predictors | [x] the rstanarm-like regression (lm_draws), compared with Stan for kid_fit_3, kid_fit_4 and e_fit_4 (largest \|z\| 0.078); kid_fit_3 = 25.5 + 6.0 mom_hs + 0.57 mom_iq, as the book |
| 10.02-Congressional elections and party identification | [x] fit88 compared with Stan (largest \|z\| 0.055); the party identification fits per year use the same model |
| 11.01-Assumptions, diagnostics and model evaluation | [x] the regression with log_lik (lm_draws), compared with Stan for kid_fit_3, newcomb_fit (no predictors) and unemp_fit (largest \|z\| 0.034) |
| 11.02-Cross validation | [x] kid_fit_3n, m11.r2, the weak and horseshoe k-fold models (ReverseDiff), compared with Stan (largest \|z\| 0.062); LOO and k-fold results as the DynamicHMC and CmdStan notebooks |
| 12.01-Transformations and regression | [x] lm_draws, compared with Stan for earn_fit, logmodel_2 and gay_binned (largest \|z\| 0.049); logmodel_2 = 7.98 + 0.024 height + 0.37 male, sigma 0.87, as the book |
| 12.02-Building models and priors for coefficients | [x] the two branches of stan12_reg (normal priors, regularized horseshoe; ReverseDiff), compared with Stan for mesq_fit_2 and st_fit1 to st_fit3 (largest \|z\| 0.032) |
| 13.01-Logistic regression | [x] the logistic regression (logit_draws), compared with Stan for fit_1, simple_1 (intercept only) and simple_3 (largest \|z\| 0.062); fit_1 intercept −1.41 [book −1.40] |
| 13.02-Logistic regression, arsenic wells | [x] compared with Stan for well_fit_1 and well_fit_3 (largest \|z\| 0.008); well_fit_3 = 0.00 − 0.90 dist100 + 0.46 arsenic, as the book |
| 14.01-Working with logistic regression | [x] logit_draws, compared with Stan for sim_fit_2, fit_4 and fit_8a (largest \|z\| 0.060); fit_4 = −0.15 − 0.58 dist100 + 0.56 arsenic − 0.18 dist100:arsenic, as the book |
| 14.02-Average predictive comparisons, residuals and separation | [x] compared with Stan for fit_7 and fit_9 (largest \|z\| 0.053) |
| 15.01-Poisson, negative binomial and binomial regression | [x] the count model (Poisson / negative binomial with offset, count_draws, the support's Stan-named lpmfs) and the binomial model, compared with Stan for fit_fake, roach_nb, roach_pois and fit_basketball (largest \|z\| 0.050) |
| 15.02-Probit, ordered logit and robit regression | [x] probit, ordered logit (induced Dirichlet prior on the cutpoints, log det J computed on the log scale) and logit / robit (closed-form t(4) log cdf), compared with Stan (largest \|z\| 0.091); probit 0.38 − 0.39 dist100 and player 401 value 0.09, as the book |
| 15.03-Choice models and beyond generalized linear models | [x] logit, probit, lm, negative binomial and the zero-inflated negative binomial (with its log_lik and yrep), compared with Stan (largest \|z\| 0.054) |
| 16.01-Statistical power and sample size | [x] no Stan models; ported unchanged |
| 16.02-Interactions and fake-data simulation | [x] lm_draws, compared with Stan for fit_1b and fit_2b (largest \|z\| 0.018) |
| 17.01-Poststratification | [x] lm_draws and logit_draws, compared with Stan for fit_1 and fit_fake (largest \|z\| 0.035) |
| 17.02-Missing-data imputation | [x] lm_draws and logit_draws, compared with Stan for fit_imp_1 and fit_imp_2 (largest \|z\| 0.048); on Julia 1.13.4 / macOS with 8 parallel GC threads the iterative imputation (20 fits in one process) crashed in the allocator (4 of 4 runs); with JULIA_NUM_GC_THREADS=1 (or --gcthreads=1) it runs |
| 18-Causal inference and randomized experiments | [x] no Stan models; ported unchanged |
| 19.01-Causal inference using regression, Electric Company | [x] lm_draws, compared with Stan for fit_0, fit_2 (grade 4) and fit_3 (grade 1) (largest \|z\| 0.066); fit_0 effect 5.6 (2.5) [book 5.7 (2.5)] |
| 19.02-Interpreting regression coefficients and post-treatment variables | [x] lm_draws, compared with Stan for fit_incentives and fit_post_2 (largest \|z\| 0.070) |
| 20.01-Observational studies, imbalance and overlap | [x] lm_draws, compared with Stan for fit_supp (grade 4) (largest \|z\| 0.054) |
| 20.02-Child care, subclassification, matching and weighting | [x] no Stan models; ported unchanged |
| 21.01-Instrumental variables | [x] lm_draws and iv_draws (bivariate normal IV), compared with Stan for fit_3a, iv_a, iv_b (largest \|z\| 0.054; the weakly identified iv_b varies from run to run) |
| 21.02-Regression discontinuity and within-group comparisons | [x] lm_draws and iv_draws, compared with Stan for fit_1b, fit_3b, iv_rd (largest \|z\| 0.057) |
| 22-Advanced regression and multilevel models | [x] golf logistic and trigonometric models, P-spline, hibbs and the 100-predictor logit, compared with Stan (largest \|z\| 0.056) |
| Appendix A | [x] a7 maximised with turing_quap, compared with Stan optimize; the plot cell is a let block to avoid a Pluto cycle |

Notebooks without Stan models (for example appendix A and parts of chapters 1 to 6) will be ported with their code unchanged.

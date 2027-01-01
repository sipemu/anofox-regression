# Validation Report

This document describes how the Rust `anofox-regression` library is validated against established statistical software to ensure numerical accuracy and correctness.

## Overview

The validation suite uses two oracle ecosystems, chosen per estimator:

- **R** (`base stats`, `MASS`, `glmnet`, `quantreg`, `greybox`, …) for the GLM-style and classic regression methods. R scripts live under `tests/r_scripts/`.
- **scikit-learn** (Python) for the estimators whose canonical reference is sklearn — `TheilSenRegressor`, `RANSACRegressor`, `PassiveAggressiveRegressor`, `Lars`, `LassoLars`, `BayesianRidge`, `ARDRegression`. The Python oracle scripts and a pinned, reproducible `uv`-managed venv live under `validation/python/`.

Both pipelines emit Rust `const` arrays: either a `tests/fixtures/*.rs` module or values pasted into the test file. Rust integration tests assert agreement against them, with per-estimator tolerances. The [Validation Inventory](#validation-inventory) maps every generator to its tests.

## Core Architecture

The validation system uses a three-component structure:

1. **Reference Generation**: R scripts generate expected values using `set.seed(42)` for reproducibility
2. **Test Data Storage**: Generated data is stored in the `validation/` folder and embedded in Rust test files
3. **Rust Test Suites**: Integration tests load reference data and verify numerical agreement between implementations

## Key Components

### Reference Generation Scripts

#### R-based oracles

| Script | Purpose |
|--------|---------|
| `validation/generate_validation_data.R` | Generates OLS, Ridge, Elastic Net, WLS, and diagnostic test cases |
| `tests/r_scripts/generate_regression_validation.R` | Validates WLS, Ridge, Elastic Net, and Tweedie regressors |
| `tests/r_scripts/generate_glm_validation.R` | Validates GLM implementations (Poisson, Binomial, Gamma, etc.) |
| `tests/r_scripts/generate_gamma_validation.R` | Validates `GammaRegressor` against `glm(family = Gamma(link="log"))` |
| `tests/r_scripts/generate_alm_validation.R` | Validates ALM implementations (7 core distributions) |
| `tests/r_scripts/generate_alm_validation_extended.R` | Validates ALM extended distributions (14 additional) |
| `tests/r_scripts/generate_alm_loss_validation.R` | Validates ALM loss function implementations |
| `tests/r_scripts/generate_aid_validation.R` | Validates AID demand classification |
| `tests/r_scripts/generate_quantile_validation.R` | Validates Quantile Regression using `quantreg` package |
| `tests/r_scripts/generate_quantile_extended_validation.R` | Extended Quantile validation with Engel/Stackloss datasets |
| `tests/r_scripts/generate_isotonic_validation.R` | Validates Isotonic Regression using base R `isoreg()` |
| `tests/r_scripts/generate_huber_validation.R` | Validates `HuberRegressor` against `MASS::rlm` |
| `tests/r_scripts/generate_logistic_validation.R` | Validates `LogisticRegression` against `glm(family = binomial)` |
| `tests/r_scripts/generate_pls_validation.R` | Validates PLS regression |
| `tests/r_scripts/generate_glmm_validation.R` | Validates `GlmmRegressor` (random intercept, slopes, crossed/nested) against `lme4::lmer` / `glmer(nAGQ=0)` |
| `tests/r_scripts/generate_glmm_satterthwaite_validation.R` | Validates GLMM `vcov`, Satterthwaite df (`lmerTest`), BLUP conditional SEs and fitted values / residuals |
| `tests/r_scripts/generate_glmm_nagq_validation.R` | Validates `GlmmRegressorBuilder::n_agq` (Laplace `nAGQ = 1`, adaptive Gauss–Hermite `nAGQ = 7`) against `lme4::glmer` |
| `tests/r_scripts/generate_gls_validation.R` | Validates `GlsRegressor` (correlation structures, variance functions, REML/ML, var-cov intervals, variogram) against `nlme::gls` |
| `tests/r_scripts/generate_transform_validation.R` | Validates `transform::box_cox` against `MASS::boxcox` and `smearing_estimate` against `Hmisc::smearingEst` |
| `tests/r_scripts/generate_nomogram_validation.R` | Validates `ModelSpec::nomogram` (ticks, points, total-points / lp / risk axes) against `rms::nomogram` |
| `tests/r_scripts/generate_simultaneous_validation.R` | Validates `effects::simultaneous_critical` / `predict_grid_simultaneous` against `rms::Predict(conf.type = "simultaneous")` and mvtnorm |
| `tests/r_scripts/generate_survfit_robust_validation.R` | Validates the robust (infinitesimal-jackknife) `survfit` variance against `survival::survfit` |
| `tests/r_scripts/generate_quantile_orm_validation.R` | Validates `FittedOrdinal::predict_quantile_ci` against `rms::Quantile.orm(conf.int = )` |
| `tests/r_scripts/generate_pool_validation.R` | Validates `inference::pool` (Rubin's rules, Barnard–Rubin d.f., D1) against `Hmisc::fit.mult.impute` and the `mice::pool` formulas |
| `tests/r_scripts/generate_aregimpute_validation.R` | Validates `imputation::areg_impute` against `Hmisc::aregImpute` (exact replay with R's RNG) |
| `tests/r_scripts/generate_calibrate_cph_validation.R` | Validates `validation::calibrate_cph` against `rms::calibrate.cph(cmethod = "KM")` |
| `tests/r_scripts/generate_areg_validation.R` | Validates `transform::areg` (spline / linear / categorical bases, inverse transform, bootstrap optimism) against `Hmisc::areg` |
| `tests/r_scripts/generate_reduction_validation.R` | Validates `reduction` (`spearman2`, `hoeffding_d`, `varclus`, `hclust` for all linkages) against Hmisc and `stats::hclust` |
| `tests/r_scripts/generate_redun_validation.R` | Validates `reduction::redun` (redundancy analysis, all option sets) against `Hmisc::redun` |
| `tests/r_scripts/generate_pca_validation.R` | Validates `reduction::principal_components` / `cluster_scores` against `stats::prcomp` |
| `tests/r_scripts/generate_transcan_validation.R` | Validates `reduction::transcan` against `Hmisc::transcan(method = "canonical")` |
| `tests/r_scripts/generate_glm_null_deviance_validation.R` | Poisson dispersion 1 / quasi-Poisson and `glm.fit` null deviance with offset, no intercept, prior weights (Poisson, NB, Gamma, binomial) vs `glm` / MASS (#189, #190) (`tests/issue189_190_glm_dispersion_null_deviance.rs`) |
| `tests/r_scripts/generate_bls_validation.R` | `BlsRegressor` (BVLS) vs `nnls::nnls`, `bvls::bvls`, `quadprog::solve.QP` (#191) (`tests/issue191_bls.rs`) |
| `tests/r_scripts/generate_glm_aliasing_validation.R` | Aliasing of collinear columns in the IRLS GLMs vs `glm` NA coefficients (#192) (`tests/issue192_glm_aliasing.rs`) |
| `tests/r_scripts/generate_binomial_loglik_validation.R` | Binomial logLik / AIC / BIC with trial and case weights vs `logLik.glm` (#193) (`tests/issue193_binomial_loglik.rs`) |
| `tests/r_scripts/generate_l2_logistic_validation.R` | L2-penalised logistic coefficients / SEs vs `rms::lrm(penalty.matrix =)` (#194) (`tests/issue194_l2_logistic_se.rs`) |
| `tests/r_scripts/generate_wls_zero_weights_validation.R` | WLS with zero weights: nobs, df, coefficient table, intervals vs `lm(weights =)` (#195) (`tests/issue195_wls_zero_weights.rs`) |
| `tests/r_scripts/generate_vif_validation.R` | VIF and GVIF vs `car::vif` (#196) (`tests/issue196_gvif.rs`) |
| `tests/r_scripts/generate_glm_residuals_validation.R` | Pearson / deviance / working residuals (incl. prior weights) vs `residuals.glm` (#197) (`tests/issue197_glm_residuals.rs`) |
| `tests/r_scripts/generate_pls_explvar_validation.R` | PLS explained variance, coefficients, fitted values (centred, scaled, uncentred) vs `pls::plsr` (#198) (`tests/issue198_pls.rs`) |
| `tests/r_scripts/generate_quantile_loss_validation.R` | Weighted check loss, R1 and weighted coefficients vs `quantreg::rq` (#199) (`tests/issue199_quantile_loss.rs`) |
| `tests/r_scripts/generate_pvalue_underflow_validation.R` | p-values down to 1e-80 vs `summary.lm`, weighted `lm`, `nlme::gls`, `sandwich` (#200) (`tests/issue200_pvalue_underflow.rs`) |
| `tests/r_scripts/generate_alm_vcov_validation.R` | ALM standard errors vs `vcov(greybox::alm)`, 12 distributions (#201) (`tests/issue201_alm_vcov.rs`) |
| `tests/r_scripts/generate_alm_ic_validation.R` | ALM nparam / logLik / AIC / AICc / BIC vs `greybox::alm` (#202) (`tests/issue202_alm_ic.rs`) |
| `tests/r_scripts/generate_aid_ic_validation.R` | AID candidate AICc vs `AICc(greybox::alm(y ~ 1))` (#203) (`tests/issue203_aid_ic.rs`) |
| `tests/r_scripts/generate_lowess_smooth_validation.R` | `lowess_smooth` / `lowess_smooth_weights` vs `stats::lowess` (#204) (`tests/issue204_lowess_smooth.rs`) |
| `tests/r_scripts/generate_na_exclude_validation.R` | `NaAction::Exclude` padding vs `na.exclude` (#205) (`tests/issue205_na_exclude.rs`) |
| `tests/r_scripts/generate_glm_default_tolerance_validation.R` | GLM fits at default / tight tolerance vs converged `glm` (#206) (`tests/issue206_glm_default_tolerance.rs`) |
| `tests/r_scripts/generate_bkw_validation.R` | Belsley–Kuh–Welsch condition indices / proportions vs `olsrr::ols_eigen_cindex`, `kappa` (#207) (`tests/issue207_bkw.rs`) |
| `tests/r_scripts/generate_cox_concordance_validation.R` | Cox concordance with weights / offset / strata / (start, stop] vs `coxph` (#208) (`tests/issue208_cox_concordance.rs`) |
| `tests/r_scripts/generate_tight_validation.R` | HC0–HC3 with `coeftest`/`coefci`, OLS 90 % intervals, influence diagnostics, ridge, `rq`, logistic, Huber at full precision (#209) (`tests/r_validation_tight.rs`) |
| `tests/r_scripts/generate_glm_tight_validation.R` | The `r_validation_glm.rs` datasets vs `glm(epsilon = 1e-15)` / `glm.nb` (#209) (`tests/r_validation_glm_tight.rs`) |
| `tests/r_scripts/generate_quantile_predict_interval_validation.R` | `predict.rq(interval = "confidence", se = "iid" \| "nid")` (#210) (`tests/r_validation_quantile_predict_interval.rs`) |
| `tests/r_scripts/generate_regression_tight_validation.R` | The `r_validation_regression.rs` datasets vs `lm(weights)`, closed-form ridge, `glmnet(thresh = 1e-20)` and `statmod::tweedie` with `epsilon = 1e-15` (#209) (`tests/r_validation_regression_tight.rs`) |
| `tests/r_scripts/generate_validation_210_part1.R` | Gamma / Tweedie link powers (`statmod`), RLS forgetting factor, weighted isotonic (`Iso::pava`) (#210) (`tests/r_validation_210_part1.rs`) |
| `tests/r_scripts/generate_validation_210_part2.R` | AFT AIC / BIC / z / p / CI vs `survreg`; ordinal probabilities vs `rms::orm` (#210) (`tests/r_validation_210_part2.rs`) |
| `tests/r_scripts/generate_validation_210_part5.R` | Gamma(log) without intercept / with offset, Tweedie default link and `p = 0`, inverse-Gaussian logLik, ridge IRLS vs `glmnet(alpha = 0)`, binomial probit / cloglog `predict.glm(se.fit = TRUE)` (#210) (`tests/r_validation_210_part5.rs`) |
| `tests/r_scripts/generate_validation_210_part6.R` | `rlm()$w` and `summary.rlm(method = "XtX")`, isotonic step vs `approx(method = "constant")`, `survreg` without intercept and `predict.survreg`, `predict.lm` intervals for RLS, Sobel ADE / total vs `confint.lm` (#210) (`tests/r_validation_210_part6.rs`) |
| `tests/r_scripts/generate_gls_validation_210.R` | `nlme::gls` AR(1) REML, CAR(1) ML, `corExp` without / `corGaus`, `corLin`, `corSpher` with nugget, `varIdent` alone, no intercept, prediction SEs (#210) (`tests/r_validation_gls_210.rs`, fixture `tests/fixtures/gls_validation_210.rs`) |
| `tests/r_scripts/generate_pspline_validation.R` | `PSplineRegressor` vs `mgcv::gam(s(x, bs = "ps"), method = "GCV.Cp")`, incl. fixed `sp` and extrapolation (#210) (`tests/r_validation_pspline.rs`) |
| `tests/r_scripts/generate_covariance_012_validation.R` | `vcovHC` of OLS / WLS (HC0–HC3), `rms::robcov` of a penalized `lrm`, penalized sandwich of a Gamma GLM and a Weibull AFT (0.12) (`tests/covariance_012.rs`, fixture `tests/fixtures/covariance_012_validation.rs`; the unpenalized GLM / AFT references are `generate_cluster_validation.R`'s) |
| `tests/r_scripts/generate_validation_210_part10.R` | `rms::robcov(orm)`, multi-category LR test, `pentrace` on an ordinal response (#210) (`tests/r_validation_210_part10.rs`) |
| `tests/r_scripts/generate_validation_210_part13.R` | Penalized-GLM Laplace priors vs `glmnet(penalty.factor)`, Tweedie p = 1.5 vs `statmod::tweedie` (#210) (`tests/r_validation_210_part13.rs`) |
| `tests/r_scripts/generate_validation_210_part14.R` | `greybox::alm`: `predict.alm` intervals, log-S, `scale`, no intercept, MAE / HAM / ROLE losses (#210) (`tests/r_validation_210_part14.rs`) |
| `tests/r_scripts/generate_validation_210_part15.R` | `greybox::lmDynamic` default span: `fFinder` criterion on a grid and the chosen `f` (#210) (`tests/r_validation_210_part15.rs`) |
| `tests/r_scripts/generate_validation_210_part17.R` | lmDynamic with `plogis` / `pnorm` (combination on converged `glm` fits); ALM non-canonical links vs `glm` (#210) (`tests/r_validation_210_part17.rs`) |
| `tests/r_scripts/generate_cv_mae_validation.R` | `cv.glmnet(type.measure = "mae")` on fixed folds (#210) (`tests/r_validation_cv_mae.rs`) |
| `tests/r_scripts/generate_lars_path_validation.R` | LAR / lasso path vs `lars::lars` (#210) (`tests/r_validation_lars_path.rs`) |
| `tests/r_scripts/generate_hetero_validation.R` | White (3 regressors) and custom-z Breusch–Pagan vs `lmtest::bptest` (#210) (`tests/r_validation_hetero.rs`) |

#### scikit-learn-based oracles (Python, `validation/python/`)

| Script | Purpose |
|--------|---------|
| `validation/python/generate_theil_sen_validation.py` | `TheilSenRegressor` — univariate exact + multivariate exhaustive branch |
| `validation/python/generate_theil_sen_210_validation.py` | `TheilSenRegressor` without intercept and with `n_subsamples` > p + 1 (#210) (`tests/issue210_theil_sen.rs`) |
| `validation/python/generate_ransac_validation.py` | `RANSACRegressor` with `LinearRegression` base estimator |
| `validation/python/generate_pa_validation.py` | `PassiveAggressiveRegressor` PA-I and PA-II variants |
| `validation/python/generate_lars_validation.py` | `Lars`, `LassoLars`, path truncation by `n_nonzero_coefs`, and a square design without an intercept (#334) |
| `validation/python/generate_bayesian_validation.py` | `BayesianRidge` and `ARDRegression` evidence-maximisation fits |

The Python environment is reproducible: `validation/python/requirements.txt` pins `scikit-learn==1.9.1` and `numpy==2.5.4`, and `validation/python/README.md` documents the exact `uv` setup commands. Re-running each script regenerates the corresponding `tests/fixtures/<name>_validation.rs` file bit-for-bit on the pinned versions.

### R Packages Used

- **base stats**: `lm()`, `glm()`, `isoreg()` for core regression, GLM, and isotonic regression
- **MASS**: `glm.nb()` for negative binomial regression, `rlm(method="M", psi=psi.huber)` for Huber
- **glmnet**: Ridge regression, Elastic Net, Lasso with coordinate descent
- **statmod**: Tweedie family distributions, inverse Gaussian
- **greybox**: `alm()` for augmented linear models, `aid()` for demand identification
- **quantreg**: `rq()` for quantile regression
- **lme4**: `lmer()` / `glmer()` for generalized linear mixed models (random intercept, random slopes, crossed / nested factors)

### Python Packages Used

- **scikit-learn 1.9.1**: `TheilSenRegressor`, `RANSACRegressor`, `PassiveAggressiveRegressor`, `Lars`, `LassoLars`, `BayesianRidge`, `ARDRegression`
- **numpy 2.1.3**: deterministic `default_rng(seed)` for fixture sampling

## Validation Categories

### 1. Ordinary Least Squares (OLS)

Validates coefficients, standard errors, t-statistics, p-values, R², adjusted R², F-statistic, AIC, BIC, log-likelihood, and residuals.

**Tolerance**: `1e-8` for coefficients and standard errors

**Test cases**:
- Simple linear regression (n=20, p=1)
- Multiple regression (n=50, p=2)

### 2. Weighted Least Squares (WLS)

Validates coefficient estimation with observation weights for heteroscedastic data.

**Tolerance**: `0.01` for coefficients

**Test cases**:
- Weights inversely proportional to variance (1/x²)
- Comparison with OLS on same data

### 3. Ridge Regression

Validates L2-penalized regression with closed-form solution: β = (X'X + λI)⁻¹X'y

**Tolerance**: `0.01` for coefficients

**Test cases**:
- λ = 0 (should match OLS)
- λ = 0.1, 1.0, 10.0 (increasing shrinkage)
- Collinear data (VIF > 16000)

### 4. Elastic Net

Validates combined L1+L2 penalty using coordinate descent optimization.

**Objective**: ||y - Xβ||² + λ(1-α)||β||² + λα||β||₁

**Tolerance**: `0.2` for coefficients (coordinate descent may produce slight differences)

**Test cases**:
- α = 0.5, λ = 0.3 (balanced penalty)
- α = 1.0 (Lasso)
- Sparse coefficient recovery

### 5. Poisson GLM

Validates count data regression with log, identity, and sqrt link functions.

**Tolerance**: `0.01` for coefficients, `0.1` for deviance

**Test cases**:
- Log link (standard Poisson)
- Identity link
- With offset (exposure modeling)

### 6. Binomial GLM

Validates binary/proportion response regression with multiple link functions.

**Tolerance**: `0.1` for coefficients, `0.5` for deviance

**Test cases**:
- Logit link (logistic regression)
- Probit link
- Complementary log-log link

### 7. Tweedie GLM

Validates exponential dispersion models covering Poisson, Gamma, and Inverse Gaussian.

**Tolerance**: `0.05` - `0.2` depending on variance power

**Test cases**:
- Gamma (var.power = 2)
- Poisson (var.power = 1)
- Inverse Gaussian (var.power = 3)
- Compound Poisson-Gamma (var.power = 1.5)

### 8. Negative Binomial GLM

Validates overdispersed count data regression with theta parameter.

**Tolerance**: `0.05` for coefficients

**Test cases**:
- Fixed theta (from R's `glm.nb()`)
- Theta estimation
- High theta approaching Poisson

### 9. RLS (Recursive Least Squares)

Validates online/streaming regression that updates coefficients incrementally.

**Tolerance**: `0.01` - `0.1` (compared to batch OLS)

**Test cases**:
- Convergence to OLS with forgetting factor = 1.0
- Forgetting factor behavior (exponential weighting of recent data)
- Online updates

### 10. BLS/NNLS (Bounded/Non-Negative Least Squares)

Validates constrained regression with coefficient bounds.

**Tolerance**: `0.1` for coefficients

**Test cases**:
- NNLS (all coefficients ≥ 0) vs R's `nnls` package
- Box constraints with arbitrary lower/upper bounds
- Comparison with OLS when OLS solution satisfies constraints

### 11. Regression Diagnostics

Validates model diagnostic statistics against R's `lm()` influence measures.

**Tolerance**: `1e-6` to `1e-8`

**Metrics validated**:
- Leverage (hat values)
- Cook's distance
- Studentized residuals
- Variance Inflation Factor (VIF)

### 12. ALM (Augmented Linear Model)

Validates maximum likelihood estimation for 21 distribution families against R's `greybox::alm()` function.

**Tolerance**: `0.15` for coefficients, `0.20` for log-likelihood

**Distributions validated** (grouped by data type):

| Category | Distributions | Link Function | Optimizer | Status |
|----------|---------------|---------------|-----------|--------|
| Symmetric Continuous | Normal, Laplace, Logistic, StudentT | Identity | IRLS | ✓ All validated |
| Robust | GeneralisedNormal | Identity | IRLS | ✓ Validated |
| Robust | AsymmetricLaplace | Identity | IRLS | ✓ Validated |
| Robust | S | Identity | L-BFGS | ✓ Validated (better LL than R) |
| Log-domain | LogNormal, LogLaplace, LogGeneralisedNormal | Log | IRLS | ✓ All validated |
| Log-domain | LogS | Log | L-BFGS | ✓ Implemented |
| Positive Continuous | Gamma, Exponential | Log | IRLS | ✓ Validated |
| Positive Continuous | InverseGaussian | Log | IRLS | ✓ Validated |
| Unit Interval (0,1) | LogitNormal | Identity* | IRLS | ✓ Validated |
| Unit Interval (0,1) | Beta | Logit | L-BFGS | ✓ Validated |
| Zero-inflated | FoldedNormal | Identity | L-BFGS | ✓ Validated (better LL than R) |
| Zero-inflated | RectifiedNormal | Identity | L-BFGS | ✓ Validated |
| Transform | BoxCoxNormal | Identity (transformed) | L-BFGS | ✓ Validated |
| Count | Poisson, Geometric | Log | IRLS | ✓ Validated |
| Count | NegativeBinomial | Log | IRLS | ✓ Validated |
| Count | Binomial | Logit | IRLS | ✓ Validated |
| Cumulative | CumulativeLogistic, CumulativeNormal | Logit/Probit | L-BFGS | ✓ Validated |

*LogitNormal uses Identity link on logit-scale location parameter (R greybox parameterization)

**Optimizer Notes**:
- **IRLS**: Iteratively Reweighted Least Squares - fast, reliable for standard GLM-like distributions
- **L-BFGS**: Limited-memory BFGS optimization via the basin crate - used for distributions with complex likelihood surfaces (FoldedNormal, S, Beta, BoxCoxNormal, RectifiedNormal)

**Test cases**:
- Each distribution with n=50 observations
- Simple linear regression (1 predictor + intercept)
- Validates intercept, coefficient, scale parameter, and log-likelihood

### 13. AID (Automatic Identification of Demand)

Validates demand classification against R's `greybox::aid()` function.

**Components validated**:
- Demand type classification (Regular vs Intermittent)
- Fractional vs count data detection
- New product detection (leading zeros)
- Obsolete product detection (trailing zeros)
- Stockout detection (unexpected zeros)
- Information criteria (AIC, BIC, AICc)

**Test cases**:
- Regular count demand (Poisson-like, 0% zeros)
- Regular fractional demand (Normal-like)
- Intermittent count demand (65% zeros)
- Intermittent fractional demand (39% zeros)
- New product (30 leading zeros)
- Obsolete product (30 trailing zeros)
- Stockouts (3 unexpected zeros in middle)
- Overdispersed count (Negative Binomial)
- Skewed positive (Gamma/LogNormal)
- IC comparison (AIC vs BIC vs AICc)

### 14. Quantile Regression

Validates quantile regression against R's `quantreg::rq()` function.

**Algorithm**: Iteratively Reweighted Least Squares (IRLS) with asymmetric weights based on the check function ρ_τ(u) = u(τ - I(u < 0)).

**Tolerance**: `0.01` for coefficients

**Test files**:
- `tests/r_validation_quantile.rs`: Core R validation (6 tests)
- `tests/r_validation_quantile_extended.rs`: Extended R validation with classic datasets (11 tests)
- `tests/quantile_edge_cases.rs`: Edge cases and input validation (22 tests)

**Test cases**:
- Median regression (τ = 0.5) - robust alternative to OLS
- Multiple quantiles (τ = 0.1, 0.25, 0.5, 0.75, 0.9) on same dataset
- Weighted quantile regression (heteroscedastic data)
- No-intercept model
- Real-world heteroscedastic data (variance increasing with x)
- Upper quantile regression (τ = 0.9)

**Classic R datasets validated**:
- Engel food expenditure dataset (n=235, Koenker & Bassett 1982)
- Stackloss multivariate dataset (n=21, 3 predictors)

**Edge cases**:
- Input validation (dimension mismatch, invalid tau, negative weights)
- Collinearity handling (constant features, perfect collinearity)
- Convergence stability (large/small coefficients, extreme tau values)
- Special data patterns (constant y, alternating values)
- Minimum sample sizes (2-3 observations)

**Features validated**:
- Coefficient estimation for different quantile levels
- Fitted values at specified quantiles
- Weighted observations support
- Intercept/no-intercept modes
- Outlier robustness vs OLS
- Heavy-tailed distribution handling

### 15. Isotonic Regression

Validates isotonic regression against R's base `isoreg()` function.

**Algorithm**: Pool Adjacent Violators Algorithm (PAVA) for monotonic constraint fitting.

**Tolerance**: `1e-6` for fitted values (closed-form solution)

**Test files**:
- `tests/r_validation_isotonic.rs`: Core R validation (7 tests)
- `tests/isotonic_edge_cases.rs`: Edge cases and input validation (27 tests)

**Test cases**:
- Simple increasing constraint (n=10)
- Decreasing constraint (via reflection)
- Weighted observations
- Data with ties (multiple observations at same x)
- Step function output (perfect monotonic data)
- Two observations edge case
- All equal values (constant output)

**Edge cases**:
- Input validation (dimension mismatch, negative weights, zero weights)
- PAVA ties handling (averaging, many ties, mixed with non-ties)
- Weighted PAVA with extreme weight ratios
- Out-of-bounds prediction modes (Clip, Nan)
- Monotonicity preservation verification
- Large dataset performance (n=10,000)
- Floating point edge cases (very small differences, large values)
- Special data patterns (step functions, mixed signs)
- R² bounds validation

**Features validated**:
- Fitted values under monotonic constraint
- Increasing vs decreasing modes
- Weighted PAVA algorithm
- Out-of-bounds handling (clip, nan, error)
- Prediction/interpolation for new x values
- Matrix interface (multi-column support)
- R² calculation and bounds

### 16. Stress Tests

Numerical stress tests and API edge cases beyond standard R validation.

**Test file**: `tests/stress_tests.rs` (19 tests)

#### Scale Invariance (Quantile)

Tests IRLS algorithm behavior relative to the smoothing parameter (epsilon = 1e-6).

| Test | Scale Factor | Expected Behavior |
|------|--------------|-------------------|
| Baseline | 1x | Coefficients match true values |
| Macro-scale | 1e8 | Coefficients scale proportionally |
| Micro-scale | 1e-8 | Requires smaller epsilon to avoid OLS degradation |
| Micro-default | 1e-8 (default ε) | Documents epsilon dominance effect |

#### Sawtooth PAVA Stress (Isotonic)

Worst-case input for PAVA block-merging with alternating pattern [10, 0, 10, 0, ...].

| Test | n | Constraint | Expected Result |
|------|---|------------|-----------------|
| Standard | 100 | Increasing | Flat line at mean (5.0) |
| Decreasing | 100 | Decreasing | Monotonic non-increasing |
| Large | 1000 | Increasing | Flat line at mean (50.0) |

#### Unsorted Input Handling (Isotonic)

Verifies API sorts X internally and returns results in original order.

| Test | Input | Verification |
|------|-------|--------------|
| Simple | x=[3,1,2], y=[30,10,20] | Predictions match original order |
| Matches sorted | Random permutation | Same predictions as pre-sorted |
| With violations | Unsorted + PAVA needed | Correct merging after sort |

#### Singular Matrix Safety (Quantile)

Ensures graceful handling of rank-deficient design matrices.

| Test | Deficiency Type | Expected Behavior |
|------|-----------------|-------------------|
| Zero-variance feature | Column of zeros | Error or finite coefficients |
| Collinear with intercept | Column of ones | Error or finite coefficients |
| Perfect collinearity | x₂ = 2x₁ | Error or finite predictions |
| Near-singular | x₂ ≈ x₁ + ε | Finite predictions |

#### f32/f64 Precision (Both)

Documents that the crate uses f64 exclusively; tests f32-range values work correctly.

| Test | Description | Tolerance |
|------|-------------|-----------|
| Quantile f32-range | Values cast from f32 | 1e-2 |
| Isotonic f32-range | Values cast from f32 | 1e-5 |
| Documentation | Compile-time API check | N/A |

#### Additional Stress Tests

| Test | Description |
|------|-------------|
| Difficult convergence | Heavy outliers (±500, ±1000) |
| Many ties | 10 unique x with 50 reps each (n=500) |

### 17. Gamma Regression

Validates `GammaRegressor` (a sklearn-style convenience wrapper around `TweedieRegressor` with `var_power = 2`) against R's `glm(family = Gamma(link = "log"))`.

**Oracle**: base R `glm`.
**Generator**: `tests/r_scripts/generate_gamma_validation.R`.
**Test file**: `tests/r_validation_gamma.rs`.
**Tolerance**: `1e-4` for coefficients, `1e-3` for deviance.

| Test | Description |
|------|-------------|
| Univariate Gamma | `n = 60`, simulated `y ~ rgamma(shape=2, rate=2/μ)` with `μ = exp(0.5 + 0.4 x)` |
| Multivariate Gamma | `n = 80`, two predictors, `μ = exp(0.2 + 0.6 x₁ − 0.3 x₂)` |

### 18. Theil-Sen Regression

Validates `TheilSenRegressor` against `sklearn.linear_model.TheilSenRegressor`.

**Algorithm**: For each subsample of `n_features + 1` observations, solve OLS exactly; take the Vardi-Zhang modified Weiszfeld spatial median of the resulting coefficient vectors. Exhaustive enumeration when `C(n, n_subsamples) ≤ max_subpopulation` matches sklearn's deterministic branch.
**Oracle**: scikit-learn 1.9.1.
**Generator**: `validation/python/generate_theil_sen_validation.py`.
**Test file**: `tests/r_validation_theil_sen.rs`.
**Tolerance**: `1e-10` (univariate, exact); `5e-3` (multivariate spatial median, covers Weiszfeld termination).

| Test | Description |
|------|-------------|
| Univariate exhaustive | `n = 30`, 1 feature, outliers injected; identical spatial median to sklearn |
| Multivariate exhaustive | `n = 14`, 2 features, `C(14, 3) = 364 < 10 000` ⇒ deterministic enumeration |

### 19. RANSAC Regression

Validates `RansacRegressor` against `sklearn.linear_model.RANSACRegressor` with `LinearRegression` base estimator.

**Algorithm**: Random subsample → OLS fit → inliers by `|residual| < threshold`; keep subset with most inliers, refit OLS on the consensus set. Uses Fischler–Bolles stop-probability bound to cap `max_trials` dynamically.
**Oracle**: scikit-learn 1.9.1 with a deliberately clean inlier/outlier gap so the consensus set is unique. Both implementations refit OLS on identical inlier sets, so coefficients match to machine precision.
**Generator**: `validation/python/generate_ransac_validation.py`.
**Test file**: `tests/r_validation_ransac.rs`.
**Tolerance**: `1e-9` for coefficients and intercept, exact match on inlier mask.

| Test | Description |
|------|-------------|
| Univariate | `n = 65` (50 inliers + 15 outliers), residual_threshold = 0.5 |
| Multivariate | `n = 100`, `p = 2`, 80 inliers / 20 outliers, residual_threshold = 0.3 |

### 20. Passive-Aggressive Regression

Validates `PassiveAggressiveRegressor` (online learning, PA-I and PA-II) against `sklearn.linear_model.PassiveAggressiveRegressor`.

**Algorithm**: For each sample, leave weights unchanged if epsilon-insensitive loss is zero; otherwise step `τ` such that the constraint is exactly satisfied (PA-I clamps to `C`; PA-II uses squared loss). `||x||²` is the bare feature norm (not augmented with `1` for the bias), matching sklearn's `_sgd_fast.pyx`. Multi-epoch `fit` uses sklearn's `best_loss` / `no_improvement_count` early-stopping criterion (5 epochs without `tol*n` improvement).
**Oracle**: scikit-learn 1.9.1 with `shuffle=False` so the per-epoch traversal order is identical and the algorithm is fully deterministic.
**Generator**: `validation/python/generate_pa_validation.py`.
**Test file**: `tests/r_validation_passive_aggressive.rs`.
**Tolerance**: `2e-2` for coefficients and intercept.

| Test | Description |
|------|-------------|
| PA-I univariate | `n = 100`, epsilon-insensitive loss, C = 1.0, ε = 0.1 |
| PA-I multivariate | `n = 80`, `p = 3`, epsilon-insensitive |
| PA-II multivariate | `n = 100`, `p = 2`, squared epsilon-insensitive, C = 0.5 |
| One online pass | `n = 60`, `p = 2`, PA-I and PA-II: `max_iter(1)` without shuffling and the per-row `partial_fit` stream both equal sklearn's `partial_fit` to `1e-10` |

### 21. LARS and LassoLars

Validates `LarsRegressor` (plain LARS) and the Lasso variant against `sklearn.linear_model.Lars` and `LassoLars`.

**Algorithm**: Efron–Hastie–Johnstone–Tibshirani LARS (2004). At each step adds the most-correlated predictor, walks the equiangular direction, and chooses step size by the joining condition (LARS) or by the joining/dropping condition (LassoLars). For `LassoLars` the returned coefficients are linearly interpolated between path knots so the result corresponds to exactly the requested `alpha` (matches sklearn's `lasso_path` convention).
**Oracle**: scikit-learn 1.9.1.
**Generator**: `validation/python/generate_lars_validation.py`.
**Test file**: `tests/r_validation_lars.rs`.
**Tolerance**: `1e-6` for plain LARS (deterministic linear algebra); `5e-3` for `LassoLars` (path-interpolation precision).

| Test | Description |
|------|-------------|
| LARS full path | `n = 60`, `p = 4`, all coefficients reach OLS (= unregularised OLS) |
| LARS and LassoLars without an intercept | `n = p = 3`, all predictors active on the last segment (#334), coefficient tolerance `1e-12` |
| LARS truncated | `n = 80`, `p = 6`, `n_nonzero_coefs = 2` (two-step path) |
| LassoLars | `n = 100`, `p = 8`, `alpha = 0.1` with sklearn-style `(1/2n)` parametrisation |

### 22. BayesianRidge

Validates `BayesianRidge` against `sklearn.linear_model.BayesianRidge`.

**Algorithm**: SVD-based evidence maximisation (MacKay 1992 / Tipping 2001). Jointly updates noise precision α and weight precision λ via closed-form gamma-prior updates of `γ = Σ s² / (αs² + λ)`, sklearn's initialisation (`α = 1 / (var(y) + eps)`), convergence test (`Σ_j |β_new − β_old| < tol` from the second iteration) and final refit with the converged α, λ. Posterior covariance `Σ = (λI + αXᵀX)⁻¹`; posterior predictive SD `sqrt((x − x̄)ᵀΣ(x − x̄) + 1/α)`.
**Oracle**: scikit-learn 1.9.1 with default gamma-prior shapes `α₁ = α₂ = λ₁ = λ₂ = 1e-6`.
**Generator**: `validation/python/generate_bayesian_validation.py`.
**Test file**: `tests/r_validation_bayesian.rs`.
**Tolerance**: `1e-8` (relative) for coefficients, intercept, α, λ, `sigma_`, predictions and `predict(return_std=True)`; `n_iter_` exact; `1e-6` on the log marginal likelihood (sklearn scores it with the last loop iteration's coefficients).

| Test | Description |
|------|-------------|
| BayesianRidge defaults | `n = 100`, `p = 4`, `α ≈ 25.3`, `λ ≈ 0.6` |
| More features than rows | `n = 8`, `p = 12` |
| No intercept | `n = 40`, `p = 3`, `fit_intercept = False` |
| Intervals | Gaussian credible bounds from the predictive SD (prediction) and without `1/α` (confidence) |

### 23. ARD Regression

Validates `ArdRegression` against `sklearn.linear_model.ARDRegression`.

**Algorithm**: ARD prior with per-feature precisions `λ_j`. Per-iteration: Cholesky on `αX'X + diag(λ)` for the subset of un-pruned features; update γ_j and λ_j; prune features with `λ_j ≥ threshold_lambda`; final refit with the converged α, λ, as sklearn.
**Oracle**: scikit-learn 1.9.1.
**Generator**: `validation/python/generate_bayesian_validation.py`.
**Test file**: `tests/r_validation_bayesian.rs`.
**Tolerance**: `1e-8` (relative) for coefficients, intercept, α, `sigma_`, predictions and `predict(return_std=True)`; `1e-6` on λ; kept features and `n_iter_` exact.

| Test | Description |
|------|-------------|
| Sparse recovery | `n = 120`, `p = 6`, two features pruned (true β = 0) |

### 24. GLMM (random intercept, random slopes, crossed / nested factors)

Validates `GlmmRegressor` — a generalized linear mixed model with a random
intercept and optional random slopes over a single grouping factor, and crossed
/ nested random-intercept factors, `g(μ_ij) = x_ij'β + z_ij'b_j`,
`b_j ~ N(0, Σ)` with unstructured `Σ` — against R's `lme4`.

**Algorithm**: profiled-deviance formulation of `lme4` (Bates, Mächler, Bolker &
Walker, *Fitting Linear Mixed-Effects Models Using lme4*, JSS 2015). The random
effects are `b = Λ_θ u` with a `q×q` lower-triangular relative-covariance factor
`T(θ)` per group, so `Σ = σ²·T Tᵀ`. For a single random intercept (`q = 1`) the
ratio `θ = σ_b/σ` is profiled by golden-section search; with random slopes
(`q > 1`) the `q(q+1)/2` entries of `T` are profiled by Nelder–Mead; with several
crossed / nested factors one ratio `θ_f` per factor is profiled by Nelder–Mead.
The single-factor random block is eliminated by a per-group Schur complement; the
crossed case uses a dense combined solve over all random levels (the block is no
longer block-diagonal). The Gaussian case is solved as an exact profiled-REML
linear mixed model; the Poisson and binomial cases use Laplace-approximate PIRLS
with the fixed effects in the penalized conditional mode, which corresponds to
`glmer(nAGQ = 0)`.

**Oracle**: `lme4::lmer(REML = TRUE)` (Gaussian) and `lme4::glmer(nAGQ = 0)`
(Poisson, binomial).
**Generator**: `tests/r_scripts/generate_glmm_validation.R` (random-slope
scenario also uses `MASS::mvrnorm`).
**Test file**: `tests/r_validation_glmm.rs`.
**Tolerance**: `2e-3` for the Gaussian LMM (fixed effects, σ, random SDs,
intercept–slope correlation, per-group BLUPs, log-likelihood — matches `lmer` to
~5–6 digits; the tolerance covers the golden-section / Nelder–Mead resolution);
`1e-2` for the Poisson/binomial GLMM (fixed effects and σ_b vs `glmer(nAGQ = 0)`,
covering the PIRLS convergence threshold).

Beyond the point estimates, the suite checks **fixed-effect standard errors**
(vs `sqrt(diag(vcov(m)))`), **per-group / per-factor BLUPs** (vs `ranef(m)`), and
the **log-likelihood**, and exercises the **ML** path, an **unbalanced** panel, a
**boundary** (singular, variance → 0) fit, a **no-intercept** model, and
**determinism**.

| Test | Description |
|------|-------------|
| Gaussian LMM, 1 covariate | `n = 80`, `J = 8`; `y ~ x + (1\|g)`, REML. fixef, σ, σ_b, all 8 BLUPs, logLik, SEs |
| Gaussian LMM, 2 covariates | `n = 72`, `J = 6`; `y ~ x1 + x2 + (1\|g)`, REML |
| Gaussian LMM, random slope | `n = 120`, `J = 10`; `y ~ x + (x\|g)`, REML. fixef, σ, sd(int), sd(slope), corr, SEs, per-group intercept+slope BLUPs |
| Gaussian LMM, crossed | `n = 120`, `6 × 5` crossed; `y ~ x + (1\|a) + (1\|b)`, REML. fixef, σ, sd(a), sd(b), logLik, SEs, per-factor BLUPs |
| Gaussian LMM, nested | `n = 120`, `5 × 4`; `y ~ x + (1\|a/b)`, REML. fixef, σ, sd(a), sd(a:b), SEs, per-factor BLUPs |
| Gaussian LMM, ML | `y ~ x + (1\|g)`, `REML = FALSE`. fixef, σ, σ_b, ML logLik |
| Gaussian LMM, unbalanced | groups of size 2–14; fixef, σ, σ_b, SEs |
| Gaussian LMM, boundary | zero group variance ⇒ `lme4` singular fit; θ → 0, collapses to OLS |
| Gaussian LMM, no intercept | `y ~ 0 + x + (1\|g)`; slope, σ, σ_b, SE |
| Poisson GLMM | `n = 80`, `J = 8`; `y ~ x + (1\|g)`, `nAGQ = 0`. fixef, σ_b, SEs, BLUPs |
| Poisson GLMM, 2 covariates | `n = 96`, `J = 8`; `y ~ x1 + x2 + (1\|g)`, `nAGQ = 0`. fixef (3), σ_b, SEs (3) |
| Binomial GLMM | `n = 120`, `J = 10`; `y ~ x + (1\|g)`, `nAGQ = 0`. fixef, σ_b, SEs, BLUPs |
| `predict_fixed` | population-level `Xβ` vs `predict(m, re.form = NA)` on scenario 1 |
| Determinism | same input ⇒ bitwise-identical fixef / σ_b / deviance |

The `GlmmRegressor` unit tests additionally cover error paths (dimension
mismatch, out-of-range random-slope column, single group / factor, empty factor
list) and that `fit_crossed` with one factor equals `fit`.

#### 24b. GLMM families, offsets, crossed random slopes (#29)

**Criterion**: lme4's `nAGQ = 0` Laplace criterion `ldL2 + ‖u‖² + family$aic`.
Negative binomial uses `−2 Σ log dnbinom`; with θ unknown, θ maximises the
profiled log-likelihood over `log θ` (golden section), as `glmer.nb`. Gamma and
Tweedie use the family log-density at dispersion `deviance / n` plus 2 (R's
`Gamma()$aic`), `σ = sqrt(pwrss / n)` scales the fixed-effect SEs, and the
random-effect SDs are unscaled (lme4's `VarCorr` for GLMMs). Crossed fits with
random slopes use `ZΛ_θ` with a block-diagonal `Λ_θ` of per-factor `T_f`.

**Oracle**: `glmer.nb(nAGQ = 0)`, `glmer(negative.binomial(2))`,
`glmer(Gamma(link = "log"))`, `lmer`/`glmer` with `offset()`, `lmer` and Poisson
`glmer` for `(x|a) + (1|b)`, Gamma `glmer` for `(1|a) + (1|b)`. **Tweedie**: no
lme4 family exists and `glmmTMB` is a different estimator (ML dispersion), so
the reference is `glmer` with `statmod::tweedie(1.5, link.power = 0)` whose
`aic` is the series density `tweedie::dtweedie` at dispersion `deviance / n`
(+2) — the same criterion the Rust solver implements.
**Generator**: `tests/r_scripts/generate_glmm_families_validation.R`.
**Test file**: `tests/r_validation_glmm_families.rs`.
**Tolerance**: `2e-4` scaled (`2e-3` for crossed slopes and NB with estimated θ)
on fixed effects, SEs, σ, random SDs / correlation, BLUPs and logLik. Observed
agreement is ~1e-5–5e-5; NB θ agrees to 2.6e-4 (glmer.nb's `optimize`).

**Scope note**: the default `glmer(nAGQ = 1)` joint `(θ, β)` refinement is a
follow-up beyond the estimators validated here.

#### 24c. Intercept inference, linear logLik/AIC/BIC, `augment` (#66)

Generator `tests/r_scripts/generate_m1a_validation.R`, test `tests/r_validation_m1a.rs` (R 4.6.1, MASS 7.3-65, broom 1.0.13; GLMs refitted with `glm.control(epsilon = 1e-14)` so R's own convergence does not limit the comparison).

| Model (data) | Compared | R | Tolerance |
|---|---|---|---|
| OLS `mpg ~ wt + hp` (mtcars), no-intercept variant | full coefficient table incl. intercept (est, SE, t, p, `confint`), `logLik`/`AIC`/`BIC` | `summary.lm`, `confint`, `logLik`, `AIC`, `BIC`, `broom::glance` | 1e-8 |
| WLS, weights `1/cyl` | same | same | 1e-8 |
| Ridge λ = 0 | `logLik`/`AIC`/`BIC`, intercept SE | `lm` | 1e-8 |
| Binomial logit / probit `vs ~ mpg` | full table incl. intercept, Wald CI | `summary.glm`, `confint.default` | 1e-6 |
| Poisson `carb ~ wt + hp`, Gamma(log) `mpg ~ wt + hp` (t on residual df), NB `breaks ~ wool + tension` (warpbreaks) | full table incl. intercept | `summary.glm`, `MASS::glm.nb` | 1e-6 |
| `diagnostics::augment` on OLS, WLS, binomial, Poisson, Gamma, NB | fitted, residual (response / deviance / Pearson), `rstandard` (deviance and Pearson), `rstudent`, `hatvalues`, `cooks.distance`, `dffits` | stats 4.6 (cross-checked with `influence.measures`, `broom::augment`) | 1e-8 / 1e-6 |

The probit comparison exposed an inaccurate normal CDF (Abramowitz-Stegun erf, 1.5e-7) and a mistyped AS 241 coefficient in the probit link; both now use `statrs` `erfc` / `erfc_inv`.

#### 24d. GLMM inference: vcov, Satterthwaite df, BLUP SEs, fitted values (#89)

**Oracle**: `lme4` 2.0.1, `lmerTest` 3.2.1 and `broom.mixed` 0.2.9.7. The references are fitted with tight
tolerances (`nloptwrap` with `xtol_abs = 1e-12`, `ftol_abs = 1e-14`; glmer
`tolPwrss = 1e-12`): with glmer's default `tolPwrss = 1e-7` the `nAGQ = 0`
deviance is noisy enough to move θ, and with it the SEs, by about 1%.
**Generator**: `tests/r_scripts/generate_glmm_satterthwaite_validation.R`
(reads the data of `glmm_validation.rs` and `glmm_families_validation.rs`).
**Test file**: `tests/issue89_glmm_inference.rs`.

| Quantity | Oracle | Tolerance (relative) |
|----------|--------|----------------------|
| `vcov()` | `vcov(m)` | `1e-6` (NB with θ estimated: `1e-4`) |
| `satterthwaite_df()`, `inference(Satterthwaite)` p and 95% interval | `lmerTest::contest1D(as_lmerModLmerTest(m), e_j, confint = TRUE)` | df `1e-5` (agree to ~1e-6), p `1e-6`, bounds `1e-7` |
| `random_effects_se_matrix()`, `factor_random_effects_se_matrix(f)` | `sqrt(diag(attr(ranef(m, condVar = TRUE)[[f]], "postVar")))` | `1e-6` (NB: `1e-4`) |
| `random_effects_conf_int(0.95)`, `factor_random_effects_conf_int(f, 0.95)` | `broom.mixed::tidy(m, effects = "ran_vals", conf.int = TRUE)` | `1e-6` |
| `fitted_values()`, `fitted_population()`, `pearson_residuals()`, `residuals()` | `fitted(m)`, `predict(m, re.form = NA, type = "response")`, `residuals(m, type = "pearson")` | `1e-6` (Gamma `1e-5`, NB `1e-3`) |
| `df_residual()` | `df.residual(m)` | exact |

Scenarios: Gaussian `(1|g)` REML and ML, two covariates, unbalanced, no
intercept, with an offset, `(x|g)`, `(1|a) + (1|b)`, `(x|a) + (1|b)`; Poisson,
binomial, negative binomial (θ estimated), Gamma, Poisson with an offset, and
Poisson `(x|a) + (1|b)`, all `nAGQ = 0`.

The Satterthwaite df follow lmerTest: the Hessian of the REML / ML deviance in
`(θ, σ)` and the Jacobian of `vcov(β)` in `θ` by Richardson-extrapolated
central differences (as `numDeriv`), the Hessian inverted through its eigen
decomposition (eigenvalues ≤ 1e-8 dropped). Multi-parameter θ (random slopes,
crossed factors) is now polished by finite-difference Newton steps after
Nelder–Mead, so it reaches the optimum to the precision of the deviance
rather than the square root of the simplex tolerance.

### 25. LOWESS

Validates `solvers::lowess::lowess` against R's `stats::lowess`.

**Algorithm**: A port of R's `clowess`: local linear fits with tricube weights over the `f·n` nearest neighbours, `iter` robustifying passes with bisquare weights scaled by six times the median absolute residual, and linear interpolation between points closer than `delta` (default 1% of the range of `x`). The result is the smoothed curve at the sorted `x` values plus the sort permutation.
**Oracle**: R `stats::lowess`.
**Generator**: `tests/r_scripts/generate_lowess_validation.R`.
**Test file**: `tests/r_validation_lowess.rs`.
**Tolerance**: `1e-10` (relative) for the fitted values; sorted `x` exact.

| Test | Description |
|------|-------------|
| Defaults | noisy sine on unsorted `x`, `f = 2/3`, `iter = 3` |
| Small span | `f = 0.2`, `iter = 0` |
| Outliers | linear trend with three outliers, `f = 0.5`, `iter = 4` |
| Ties | repeated `x` values, `delta = 0` |
| Interpolation | `delta = 5` on `x` in [0, 100] |
| Three points | `n = 3`, `f = 1` |

### 26. lmDynamic

Validates `LmDynamicRegressor` (normal distribution) against `greybox::lmDynamic(data, ic, bruteforce = TRUE, lowess, f)`.

**Algorithm**: All `2^p` regressor subsets (the intercept-only model first) fitted by least squares; pointwise information criteria `2k − 2·n·ℓ_t` (+ AICc correction / `ln(n)·k` for BIC) with `ℓ_t` the normal log-density of the residual at `σ̂² = RSS / (n − k)`; Akaike-type weights per observation; optional smoothing of the weights' logits over time with R's `lowess(f)` and row renormalisation; per-observation coefficients as weighted sums of the candidates' coefficients.
**Oracle**: greybox 2.0.9 on R 4.6.1.
**Generator**: `tests/r_scripts/generate_lm_dynamic_validation.R`.
**Test file**: `tests/r_validation_lm_dynamic.rs`.
**Tolerance**: `1e-8` for the (smoothed) weights, the dynamic and mean coefficients and the combined log-likelihood.

| Test | Description |
|------|-------------|
| No smoothing | step change in one effect, `n = 30`, `p = 2`, AICc |
| AIC, `f = 0.5` | noisier step change |
| BIC, `f = 0.3` | `n = 50`, `p = 3` |
| AICc, `f = 0.9` | `n = 50`, `p = 3` |

## Validation Inventory

Every reference generator below feeds at least one Rust integration test, and every such test (or its fixture) names its generator. 114 generators feed 114 test files (678 `#[test]` functions); 18 further test files (68 tests) carry their R / sklearn reference values inline, with the R call in the test's comments. R scripts print Rust `const`s to stdout (pasted into the test, or redirected to `tests/fixtures/*.rs`); the Python scripts write `tests/fixtures/*_validation.rs` (see [Regenerate Python references](#regenerate-python-sklearn-references)). Package versions are those installed when the reference was generated; the R versions are recorded in the test headers.

### Generators and their tests

| Test file(s) | Generator | Reference |
|---|---|---|
| `covariance_012.rs` | `tests/r_scripts/generate_covariance_012_validation.R` | numDeriv, rms, sandwich, survival |
| `cv_splits_validation.rs` | `validation/python/generate_cv_splits_validation.py` | sklearn |
| `issue189_190_glm_dispersion_null_deviance.rs` | `tests/r_scripts/generate_glm_null_deviance_validation.R` | MASS |
| `issue191_bls.rs` | `tests/r_scripts/generate_bls_validation.R` | bvls, nnls, quadprog |
| `issue192_glm_aliasing.rs` | `tests/r_scripts/generate_glm_aliasing_validation.R` | MASS, statmod |
| `issue193_binomial_loglik.rs` | `tests/r_scripts/generate_binomial_loglik_validation.R` | stats |
| `issue194_l2_logistic_se.rs` | `tests/r_scripts/generate_l2_logistic_validation.R` | rms |
| `issue195_wls_zero_weights.rs` | `tests/r_scripts/generate_wls_zero_weights_validation.R` | stats |
| `issue196_gvif.rs` | `tests/r_scripts/generate_vif_validation.R` | car |
| `issue197_glm_residuals.rs` | `tests/r_scripts/generate_glm_residuals_validation.R` | MASS, statmod |
| `issue198_pls.rs` | `tests/r_scripts/generate_pls_explvar_validation.R` | pls |
| `issue199_quantile_loss.rs` | `tests/r_scripts/generate_quantile_loss_validation.R` | quantreg |
| `issue200_pvalue_underflow.rs` | `tests/r_scripts/generate_pvalue_underflow_validation.R` | nlme, sandwich |
| `issue201_alm_vcov.rs` | `tests/r_scripts/generate_alm_vcov_validation.R` | greybox |
| `issue202_alm_ic.rs` | `tests/r_scripts/generate_alm_ic_validation.R` | greybox |
| `issue203_aid_ic.rs` | `tests/r_scripts/generate_aid_ic_validation.R` | greybox |
| `issue204_lowess_smooth.rs` | `tests/r_scripts/generate_lowess_smooth_validation.R` | stats |
| `issue205_na_exclude.rs` | `tests/r_scripts/generate_na_exclude_validation.R` | stats |
| `issue206_glm_default_tolerance.rs` | `tests/r_scripts/generate_glm_default_tolerance_validation.R` | stats |
| `issue207_bkw.rs` | `tests/r_scripts/generate_bkw_validation.R` | olsrr |
| `issue208_cox_concordance.rs` | `tests/r_scripts/generate_cox_concordance_validation.R` | survival |
| `issue210_theil_sen.rs` | `validation/python/generate_theil_sen_210_validation.py` | sklearn |
| `issue51_glmm_inference.rs` | `tests/r_scripts/generate_glmm_inference_validation.R` | lme4 |
| `issue51_glmm_inference.rs`<br>`issue89_glmm_inference.rs`<br>`r_validation_glmm.rs` | `tests/r_scripts/generate_glmm_validation.R` | MASS, lme4 |
| `issue64_lm_aliasing.rs` | `tests/r_scripts/issue64_lm_aliasing.R` | stats |
| `issue89_glmm_inference.rs`<br>`r_validation_glmm_families.rs` | `tests/r_scripts/generate_glmm_families_validation.R` | MASS, lme4, statmod, tweedie |
| `issue89_glmm_inference.rs` | `tests/r_scripts/generate_glmm_satterthwaite_validation.R` | lme4 |
| `issue92_theil_sen_inference.rs` | `tests/r_scripts/generate_theil_sen_ci_validation.R` | stats |
| `r_validation_210_part1.rs` | `tests/r_scripts/generate_validation_210_part1.R` | Iso, statmod |
| `r_validation_210_part10.rs` | `tests/r_scripts/generate_validation_210_part10.R` | rms |
| `r_validation_210_part13.rs` | `tests/r_scripts/generate_validation_210_part13.R` | glmnet, statmod |
| `r_validation_210_part14.rs` | `tests/r_scripts/generate_validation_210_part14.R` | greybox |
| `r_validation_210_part15.rs` | `tests/r_scripts/generate_validation_210_part15.R` | greybox |
| `r_validation_210_part17.rs` | `tests/r_scripts/generate_validation_210_part17.R` | greybox |
| `r_validation_210_part2.rs` | `tests/r_scripts/generate_validation_210_part2.R` | rms, survival |
| `r_validation_210_part5.rs` | `tests/r_scripts/generate_validation_210_part5.R` | MASS, glmnet, statmod |
| `r_validation_210_part6.rs` | `tests/r_scripts/generate_validation_210_part6.R` | MASS, survival |
| `r_validation_accuracy.rs` | `tests/r_scripts/generate_accuracy_validation.R` | Hmisc, rms, survival |
| `r_validation_aid.rs` | `tests/r_scripts/generate_aid_validation.R` | greybox |
| `r_validation_alm.rs` | `tests/r_scripts/generate_alm_validation.R` | greybox, statmod |
| `r_validation_alm_extended.rs` | `tests/r_scripts/generate_alm_validation_extended.R` | greybox, statmod |
| `r_validation_alm_greybox_parity.rs` | `tests/r_scripts/generate_alm_greybox_parity.R` | greybox |
| `r_validation_alm_loss.rs` | `tests/r_scripts/generate_alm_loss_validation.R` | greybox |
| `r_validation_anova.rs` | `tests/r_scripts/generate_anova_validation.R` | rms |
| `r_validation_anova_table.rs` | `tests/r_scripts/generate_anova_table_validation.R` | car |
| `r_validation_approx_loo_glm.rs` | `tests/r_scripts/generate_approx_loo_glm_validation.R` | stats |
| `r_validation_approximation.rs` | `tests/r_scripts/generate_approximation_validation.R` | rms |
| `r_validation_areg.rs` | `tests/r_scripts/generate_areg_validation.R` | Hmisc |
| `r_validation_aregimpute.rs` | `tests/r_scripts/generate_aregimpute_validation.R` | Hmisc |
| `r_validation_augment_penalized_glm.rs` | `tests/r_scripts/generate_augment_penalized_glm_validation.R` | MASS, statmod |
| `r_validation_bayesian.rs` | `validation/python/generate_bayesian_validation.py` | scipy, sklearn |
| `r_validation_bootcov.rs` | `tests/r_scripts/generate_bootcov_validation.R` | rms |
| `r_validation_calibrate_cph.rs` | `tests/r_scripts/generate_calibrate_cph_validation.R` | rms |
| `r_validation_cluster.rs` | `tests/r_scripts/generate_cluster_validation.R` | rms, sandwich, survival |
| `r_validation_continuation_ratio.rs` | `tests/r_scripts/generate_continuation_ratio_validation.R` | rms |
| `r_validation_cox.rs` | `tests/r_scripts/generate_cox_validation.R` | rms, survival |
| `r_validation_coxdiag.rs` | `tests/r_scripts/generate_coxdiag_validation.R` | survival |
| `r_validation_cv_mae.rs` | `tests/r_scripts/generate_cv_mae_validation.R` | glmnet |
| `r_validation_eb_shrink.rs` | `tests/r_scripts/generate_eb_shrink_validation.R` | metafor |
| `r_validation_effects.rs` | `tests/r_scripts/generate_effects_validation.R` | rms |
| `r_validation_fastbw.rs` | `tests/r_scripts/generate_fastbw_validation.R` | rms |
| `r_validation_gamma.rs` | `tests/r_scripts/generate_gamma_validation.R` | stats |
| `r_validation_glm.rs` | `tests/r_scripts/generate_glm_validation.R` | MASS, statmod |
| `r_validation_glm_tight.rs` | `tests/r_scripts/generate_glm_tight_validation.R` | MASS |
| `r_validation_glm_vcov.rs` | `tests/r_scripts/generate_glm_vcov_validation.R` | MASS, statmod |
| `r_validation_glmm_nagq.rs` | `tests/r_scripts/generate_glmm_nagq_validation.R` | lme4 |
| `r_validation_gls.rs` | `tests/r_scripts/generate_gls_validation.R` | nlme |
| `r_validation_gls_210.rs` | `tests/r_scripts/generate_gls_validation_210.R` | nlme |
| `r_validation_hetero.rs` | `tests/r_scripts/generate_hetero_validation.R` | lmtest |
| `r_validation_huber.rs` | `tests/r_scripts/generate_huber_validation.R` | MASS |
| `r_validation_isotonic.rs` | `tests/r_scripts/generate_isotonic_validation.R` | stats |
| `r_validation_lars.rs` | `validation/python/generate_lars_validation.py` | sklearn |
| `r_validation_lars_path.rs` | `tests/r_scripts/generate_lars_path_validation.R` | lars |
| `issue334_lars_wide.rs` | optimality (KKT) conditions; knots of `lars::lars` in the test | lars |
| `r_validation_likelihood.rs` | `tests/r_scripts/generate_likelihood_validation.R` | statmod |
| `r_validation_lm_dynamic.rs` | `tests/r_scripts/generate_lm_dynamic_validation.R` | greybox |
| `r_validation_logistic.rs` | `tests/r_scripts/generate_logistic_validation.R` | stats |
| `r_validation_loo_press.rs` | `tests/r_scripts/generate_loo_press_validation.R` | stats |
| `r_validation_lowess.rs` | `tests/r_scripts/generate_lowess_validation.R` | stats |
| `r_validation_m1a.rs` | `tests/r_scripts/generate_m1a_validation.R` | MASS, broom |
| `r_validation_mediation.rs` | `tests/r_scripts/generate_mediation_validation.R` | stats |
| `r_validation_nested_f.rs` | `tests/r_scripts/generate_nested_f_validation.R` | stats |
| `r_validation_nomogram.rs` | `tests/r_scripts/generate_nomogram_validation.R` | rms |
| `r_validation_ols_pivot.rs` | `tests/r_scripts/generate_ols_pivot_validation.R` | stats |
| `r_validation_ordinal.rs` | `tests/r_scripts/generate_ordinal_validation.R` | MASS, rms |
| `r_validation_ordinal_penalty.rs` | `tests/r_scripts/generate_ordinal_penalty_validation.R` | rms |
| `r_validation_passive_aggressive.rs` | `validation/python/generate_pa_validation.py` | sklearn |
| `r_validation_pca.rs` | `tests/r_scripts/generate_pca_validation.R` | stats |
| `r_validation_penalized_glm_aft.rs` | `tests/r_scripts/penalized_glm_aft_reference.R` | MASS, survival |
| `r_validation_pentrace.rs` | `tests/r_scripts/generate_pentrace_validation.R` | rms |
| `r_validation_pls.rs` | `tests/r_scripts/generate_pls_validation.R` | pls |
| `r_validation_po_diagnostics.rs` | `tests/r_scripts/generate_po_diagnostics_validation.R` | numDeriv, rms |
| `r_validation_pool.rs` | `tests/r_scripts/generate_pool_validation.R` | Hmisc, rms |
| `r_validation_predict_se.rs` | `tests/r_scripts/generate_predict_se_validation.R` | MASS, car, lmtest, survival |
| `r_validation_pspline.rs` | `tests/r_scripts/generate_pspline_validation.R` | mgcv |
| `r_validation_quantile.rs` | `tests/r_scripts/generate_quantile_validation.R` | quantreg |
| `r_validation_quantile_extended.rs` | `tests/r_scripts/generate_quantile_extended_validation.R` | quantreg |
| `r_validation_quantile_inference.rs` | `tests/r_scripts/generate_quantile_inference_validation.R` | quantreg |
| `r_validation_quantile_orm.rs` | `tests/r_scripts/generate_quantile_orm_validation.R` | rms |
| `r_validation_quantile_predict_interval.rs` | `tests/r_scripts/generate_quantile_predict_interval_validation.R` | quantreg |
| `r_validation_ransac.rs` | `validation/python/generate_ransac_validation.py` | sklearn |
| `r_validation_rcs.rs` | `tests/r_scripts/generate_rcs_validation.R` | Hmisc, rms |
| `r_validation_reduction.rs` | `tests/r_scripts/generate_reduction_validation.R` | Hmisc |
| `r_validation_redun.rs` | `tests/r_scripts/generate_redun_validation.R` | Hmisc |
| `r_validation_reg_path.rs` | `tests/r_scripts/generate_reg_path_validation.R` | grpreg |
| `r_validation_regression.rs` | `tests/r_scripts/generate_regression_validation.R` | glmnet, statmod |
| `r_validation_regression_tight.rs` | `tests/r_scripts/generate_regression_tight_validation.R` | glmnet, statmod |
| `r_validation_simultaneous.rs` | `tests/r_scripts/generate_simultaneous_validation.R` | multcomp, rms |
| `r_validation_survfit_robust.rs` | `tests/r_scripts/generate_survfit_robust_validation.R` | survival |
| `r_validation_survival.rs` | `tests/r_scripts/generate_survival_validation.R` | survival |
| `r_validation_theil_sen.rs` | `validation/python/generate_theil_sen_validation.py` | sklearn |
| `r_validation_tight.rs` | `tests/r_scripts/generate_tight_validation.R` | MASS, lmtest, quantreg, sandwich |
| `r_validation_transcan.rs` | `tests/r_scripts/generate_transcan_validation.R` | Hmisc |
| `r_validation_transform.rs` | `tests/r_scripts/generate_transform_validation.R` | Hmisc, MASS |
| `r_validation_validate.rs` | `tests/r_scripts/generate_validate_validation.R` | rms |
| `validation_tests.rs` | `validation/generate_validation_data.R` | MASS, glmnet |

### Tests with inline references

| Test file | Reference |
|---|---|
| `issue122_sufficient_stats.rs` | stats (lm) |
| `issue187_elastic_net_cd.rs` | glmnet |
| `issue210_ransac_ties.rs` | sklearn |
| `issue35_ransac.rs` | stats (lm), sklearn |
| `issue36_huber_inference.rs` | MASS (rlm) |
| `issue37_ridge_inference.rs` | stats, MASS (closed-form ridge) |
| `issue38_no_intercept_r2.rs` | stats (lm) |
| `issue39_constant_column_no_intercept.rs` | stats (lm) |
| `issue40_ridge_prediction_interval.rs` | stats, MASS (closed-form ridge) |
| `issue41_ols_loglik.rs` | stats (logLik) |
| `issue42_glmm_loglik.rs` | lme4 |
| `issue43_gamma_dispersion.rs` | stats (glm) |
| `issue49_negbin_se.rs` | MASS (glm.nb) |
| `issue50_theil_sen_collinear.rs` | stats (lm) |
| `issue65_lars_fit_stats.rs` | stats (lm) |
| `issue72_glm_nb_tweedie_perf.rs` | MASS (glm.nb), statmod |
| `r_validation_hc.rs` | sandwich |
| `r_validation_intervals.rs` | stats (lm, glm, predict) |

### JS / WASM bindings

`js/tests/r-validation.test.ts` (#210) and `js/tests/weights-offsets-na.test.ts` (#258) run the WASM build against reference values copied from the Rust validation into `js/tests/references.ts`: `glm` fits from `tests/r_validation_glm_tight.rs` (binomial, Gamma), Poisson / Gamma / Tweedie (p = 1) / negative binomial offsets, binomial prior and case weights (AIC / BIC), OLS and Poisson `na.exclude` residuals and fitted values, and sklearn's Theil–Sen from `tests/fixtures/theil_sen_validation.rs`. The other `js/tests/*.test.ts` check the bindings' behaviour, not reference numbers.

### Ignored tests

- `tests/issue92_theil_sen_inference.rs::coverage_simulation` and `tests/large_n_tests.rs` — a coverage simulation and a slow large-n test (`cargo test --release -- --ignored`), not reference comparisons.

## Test Coverage

The table below is the original per-estimator summary; the [inventory](#validation-inventory) lists every file.

| Category | Tests | Tolerance |
|----------|-------|-----------|
| OLS | 15+ | 1e-8 |
| WLS | 5+ | 0.01 |
| Ridge | 10+ | 0.01 |
| Elastic Net | 5+ | 0.2 |
| RLS | 10+ | 0.01-0.1 |
| BLS/NNLS | 5+ | 0.1 |
| Poisson GLM | 15+ | 0.01 |
| Binomial GLM | 10+ | 0.1 |
| Tweedie GLM | 10+ | 0.05-0.2 |
| Negative Binomial | 8+ | 0.05 |
| Diagnostics | 10+ | 1e-6 |
| ALM | 21+ | 0.15 |
| AID | 12+ | - |
| Quantile | 39+ | 0.01 |
| Isotonic | 34+ | 1e-6 |
| Stress Tests | 19 | Varies |
| Gamma | 2 | 1e-4 |
| Theil-Sen | 2 | 1e-10 / 5e-3 |
| RANSAC | 2 | 1e-9 |
| Passive-Aggressive | 3 | 2e-2 |
| LARS / LassoLars | 3 | 1e-6 / 5e-3 |
| Bayesian Ridge / ARD | 2 | 5e-3 / 5e-2 |
| GLMM (intercept, slopes, crossed/nested) | 13 | 2e-3 / 1e-2 |
| **Total (all reference comparisons, see [inventory](#validation-inventory))** | **746** | - |

## Reproducibility

The R fixtures written by redirecting a generator (`validation/r_fixtures.txt`)
are regenerated monthly by the `Validation fixtures` workflow
(`.github/workflows/validation.yml`, also runnable by hand) and compared value
by value with the committed files (`validation/compare_fixtures.py`: a value
differs when it moves by more than `1e-8 · (1 + |old|)`, above the last-digit
noise between machines and R patch releases; layout and comment headers are
ignored). `validation/R_VERSIONS.md` records the R
and package versions they were last reproduced with
(`validation/record_r_versions.R`). Locally:

```bash
OUT_DIR=/tmp/fixtures validation/regenerate_r_fixtures.sh
python3 validation/compare_fixtures.py /tmp/fixtures
```


All validation is reproducible through:

1. **Fixed random seeds**: Every R script calls `set.seed` (mostly 42); all Python scripts use `np.random.default_rng(42)` (or another small constant)
2. **Pinned versions**: R packages from CRAN are loaded at the version installed in CI; the Python venv pins `scikit-learn==1.9.1` and `numpy==2.5.4` via `validation/python/requirements.txt`
3. **Version-controlled data**: Reference output stored as Rust `const` arrays in `tests/fixtures/*_validation.rs`
4. **CI/CD verification**: Tests run automatically on every commit
5. **Transparent documentation**: R/Python code embedded in Rust test comments

## Running Validation

### Regenerate R References

```bash
cd validation
Rscript generate_validation_data.R > validation_output.txt
```

For per-estimator R fixtures (Huber, Logistic, Gamma, …):

```bash
Rscript tests/r_scripts/generate_gamma_validation.R    > tests/fixtures/gamma_validation.rs
Rscript tests/r_scripts/generate_huber_validation.R    > tests/fixtures/huber_validation.rs
Rscript tests/r_scripts/generate_logistic_validation.R > tests/fixtures/logistic_validation.rs
Rscript tests/r_scripts/generate_glmm_validation.R     > tests/fixtures/glmm_validation.rs
```

The GLMM generator requires the `lme4` package (`install.packages("lme4")`).

### October 2026 R-validation audit (#187–#210)

The scripts below write their reference values to stdout as Rust `const`s,
which are pasted into the named test file (the test header names its
generator). Each is self-contained (data generated with `set.seed` or taken
verbatim from the existing test); run from the repository root:

```bash
Rscript tests/r_scripts/generate_glm_null_deviance_validation.R   # -> tests/issue189_190_glm_dispersion_null_deviance.rs
Rscript tests/r_scripts/generate_bls_validation.R   # -> tests/issue191_bls.rs
Rscript tests/r_scripts/generate_glm_aliasing_validation.R   # -> tests/issue192_glm_aliasing.rs
Rscript tests/r_scripts/generate_binomial_loglik_validation.R   # -> tests/issue193_binomial_loglik.rs
Rscript tests/r_scripts/generate_l2_logistic_validation.R   # -> tests/issue194_l2_logistic_se.rs
Rscript tests/r_scripts/generate_wls_zero_weights_validation.R   # -> tests/issue195_wls_zero_weights.rs
Rscript tests/r_scripts/generate_vif_validation.R   # -> tests/issue196_gvif.rs
Rscript tests/r_scripts/generate_glm_residuals_validation.R   # -> tests/issue197_glm_residuals.rs
Rscript tests/r_scripts/generate_pls_explvar_validation.R   # -> tests/issue198_pls.rs
Rscript tests/r_scripts/generate_quantile_loss_validation.R   # -> tests/issue199_quantile_loss.rs
Rscript tests/r_scripts/generate_pvalue_underflow_validation.R   # -> tests/issue200_pvalue_underflow.rs
Rscript tests/r_scripts/generate_alm_vcov_validation.R   # -> tests/issue201_alm_vcov.rs
Rscript tests/r_scripts/generate_alm_ic_validation.R   # -> tests/issue202_alm_ic.rs
Rscript tests/r_scripts/generate_aid_ic_validation.R   # -> tests/issue203_aid_ic.rs
Rscript tests/r_scripts/generate_lowess_smooth_validation.R   # -> tests/issue204_lowess_smooth.rs
Rscript tests/r_scripts/generate_na_exclude_validation.R   # -> tests/issue205_na_exclude.rs
Rscript tests/r_scripts/generate_glm_default_tolerance_validation.R   # -> tests/issue206_glm_default_tolerance.rs
Rscript tests/r_scripts/generate_bkw_validation.R   # -> tests/issue207_bkw.rs
Rscript tests/r_scripts/generate_cox_concordance_validation.R   # -> tests/issue208_cox_concordance.rs
Rscript tests/r_scripts/generate_tight_validation.R   # -> tests/r_validation_tight.rs
Rscript tests/r_scripts/generate_glm_tight_validation.R   # -> tests/r_validation_glm_tight.rs
Rscript tests/r_scripts/generate_quantile_predict_interval_validation.R   # -> tests/r_validation_quantile_predict_interval.rs
Rscript tests/r_scripts/generate_regression_tight_validation.R   # -> tests/r_validation_regression_tight.rs
Rscript tests/r_scripts/generate_validation_210_part1.R   # -> tests/r_validation_210_part1.rs
Rscript tests/r_scripts/generate_validation_210_part2.R   # -> tests/r_validation_210_part2.rs
Rscript tests/r_scripts/generate_validation_210_part5.R   # -> tests/r_validation_210_part5.rs
Rscript tests/r_scripts/generate_validation_210_part6.R   # -> tests/r_validation_210_part6.rs
Rscript tests/r_scripts/generate_gls_validation_210.R > tests/fixtures/gls_validation_210.rs
Rscript tests/r_scripts/generate_pspline_validation.R   # -> tests/r_validation_pspline.rs
Rscript tests/r_scripts/generate_validation_210_part10.R   # -> tests/r_validation_210_part10.rs
Rscript tests/r_scripts/generate_validation_210_part13.R   # -> tests/r_validation_210_part13.rs
Rscript tests/r_scripts/generate_validation_210_part14.R   # -> tests/r_validation_210_part14.rs
Rscript tests/r_scripts/generate_validation_210_part15.R   # -> tests/r_validation_210_part15.rs
Rscript tests/r_scripts/generate_validation_210_part17.R   # -> tests/r_validation_210_part17.rs
Rscript tests/r_scripts/generate_cv_mae_validation.R   # -> tests/r_validation_cv_mae.rs
Rscript tests/r_scripts/generate_lars_path_validation.R   # -> tests/r_validation_lars_path.rs
Rscript tests/r_scripts/generate_hetero_validation.R   # -> tests/r_validation_hetero.rs
Rscript tests/r_scripts/generate_alm_loss_validation.R   # -> tests/r_validation_alm_loss.rs
```

Packages beyond base R: `MASS`, `statmod`, `sandwich`, `lmtest`, `quantreg`,
`car`, `olsrr`, `pls`, `nnls`, `bvls`, `quadprog`, `nlme`, `survival`, `rms`,
`greybox`, `Iso`, `lars`. Conventions: GLM references use
`glm.control(epsilon = 1e-15)` (except where aliasing needs `epsilon >= 1e-10`,
see `generate_glm_aliasing_validation.R`); greybox references use tight
`nloptr` tolerances (`xtol_rel = ftol_rel = 1e-14`) because its defaults stop
short of the optimum. The sklearn fixtures (`validation/python/`) print
`.17e` so inputs round-trip.

### Regenerate Python (sklearn) references

One-time environment bootstrap (requires [`uv`](https://github.com/astral-sh/uv)):

```bash
cd validation/python
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Then regenerate any of the sklearn-based fixtures:

```bash
.venv/bin/python generate_theil_sen_validation.py > ../../tests/fixtures/theil_sen_validation.rs
.venv/bin/python generate_theil_sen_210_validation.py > ../../tests/fixtures/theil_sen_210_validation.rs
.venv/bin/python generate_ransac_validation.py    > ../../tests/fixtures/ransac_validation.rs
.venv/bin/python generate_pa_validation.py        > ../../tests/fixtures/pa_validation.rs
.venv/bin/python generate_lars_validation.py      > ../../tests/fixtures/lars_validation.rs
.venv/bin/python generate_bayesian_validation.py  > ../../tests/fixtures/bayesian_validation.rs
```

### Run All Rust Tests

```bash
cargo test
```

### Run Specific Validation Tests

```bash
# OLS validation
cargo test test_ols_simple_vs_r

# GLM validation
cargo test r_validation

# Diagnostic validation
cargo test test_leverage
cargo test test_cooks_distance

# New-in-0.5.5 sklearn-backed validations
cargo test --test r_validation_theil_sen
cargo test --test r_validation_ransac
cargo test --test r_validation_passive_aggressive
cargo test --test r_validation_lars
cargo test --test r_validation_bayesian
```

## Implementation Notes

### Tolerance Choices Explained

The tolerance levels used in validation tests vary significantly across different regression methods. This section explains why certain methods require looser tolerances than others.

#### OLS (Tolerance: 1e-8)

OLS uses a **closed-form solution** via QR decomposition: β = (X'X)⁻¹X'y. Both R and this library use numerically stable QR factorization, producing nearly identical results down to floating-point precision. The only differences arise from minor variations in LAPACK implementations.

#### WLS (Tolerance: 0.01)

While WLS also has a closed-form solution (weighted normal equations), the tolerance is slightly looser because:
- Extreme weight ratios (e.g., 1/x² weights spanning 1.0 to 0.001) can amplify small numerical differences
- R and Rust may handle near-zero weights differently in edge cases
- Standard error calculations involve the weighted residual variance, which accumulates small rounding errors

#### Ridge Regression (Tolerance: 0.01)

Ridge has a closed-form solution: β = (X'X + λI)⁻¹X'y. The moderate tolerance accounts for:
- Different implementations of the regularization term (some add λ to diagonal before inversion, others use SVD)
- **Lambda scaling conventions**: R's `glmnet` uses λ/n scaling by default, while this library uses raw λ. Tests must account for this difference
- Intercept handling: Whether the intercept is penalized affects final coefficients

#### Elastic Net (Tolerance: 0.2)

Elastic Net requires the **largest tolerance** because it uses **coordinate descent optimization**, an iterative algorithm with no closed-form solution:

1. **Algorithm differences**: R's `glmnet` uses a highly optimized coordinate descent with warm starts and active set strategies. This library implements a standard coordinate descent that may converge to slightly different local optima
2. **Convergence criteria**: Different stopping rules (relative vs. absolute tolerance, coefficient change vs. objective function change) lead to different final solutions
3. **Soft-thresholding**: The L1 penalty creates non-smooth optimization landscapes where multiple solutions may be equally valid within numerical precision
4. **Cycling order**: The order in which coordinates are updated can affect the final solution
5. **Initialization**: Different starting points can lead to different convergence paths

Despite these differences, both implementations produce statistically equivalent models with similar predictive performance.

#### Poisson GLM (Tolerance: 0.01 coefficients, 0.1 deviance)

Poisson GLM uses **Iteratively Reweighted Least Squares (IRLS)**, which introduces several sources of numerical variation:

1. **Convergence criteria**: R's `glm()` and this library use different stopping rules
2. **Starting values**: Initial coefficient estimates affect convergence path
3. **Step halving**: Different line search strategies when IRLS overshoots
4. **Link function derivatives**: Small differences in computing the working weights

The deviance tolerance is larger because it accumulates differences across all observations.

#### Binomial GLM (Tolerance: 0.1 coefficients, 0.5 deviance)

Binomial GLM has **larger tolerances** than Poisson because:

1. **Boundary issues**: Probabilities near 0 or 1 require careful numerical handling to avoid log(0)
2. **Separation**: Near-complete separation in data can cause coefficient inflation, handled differently across implementations
3. **Link-specific sensitivity**:
   - **Logit**: Most stable, tolerance ~0.1
   - **Probit**: Involves normal CDF, tolerance ~0.1
   - **Cloglog**: Most numerically sensitive (involves exp(exp(x))), tolerance ~0.5

#### Tweedie GLM (Tolerance: 0.05-0.2)

Tweedie models span multiple distributions with varying numerical stability:

| Variance Power | Distribution | Tolerance | Reason |
|----------------|--------------|-----------|--------|
| p = 1 | Poisson | 0.01 | Well-conditioned |
| p = 2 | Gamma | 0.05 | Log link, moderate sensitivity |
| p = 3 | Inverse Gaussian | 0.1-0.2 | Highly sensitive to outliers |
| 1 < p < 2 | Compound Poisson-Gamma | 0.2 | Complex density, deviance approximations differ |

The deviance calculation for Tweedie distributions involves special functions that may be implemented differently.

#### Negative Binomial GLM (Tolerance: 0.05 coefficients)

Negative binomial requires moderate tolerance due to:

1. **Theta estimation**: The dispersion parameter θ is estimated jointly with coefficients using alternating optimization. R's `glm.nb()` uses profile likelihood while this library uses moment estimation, leading to different θ values
2. **Theta sensitivity**: Small differences in θ propagate to coefficient estimates
3. **Variance function**: V(μ) = μ + μ²/θ means the working weights depend heavily on θ

#### RLS (Tolerance: 0.01-0.1)

Recursive Least Squares is an **online algorithm** that processes data sequentially:

1. **P matrix initialization**: RLS starts with an initial covariance matrix P₀ = δI. The choice of δ affects early estimates and creates differences from batch OLS
2. **Forgetting factor**: With λ < 1, RLS exponentially downweights older observations, intentionally diverging from OLS
3. **Numerical accumulation**: Sequential updates accumulate small rounding errors over many iterations
4. **Convergence behavior**: Even with λ = 1, RLS converges to OLS asymptotically but may not exactly match for finite samples

#### BLS/NNLS (Tolerance: 0.1)

Bounded Least Squares uses **active set methods** to handle inequality constraints:

1. **Active set identification**: Different algorithms may identify slightly different active constraint sets
2. **Degeneracy**: When multiple constraints are nearly active, small numerical differences can change which constraints are binding
3. **R's `nnls` package**: Uses the Lawson-Hanson algorithm; this library uses a similar but not identical implementation
4. **Constraint boundaries**: Solutions on constraint boundaries are sensitive to numerical precision

#### Diagnostics (Tolerance: 1e-6)

Diagnostic statistics use **direct matrix computations** without iteration:
- Leverage: H = X(X'X)⁻¹X' diagonal elements
- Cook's distance: Closed-form using leverage and residuals
- Studentized residuals: Direct formula using MSE and leverage

The tight tolerance reflects that these are deterministic calculations.

#### ALM (Tolerance: 0.15 coefficients, 0.20 log-likelihood)

ALM (Augmented Linear Model) uses a **hybrid optimization approach**:
- **IRLS** (Iteratively Reweighted Least Squares): For standard GLM-like distributions (Normal, Laplace, Poisson, etc.)
- **L-BFGS** (via the basin crate): For distributions with complex likelihood surfaces (FoldedNormal, RectifiedNormal, S, Beta, BoxCoxNormal)

1. **Distribution diversity**: 24 distributions with varying complexity (Normal to BoxCoxNormal)
2. **Optimizer choices**: R's `greybox::alm()` uses `nloptr` (BOBYQA); this library uses IRLS or L-BFGS depending on distribution
3. **Scale estimation**: Different methods for estimating scale parameters (MLE vs method of moments)
4. **Link function handling**: Some distributions use non-canonical links to match R greybox
5. **Extra parameters**: Distributions like GeneralisedNormal and BoxCoxNormal have shape/lambda parameters

**All 24 distributions validated**:
- Core (9): Normal, Laplace, StudentT, Logistic, LogNormal, Poisson, Gamma, Exponential, GeneralisedNormal
- Extended (15): Geometric, LogitNormal, LogLaplace, LogGeneralisedNormal, RectifiedNormal, FoldedNormal, S, Beta, BoxCoxNormal, CumulativeLogistic, CumulativeNormal, LogS, NegativeBinomial, Binomial, InverseGaussian, AsymmetricLaplace

**Key fixes implemented for R compatibility**:
- **Geometric**: Changed from Logit link to Log link, modeling mean λ = (1-p)/p instead of probability p
- **LogitNormal**: Changed from Logit link to Identity link, modeling logit-scale location parameter directly
- **LogLaplace**: Fixed scale estimation and IRLS weights to use log-space residuals
- **LogGeneralisedNormal**: Fixed scale estimation to use log-space residuals, corrected likelihood coefficient
- **RectifiedNormal**: Added L-BFGS optimization for direct likelihood maximization
- **FoldedNormal**: Fixed scale estimation using second-moment method (σ² = E[Y²] - μ²), added multi-start optimization
- **S distribution**: Added starting points with negative intercepts, achieves better LL than R
- **Beta**: Fixed precision parameter estimation using method-of-moments, uses scale for φ in likelihood
- **BoxCoxNormal**: Validated with L-BFGS optimization, tests verify finite LL and correct coefficient signs
- **CumulativeLogistic/CumulativeNormal**: Implemented Bernoulli log-likelihood for binary classification
- **AsymmetricLaplace**: Fixed scale estimation using weighted absolute residuals based on alpha (quantile) parameter
- **Binomial**: Tests use proportions (0-1) as expected by the likelihood function
- **NegativeBinomial**: Uses size parameter for dispersion modeling
- **InverseGaussian**: Validated with log link, produces reasonable coefficient estimates

**Architectural differences with R greybox**:
- **Optimization method**: R uses `nloptr` (BOBYQA algorithm); this library uses IRLS or L-BFGS with multi-start
- **Beta**: R models both α and β shape parameters; this library uses precision φ parameterization
- **FoldedNormal/S**: Our optimizer often finds better optima than R (higher log-likelihood)

The relatively large tolerance (15%) allows for optimizer implementation differences while ensuring statistical equivalence.

#### AID (No numeric tolerance - classification based)

AID (Automatic Identification of Demand) is primarily a **classification algorithm**:

1. **Demand type**: Binary classification (Regular vs Intermittent) based on zero proportion threshold
2. **Distribution selection**: Best distribution chosen by information criterion
3. **Anomaly detection**: Boolean flags for new product, obsolete, stockouts

Tests validate classification correctness rather than numeric precision. IC values are compared with 10% tolerance.

#### Quantile Regression (Tolerance: 0.01)

Quantile regression uses **Iteratively Reweighted Least Squares (IRLS)** with asymmetric weights:

1. **Check function**: The objective function ρ_τ(u) = u(τ - I(u < 0)) is non-differentiable at zero, requiring iterative approximation
2. **Algorithm differences**: R's `quantreg::rq()` uses the Barrodale-Roberts simplex algorithm by default, while this library uses IRLS with smooth approximation
3. **Epsilon smoothing**: Small epsilon (1e-4) added to avoid division by zero in weight calculation
4. **Convergence criteria**: Different stopping rules may lead to slightly different final solutions
5. **Quantile sensitivity**: Extreme quantiles (τ near 0 or 1) are more sensitive to algorithm differences

Despite algorithmic differences, both implementations produce statistically equivalent quantile estimates.

#### Isotonic Regression (Tolerance: 1e-6)

Isotonic regression uses the **Pool Adjacent Violators Algorithm (PAVA)**, a **deterministic algorithm** with no iteration variability:

1. **Closed-form solution**: PAVA is guaranteed to find the exact solution to the isotonic optimization problem
2. **Numerical stability**: The algorithm only involves averaging, which is numerically stable
3. **R equivalence**: Both R's `isoreg()` and this library implement identical PAVA algorithms
4. **Order handling**: Data is sorted by x before processing; identical sorting produces identical results

The tight tolerance (1e-6) reflects that PAVA is deterministic and numerically stable.

#### Stress Tests (Tolerance: Varies)

Stress tests verify numerical robustness and API behavior under extreme conditions:

1. **Scale invariance**: Tests IRLS behavior when data scale approaches or falls below the smoothing parameter (epsilon). Macro-scale (1e8) should scale proportionally; micro-scale (1e-8) may require smaller epsilon
2. **Sawtooth PAVA**: Worst-case alternating pattern [10, 0, 10, 0, ...] forces maximum block merging. Result must be monotonic
3. **Unsorted input**: API sorts X internally; results must match sorted input and preserve original order
4. **Singular matrices**: Rank-deficient designs should return Error or finite values, never panic
5. **f32 precision**: Crate uses f64 only; f32-range values must work correctly with appropriate tolerance (1e-2)

These tests verify robustness rather than exact numerical agreement with a reference implementation.

### Summary Table

| Method | Solution Type | Key Challenge | Tolerance |
|--------|---------------|---------------|-----------|
| OLS | Closed-form (QR) | Floating-point precision | 1e-8 |
| WLS | Closed-form (weighted QR) | Extreme weight ratios | 0.01 |
| Ridge | Closed-form (regularized) | Lambda scaling conventions | 0.01 |
| Elastic Net | Iterative (coordinate descent) | Non-convex, algorithm differences | 0.2 |
| RLS | Sequential (online) | P matrix initialization, accumulation | 0.01-0.1 |
| BLS/NNLS | Iterative (active set) | Constraint boundary sensitivity | 0.1 |
| Poisson GLM | Iterative (IRLS) | Convergence criteria | 0.01-0.1 |
| Binomial GLM | Iterative (IRLS) | Boundary handling, link sensitivity | 0.1-0.5 |
| Tweedie GLM | Iterative (IRLS) | Variance power sensitivity | 0.05-0.2 |
| Negative Binomial | Iterative (IRLS + theta) | Joint estimation | 0.05 |
| Diagnostics | Closed-form (matrix) | Direct computation | 1e-6 |
| ALM | Hybrid (IRLS or L-BFGS) | Distribution diversity, optimizer choice | 0.15 |
| AID | Classification | Zero proportion threshold | Classification |
| Quantile | Iterative (IRLS) | Check function non-differentiability | 0.01 |
| Isotonic | Deterministic (PAVA) | Exact monotonic solution | 1e-6 |
| GLMM (intercept, slopes, crossed/nested) | Iterative (profiled REML / Laplace PIRLS) | Variance-component profiling (golden-section / Nelder–Mead) | 2e-3 / 1e-2 |
| Stress Tests | Mixed | Numerical robustness, API edge cases | Varies |

### Known Differences from R

1. **Log-likelihood formula**: the linear models use R's `logLik.lm` (ML variance `RSS/n`, sigma counted as a parameter in AIC/BIC) and match R exactly (section 24c)
2. **Lambda scaling**: `glmnet` uses λ/n scaling by default; tests adjust accordingly
3. **Coordinate descent**: Elastic Net convergence may differ slightly from `glmnet`

## Reference

For the R code used to generate validation data, see:
- `validation/generate_validation_data.R`
- `tests/r_scripts/*.R`

## Validation Enhancements (January 2026)

Additional validation tests added in `tests/validation_enhancements.rs` address gaps identified during external review.

### Quantile Regression Enhancements

| Test Category | Tests | Description |
|---------------|-------|-------------|
| **Weighted observations** | 4 | Survey weights, heteroscedastic data, extreme weight ratios (1000:1) |
| **Quantile crossing** | 2 | Multiple τ values, documents that IRLS does not enforce monotonicity across quantiles |
| **High-dimensional** | 2 | p=50 with n=200; p=80 with n=100 (near-singular designs) |
| **Extrapolation** | 1 | Predictions outside training range, verifies linear extrapolation |
| **Sparse X regions** | 1 | Gaps in predictor space (clusters at extremes) |

### Isotonic Regression Enhancements

| Test Category | Tests | Description |
|---------------|-------|-------------|
| **Tie-breaking** | 2 | Documents weighted and unweighted averaging for duplicate X values |
| **Interpolation method** | 2 | Documents step function (not linear) interpolation between knots |
| **Extrapolation modes** | 1 | Tests Clip and NaN out-of-bounds behavior |
| **Sparse X regions** | 1 | Step function behavior in gaps |
| **Strict vs non-decreasing** | 1 | Documents that output allows ties (non-decreasing, not strictly increasing) |

### General Robustness Enhancements

| Test Category | Tests | Description |
|---------------|-------|-------------|
| **NaN/Inf handling** | 5 | NaN in X, NaN in y, Inf in y for both methods |
| **NaN propagation** | 1 | Single NaN in y vector behavior |
| **All-zero weights** | 3 | Edge case for weighted regression (both methods) |
| **Determinism** | 3 | Bitwise identical output across runs (IRLS and PAVA) |

### Key Documented Behaviors

1. **Quantile crossing**: IRLS algorithm does not enforce monotonicity across τ values. Fitted quantile lines may cross.

2. **Isotonic interpolation**: Uses step function, NOT linear interpolation. `predict(15)` between knots at x=10 and x=20 returns the value at x=10.

3. **Isotonic tie-breaking**: Duplicate X values with different Y values are averaged (weighted average if weights provided) before PAVA.

4. **All-zero weights**: Quantile regression produces degenerate solution (coef=0); Isotonic regression produces NaN. Neither crashes.

5. **Determinism**: Both methods are deterministic - same input produces bitwise identical output. PAVA is exact; IRLS converges to same point given same initialization.

### Total Test Count

| File | Tests | Purpose |
|------|-------|---------|
| `validation_enhancements.rs` | 29 | Validation gaps identified in external review |

This brings the total quantile + isotonic test count to **102+ tests** across all test files.

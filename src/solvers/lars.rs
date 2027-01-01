//! Least Angle Regression (LARS) and its Lasso variant (LassoLars).
//!
//! Computes the full regularization path in `O(n * p * min(n, p))` time —
//! the same cost as a single OLS fit — making it competitive with
//! coordinate descent for problems with many features. Implements the
//! algorithm of Efron, Hastie, Johnstone & Tibshirani (2004), with the
//! Lasso modification of dropping a predictor from the active set as soon
//! as its coefficient crosses zero.
//!
//! Reference: Efron, B., Hastie, T., Johnstone, I., & Tibshirani, R.
//! (2004). "Least Angle Regression". Annals of Statistics 32 (2): 407-499.
//!
//! Matches scikit-learn's `lars_path` (with `method='lar'` or
//! `method='lasso'`) and the convenience estimators
//! `sklearn.linear_model.Lars` and `LassoLars`.
//!
//! # Example
//!
//! ```rust
//! use anofox_regression::solvers::{LarsRegressor, LarsMethod, Regressor, FittedRegressor};
//! # use faer::{Col, Mat};
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! // y depends on the first of three predictors only
//! let x = Mat::from_fn(30, 3, |i, j| ((i * (j + 2)) as f64 * 0.7).sin());
//! let y = Col::from_fn(30, |i| 1.0 + 3.0 * x[(i, 0)]);
//!
//! let fitted = LarsRegressor::builder()
//!     .method(LarsMethod::Lasso)
//!     .alpha(0.1)
//!     .build()
//!     .fit(&x, &y)?;
//! // the path stops at alpha = 0.1 with a shrunken first coefficient
//! let b = &fitted.result().coefficients;
//! assert!(b[0] > 0.0 && b[0] < 3.0);
//! let alphas = fitted.alphas();
//! assert!((1..alphas.nrows()).all(|k| alphas[k] <= alphas[k - 1]));
//! # Ok(())
//! # }
//! ```

#![allow(clippy::needless_range_loop)]

use crate::core::{HasModelInfo, ModelInfo};
use crate::core::{IntervalType, PredictionResult, RegressionResult};
use crate::solvers::traits::{FittedRegressor, RegressionError, Regressor};
use faer::prelude::Solve;
use faer::{Col, Mat};

/// LARS variant: plain LARS (greedy forward stagewise approximation) or
/// the Lasso modification.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum LarsMethod {
    /// Plain LARS — variables only enter the active set.
    #[default]
    Lar,
    /// LassoLars — variables can also leave the active set when their
    /// coefficient passes through zero, reproducing the exact Lasso path.
    Lasso,
}

/// Least Angle Regression estimator.
#[derive(Debug, Clone)]
pub struct LarsRegressor {
    method: LarsMethod,
    with_intercept: bool,
    /// Stop when this many active predictors are reached (`None` ⇒ run to
    /// `min(n - intercept, p)`).
    n_nonzero_coefs: Option<usize>,
    /// LassoLars-only stop: terminate as soon as the path reaches an alpha
    /// at or below this value. Plain LARS ignores this.
    alpha: f64,
    /// Whether to standardise predictors to unit norm before fitting (the
    /// LARS literature assumes this). The output coefficients are
    /// transformed back to the original predictor scale.
    standardize: bool,
    eps: f64,
}

impl Default for LarsRegressor {
    fn default() -> Self {
        Self {
            method: LarsMethod::Lar,
            with_intercept: true,
            n_nonzero_coefs: None,
            alpha: 0.0,
            standardize: false,
            eps: f64::EPSILON,
        }
    }
}

impl LarsRegressor {
    /// A builder: plain LARS with an intercept, no standardisation, the full
    /// path.
    pub fn builder() -> LarsRegressorBuilder {
        LarsRegressorBuilder::default()
    }
}

impl Regressor for LarsRegressor {
    type Fitted = FittedLars;

    fn fit(&self, x: &Mat<f64>, y: &Col<f64>) -> Result<Self::Fitted, RegressionError> {
        crate::core::validate_xy(x, y)?;
        let n = x.nrows();
        let p = x.ncols();
        if n != y.nrows() {
            return Err(RegressionError::DimensionMismatch {
                x_rows: n,
                y_len: y.nrows(),
            });
        }

        // 1. Centering + (optional) column standardisation. sklearn's
        // lars_path always centers when with_intercept=True; column-norm
        // normalisation is controlled by `Xy=None & normalize=True/False`.
        let (xs, x_mean, x_norm, ys, y_mean) =
            preprocess(x, y, self.with_intercept, self.standardize);

        // 2. Alias linearly dependent columns (issue #62). An exactly
        // collinear column would otherwise enter the active set or not
        // depending on last-bit rounding of its residual correlation, and
        // when it does the active Gram matrix is singular. Detect
        // dependence up front with a scale-relative tolerance and alias the
        // later column (NaN coefficient), as R's `lm` does.
        let aliased = detect_aliased_columns(&xs, ALIAS_TOL);
        let kept: Vec<usize> = (0..p).filter(|&j| !aliased[j]).collect();
        let xs_kept = Mat::from_fn(n, kept.len(), |i, jj| xs[(i, kept[jj])]);

        // 3. Path computation on the full-rank subset.
        let rank_bound = n.saturating_sub(usize::from(self.with_intercept));
        let max_active = self.n_nonzero_coefs.unwrap_or(rank_bound).min(kept.len());
        let path = lars_path(&xs_kept, &ys, self.method, self.alpha, max_active, self.eps)?;
        let alphas = path.alphas.clone();
        // Expand the path back to all p columns (aliased columns stay 0 on
        // the path — they never enter the model).
        let expand = |reduced: &[f64]| -> Vec<f64> {
            let mut full = vec![0.0_f64; p];
            for (jj, &j) in kept.iter().enumerate() {
                full[j] = reduced[jj];
            }
            full
        };
        let coefs_path: Vec<Vec<f64>> = path.coefs.iter().map(|c| expand(c)).collect();
        let active: Vec<usize> = path.active.iter().map(|&jj| kept[jj]).collect();

        // For LassoLars: linearly interpolate the path so the returned
        // coefficients correspond to exactly the requested alpha. (sklearn
        // does the same.) For plain LARS or alpha == 0 we just take the
        // last path step.
        let beta_scaled =
            if self.method == LarsMethod::Lasso && self.alpha > 0.0 && coefs_path.len() >= 2 {
                interpolate_lasso_path(&coefs_path, &alphas, self.alpha)
            } else {
                coefs_path.last().cloned().expect("path is empty")
            };

        // 4. Undo the column scaling so coefficients live on the original
        // input scale. Aliased columns are reported as NaN.
        let mut beta = vec![0.0_f64; p];
        for j in 0..p {
            beta[j] = if aliased[j] {
                f64::NAN
            } else {
                beta_scaled[j] / x_norm[j]
            };
        }

        let intercept = if self.with_intercept {
            let mut acc = y_mean;
            for j in 0..p {
                if !aliased[j] {
                    acc -= beta[j] * x_mean[j];
                }
            }
            Some(acc)
        } else {
            None
        };

        let coefficients = Col::from_fn(p, |i| beta[i]);
        let fitted_values = Col::from_fn(n, |i| {
            let mut v = intercept.unwrap_or(0.0);
            for j in 0..p {
                if !aliased[j] {
                    v += x[(i, j)] * beta[j];
                }
            }
            v
        });
        let residuals = Col::from_fn(n, |i| y[i] - fitted_values[i]);

        let n_aliased = aliased.iter().filter(|&&a| a).count();
        let n_params = p - n_aliased + if self.with_intercept { 1 } else { 0 };
        let mut result = RegressionResult::empty(p, n);
        result.coefficients = coefficients;
        result.aliased = aliased;
        result.intercept = intercept;
        result.residuals = residuals;
        result.fitted_values = fitted_values;
        result.rank = n_params;
        result.n_parameters = n_params;
        result.n_observations = n;
        result.r_squared = compute_r_squared(y, &result.residuals);

        // Residual-based fit statistics with the usual LARS degrees of
        // freedom (Efron et al. 2004): the number of active (non-zero,
        // non-aliased) coefficients plus the intercept. On the full LARS path
        // this is the OLS fit on the active set, so `adj_r_squared` and
        // `rmse` (residual standard error, sqrt(RSS / (n - df))) equal
        // R's `summary(lm(...))` values. Undefined (NaN) when n <= df.
        let n_active = (0..p)
            .filter(|&j| !result.aliased[j] && result.coefficients[j] != 0.0)
            .count();
        let df = n_active + usize::from(self.with_intercept);
        let rss: f64 = result.residuals.iter().map(|r| r * r).sum();
        let df_resid = n as f64 - df as f64;
        let df_total = if self.with_intercept {
            n as f64 - 1.0
        } else {
            n as f64
        };
        if df_resid > 0.0 {
            result.mse = rss / df_resid;
            result.rmse = result.mse.sqrt();
            result.adj_r_squared = if df_total > 0.0 {
                1.0 - (1.0 - result.r_squared) * df_total / df_resid
            } else {
                f64::NAN
            };
        } else {
            result.mse = f64::NAN;
            result.rmse = f64::NAN;
            result.adj_r_squared = f64::NAN;
        }

        // Gaussian log-likelihood, information criteria and F test with the
        // same df, as R's `logLik.lm` / `AIC` / `BIC` / `summary.lm` (equal to
        // `lm` on the active set at the end of the LARS path). NaN for a
        // perfect fit (RSS = 0), as for the other linear solvers.
        let stats = super::fit_stats::linear_fit_stats(
            y,
            &result.residuals,
            None,
            self.with_intercept,
            df,
            false,
        );
        result.f_statistic = stats.f_statistic;
        result.f_pvalue = stats.f_pvalue;
        result.log_likelihood = stats.log_likelihood;
        result.aic = stats.aic;
        result.aicc = stats.aicc;
        result.bic = stats.bic;

        Ok(FittedLars {
            result,
            alphas,
            coefs_path,
            active,
            x_mean,
            x_norm,
            y_mean,
            method: self.method,
            with_intercept: self.with_intercept,
        })
    }
}

/// Relative tolerance for aliasing a column: a column is linearly
/// dependent on the earlier kept columns when the norm of its residual after
/// projecting them out is at most `ALIAS_TOL` times its own norm (the same
/// criterion and default as R's `lm` / `qr(tol = 1e-7)`).
const ALIAS_TOL: f64 = 1e-7;

/// Flag columns that are (numerically) linear combinations of earlier
/// columns, scanning in column order so the *later* column of a dependent
/// pair is aliased. Uses modified Gram-Schmidt with one re-orthogonalisation
/// pass; the decision is scale-relative, so exact dependence (residual at
/// rounding level, ~1e-16) is classified identically on every platform.
/// All-zero columns (constant columns after centering) are not aliased:
/// their correlation is exactly 0, so they never enter the path and keep a
/// 0 coefficient.
fn detect_aliased_columns(x: &Mat<f64>, tol: f64) -> Vec<bool> {
    let n = x.nrows();
    let p = x.ncols();
    let mut aliased = vec![false; p];
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for j in 0..p {
        let mut r: Vec<f64> = (0..n).map(|i| x[(i, j)]).collect();
        let norm0 = r.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm0 == 0.0 || !norm0.is_finite() {
            continue;
        }
        for _pass in 0..2 {
            for q in &basis {
                let d: f64 = q.iter().zip(&r).map(|(a, b)| a * b).sum();
                for i in 0..n {
                    r[i] -= d * q[i];
                }
            }
        }
        let rn = r.iter().map(|v| v * v).sum::<f64>().sqrt();
        if rn <= tol * norm0 {
            aliased[j] = true;
        } else {
            basis.push(r.iter().map(|v| v / rn).collect());
        }
    }
    aliased
}

fn compute_r_squared(y: &Col<f64>, residuals: &Col<f64>) -> f64 {
    let n = y.nrows();
    let y_mean: f64 = (0..n).map(|i| y[i]).sum::<f64>() / n as f64;
    let tss: f64 = (0..n).map(|i| (y[i] - y_mean).powi(2)).sum();
    let rss: f64 = (0..n).map(|i| residuals[i].powi(2)).sum();
    if tss == 0.0 {
        if rss == 0.0 {
            1.0
        } else {
            0.0
        }
    } else {
        1.0 - rss / tss
    }
}

fn preprocess(
    x: &Mat<f64>,
    y: &Col<f64>,
    with_intercept: bool,
    standardize: bool,
) -> (Mat<f64>, Vec<f64>, Vec<f64>, Col<f64>, f64) {
    let n = x.nrows();
    let p = x.ncols();
    let mut x_mean = vec![0.0_f64; p];
    if with_intercept {
        for j in 0..p {
            let mut s = 0.0;
            for i in 0..n {
                s += x[(i, j)];
            }
            x_mean[j] = s / n as f64;
        }
    }
    let y_mean = if with_intercept {
        let s: f64 = (0..n).map(|i| y[i]).sum();
        s / n as f64
    } else {
        0.0
    };
    let mut xs = Mat::from_fn(n, p, |i, j| x[(i, j)] - x_mean[j]);
    let ys = Col::from_fn(n, |i| y[i] - y_mean);
    let mut x_norm = vec![1.0_f64; p];
    if standardize {
        for j in 0..p {
            let mut s = 0.0;
            for i in 0..n {
                s += xs[(i, j)] * xs[(i, j)];
            }
            let nrm = s.sqrt();
            if nrm > 0.0 {
                x_norm[j] = nrm;
                for i in 0..n {
                    xs[(i, j)] /= nrm;
                }
            }
        }
    }
    (xs, x_mean, x_norm, ys, y_mean)
}

#[derive(Debug, Clone)]
struct LarsPath {
    /// Coefficients at each step of the path. `coefs[k][j]` is the
    /// coefficient of variable `j` after step `k`.
    coefs: Vec<Vec<f64>>,
    /// Maximum absolute correlation at each step (= alpha-on-the-path).
    alphas: Vec<f64>,
    /// Active set at the end of the path, in order of (last) entry.
    active: Vec<usize>,
}

fn interpolate_lasso_path(coefs: &[Vec<f64>], alphas: &[f64], target: f64) -> Vec<f64> {
    let p = coefs[0].len();
    // alphas decrease monotonically along the path. Find consecutive
    // (alpha_k, alpha_{k+1}) bracketing target.
    let n = alphas.len();
    if target >= alphas[0] {
        return coefs[0].clone();
    }
    if target <= alphas[n - 1] {
        return coefs[n - 1].clone();
    }
    for k in 0..(n - 1) {
        let a_hi = alphas[k];
        let a_lo = alphas[k + 1];
        if a_lo <= target && target <= a_hi {
            let denom = a_hi - a_lo;
            if denom.abs() < f64::EPSILON {
                return coefs[k + 1].clone();
            }
            let t = (a_hi - target) / denom;
            let mut out = vec![0.0; p];
            for j in 0..p {
                out[j] = (1.0 - t) * coefs[k][j] + t * coefs[k + 1][j];
            }
            return out;
        }
    }
    coefs[n - 1].clone()
}

fn lars_path(
    x: &Mat<f64>,
    y: &Col<f64>,
    method: LarsMethod,
    target_alpha: f64,
    max_active: usize,
    eps: f64,
) -> Result<LarsPath, RegressionError> {
    let n = x.nrows();
    let p = x.ncols();

    // c_j = X_j' (y - μ) — start with μ=0 so c_j = X_j' y.
    let mut c: Vec<f64> = (0..p)
        .map(|j| {
            let mut s = 0.0;
            for i in 0..n {
                s += x[(i, j)] * y[i];
            }
            s
        })
        .collect();
    let mut mu = Col::<f64>::zeros(n);
    let mut beta = vec![0.0_f64; p];
    let mut active: Vec<usize> = Vec::with_capacity(p);
    let mut sign: Vec<f64> = vec![0.0_f64; p];

    let mut path = LarsPath {
        coefs: vec![beta.clone()],
        alphas: vec![c.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()))],
        active: Vec::new(),
    };

    let alpha0 = path.alphas[0];
    let max_steps = (max_active * 4).max(2 * p);
    let mut step = 0;
    // Set by a Lasso drop step: the next step moves along the new
    // equiangular direction of the reduced active set without adding a
    // variable (Efron et al. 2004, §3.1; sklearn `lars_path`). The dropped
    // variable still has the maximal correlation, so picking the next entry
    // by `argmax |c|` would re-admit it straight away with its old sign.
    let mut dropped_last: Option<usize> = None;
    while step < max_steps {
        let cmax = if let Some(j) = dropped_last {
            // The departing variable is tied with the active set at this knot.
            // Use its correlation so the same-sign entry step is exactly zero,
            // even if the remaining correlations differ by a rounding error.
            c[j].abs()
        } else {
            // Identify next candidate to enter (largest abs correlation).
            let mut best_j = usize::MAX;
            let mut best_c = 0.0_f64;
            for j in 0..p {
                if active.contains(&j) {
                    continue;
                }
                let aj = c[j].abs();
                if aj > best_c {
                    best_c = aj;
                    best_j = j;
                }
            }
            // Scale-relative stop: correlations at rounding level relative
            // to the initial max correlation are treated as zero.
            if best_j == usize::MAX || best_c <= eps * alpha0 {
                break;
            }
            // Add it (sign matches sign of correlation).
            active.push(best_j);
            sign[best_j] = c[best_j].signum();
            best_c
        };
        if cmax <= eps * alpha0 {
            break;
        }

        // Build X_A (with signed columns) and solve for w_A.
        let k = active.len();
        let xa = Mat::from_fn(n, k, |i, jj| sign[active[jj]] * x[(i, active[jj])]);
        let g = xa.transpose() * &xa;

        // Solve G_A * inv_g_1 = 1_A.
        let ones = Col::from_fn(k, |_| 1.0);
        let g_lu = g.partial_piv_lu();
        let inv_g_1 = g_lu.solve(&ones);
        let s_inv_g_1: f64 = (0..k).map(|i| inv_g_1[i]).sum();
        if !s_inv_g_1.is_finite() || s_inv_g_1 <= 0.0 {
            return Err(RegressionError::SingularMatrix);
        }
        let a_a = 1.0 / s_inv_g_1.sqrt();
        let w_a: Vec<f64> = (0..k).map(|i| a_a * inv_g_1[i]).collect();
        let u_a = &xa * Col::from_fn(k, |i| w_a[i]);

        // a = X' u_A
        let mut a = vec![0.0_f64; p];
        for j in 0..p {
            let mut s = 0.0;
            for i in 0..n {
                s += x[(i, j)] * u_a[i];
            }
            a[j] = s;
        }

        // γ from incoming-variable conditions.
        let mut gamma = if active.len() < p {
            let mut g_min = f64::INFINITY;
            for j in 0..p {
                if active.contains(&j) {
                    continue;
                }
                let denom_plus = a_a - a[j];
                if denom_plus.abs() > eps {
                    let v = (cmax - c[j]) / denom_plus;
                    if v > eps && v < g_min {
                        g_min = v;
                    }
                }
                let denom_minus = a_a + a[j];
                if denom_minus.abs() > eps {
                    let v = (cmax + c[j]) / denom_minus;
                    if v > eps && v < g_min {
                        g_min = v;
                    }
                }
            }
            // Never step past the point where the active correlations
            // reach zero (the OLS fit on the active set).
            g_min.min(cmax / a_a)
        } else {
            // All variables active → step until correlation reaches 0,
            // i.e. project residual onto u_A's coefficient.
            cmax / a_a
        };

        if !gamma.is_finite() {
            // All denominators degenerate.
            break;
        }

        // For LassoLars also check the drop condition: any active β
        // crossing zero.
        let mut drop_index: Option<usize> = None;
        if method == LarsMethod::Lasso {
            for (idx, &j) in active.iter().enumerate() {
                let dir = sign[j] * w_a[idx];
                if dir.abs() > eps {
                    let gj = -beta[j] / dir;
                    if gj > eps && gj < gamma {
                        gamma = gj;
                        drop_index = Some(idx);
                    }
                }
            }
        }

        // Update.
        for (idx, &j) in active.iter().enumerate() {
            beta[j] += gamma * sign[j] * w_a[idx];
        }
        for i in 0..n {
            mu[i] += gamma * u_a[i];
        }
        for j in 0..p {
            c[j] -= gamma * a[j];
        }

        // Record path step.
        let alpha = c.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        path.coefs.push(beta.clone());
        path.alphas.push(alpha);

        // Drop (for Lasso) — also revert that variable's β to exactly 0.
        dropped_last = drop_index.map(|idx| active.remove(idx));
        if let Some(dropped) = dropped_last {
            sign[dropped] = 0.0;
            beta[dropped] = 0.0;
            *path.coefs.last_mut().unwrap() = beta.clone();
        }

        step += 1;
        if active.len() >= max_active && drop_index.is_none() {
            break;
        }
        if method == LarsMethod::Lasso && target_alpha > 0.0 && alpha <= target_alpha {
            break;
        }
    }

    path.active = active;
    Ok(path)
}

/// A fitted LARS / LassoLars model.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone)]
pub struct FittedLars {
    result: RegressionResult,
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_impl::floats"))]
    alphas: Vec<f64>,
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_impl::nested_floats"))]
    coefs_path: Vec<Vec<f64>>,
    active: Vec<usize>,
    /// Column means used to undo centering when generating the path on the
    /// original predictor scale. Kept for future prediction-interval support.
    #[allow(dead_code)]
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_impl::floats"))]
    x_mean: Vec<f64>,
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_impl::floats"))]
    x_norm: Vec<f64>,
    #[allow(dead_code)]
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_impl::float"))]
    y_mean: f64,
    method: LarsMethod,
    #[allow(dead_code)]
    with_intercept: bool,
}

impl HasModelInfo for FittedLars {
    fn model_info(&self) -> ModelInfo {
        ModelInfo::gaussian("lars")
    }
}

impl FittedLars {
    /// The largest absolute correlation `maxⱼ |xⱼᵀ r|` of the (centred,
    /// optionally standardised) predictors with the residual at each path
    /// step, decreasing.
    pub fn alphas(&self) -> faer::ColRef<'_, f64> {
        faer::ColRef::from_slice(&self.alphas)
    }
    /// Path of coefficients, transformed back to the original predictor
    /// scale (one row per path step, length `p` per row).
    pub fn coefs_path(&self) -> Vec<Vec<f64>> {
        self.coefs_path
            .iter()
            .map(|row| {
                row.iter()
                    .enumerate()
                    .map(|(j, v)| v / self.x_norm[j])
                    .collect()
            })
            .collect()
    }
    /// Column indices of the predictors active at the end of the path, in
    /// the order they (last) entered (sklearn's `active_`). A predictor that
    /// LassoLars dropped and later re-admitted appears at its re-entry
    /// position.
    pub fn active(&self) -> &[usize] {
        &self.active
    }
    /// Plain LARS or LassoLars.
    pub fn method(&self) -> LarsMethod {
        self.method
    }

    /// The LARS / LassoLars path in the shape of the elastic-net paths:
    /// `lambdas` are the path's `alphas` (decreasing), `coefficients` is
    /// `p × n_steps` on the original predictor scale (as
    /// [`coefs_path`](Self::coefs_path)), with the matching intercepts
    /// `ȳ − x̄ᵀβ` (0 without an intercept) and the number of non-zero
    /// coefficients per step. `alpha` (the elastic-net mixing) is `NaN`.
    pub fn path(&self) -> crate::solvers::path::RegPath {
        let rows = self.coefs_path();
        let steps = rows.len();
        let p = self.x_norm.len();
        let coefficients = Mat::from_fn(p, steps, |j, l| rows[l][j]);
        let intercepts = rows
            .iter()
            .map(|b| {
                if self.with_intercept {
                    self.y_mean - b.iter().zip(&self.x_mean).map(|(c, m)| c * m).sum::<f64>()
                } else {
                    0.0
                }
            })
            .collect();
        let df = rows
            .iter()
            .map(|b| b.iter().filter(|c| **c != 0.0 && c.is_finite()).count())
            .collect();
        crate::solvers::path::RegPath {
            lambdas: self.alphas.clone(),
            intercepts,
            coefficients,
            df,
            alpha: f64::NAN,
        }
    }
}

impl FittedRegressor for FittedLars {
    fn predict(&self, x: &Mat<f64>) -> Col<f64> {
        let n = x.nrows();
        let p = x.ncols();
        let intercept = self.result.intercept.unwrap_or(0.0);
        Col::from_fn(n, |i| {
            let mut v = intercept;
            for j in 0..p {
                if !self.result.aliased[j] {
                    v += x[(i, j)] * self.result.coefficients[j];
                }
            }
            v
        })
    }
    fn result(&self) -> &RegressionResult {
        &self.result
    }
    fn predict_with_interval(
        &self,
        x: &Mat<f64>,
        _interval: Option<IntervalType>,
        _level: f64,
    ) -> PredictionResult {
        PredictionResult::point_only(self.predict(x))
    }
}

/// Builder for [`LarsRegressor`].
#[derive(Debug, Clone, Default)]
pub struct LarsRegressorBuilder {
    inner: LarsRegressor,
}

impl LarsRegressorBuilder {
    /// Plain LARS (default) or LassoLars.
    pub fn method(mut self, method: LarsMethod) -> Self {
        self.inner.method = method;
        self
    }
    /// Centre `x` and `y` and fit an intercept (default `true`).
    pub fn with_intercept(mut self, include: bool) -> Self {
        self.inner.with_intercept = include;
        self
    }
    /// Stop when this many predictors are active. The default limit is
    /// `min(n − 1, p)` with an intercept and `min(n, p)` without one.
    pub fn n_nonzero_coefs(mut self, value: usize) -> Self {
        self.inner.n_nonzero_coefs = Some(value);
        self
    }
    /// LassoLars target alpha (path terminates at this regularisation
    /// level). Plain LARS ignores this.
    pub fn alpha(mut self, value: f64) -> Self {
        self.inner.alpha = value;
        self
    }
    /// Scale the centred predictors to unit norm before fitting (default
    /// `false`); coefficients are reported on the original scale.
    pub fn standardize(mut self, value: bool) -> Self {
        self.inner.standardize = value;
        self
    }
    /// The configured estimator.
    pub fn build(self) -> LarsRegressor {
        self.inner
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lars_recovers_ols_on_full_path() {
        // Three linearly-independent features, plain LARS → coefficients
        // should equal OLS at the final step.
        let n = 50;
        let p = 3;
        // Deterministic but non-collinear features.
        let x = Mat::from_fn(n, p, |i, j| {
            let t = i as f64 / 5.0;
            match j {
                0 => t.sin(),
                1 => (t * 0.5).cos(),
                _ => (t * 0.7).exp().ln() + 0.1 * t, // ≈ 0.7t + 0.1t
            }
        });
        let true_beta = [1.0, -2.0, 0.5];
        let y = Col::from_fn(n, |i| {
            let mut s = 0.5;
            for j in 0..p {
                s += x[(i, j)] * true_beta[j];
            }
            s
        });

        let fitted = LarsRegressor::builder()
            .method(LarsMethod::Lar)
            .build()
            .fit(&x, &y)
            .unwrap();
        for j in 0..p {
            assert!(
                (fitted.result.coefficients[j] - true_beta[j]).abs() < 1e-6,
                "coef[{}] = {}",
                j,
                fitted.result.coefficients[j]
            );
        }
        assert!((fitted.result.intercept.unwrap() - 0.5).abs() < 1e-6);
    }
}

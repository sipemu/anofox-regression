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
        let rank_bound = n.saturating_sub(usize::from(self.with_intercept));
        let aliased = detect_aliased_columns(&xs, rank_bound, ALIAS_TOL);
        let kept: Vec<usize> = (0..p).filter(|&j| !aliased[j]).collect();
        let xs_kept = Mat::from_fn(n, kept.len(), |i, jj| xs[(i, kept[jj])]);

        // 3. Path computation on the remaining columns.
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
        let n_params = (p - n_aliased).min(rank_bound) + usize::from(self.with_intercept);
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
///
/// Once the kept columns reach `rank_bound`, the largest rank `n` rows allow,
/// every further column depends on them whatever the data. That says nothing
/// about the column, and LARS selects among all of them, so the scan stops
/// there (#334).
fn detect_aliased_columns(x: &Mat<f64>, rank_bound: usize, tol: f64) -> Vec<bool> {
    let n = x.nrows();
    let p = x.ncols();
    let mut aliased = vec![false; p];
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for j in 0..p {
        if basis.len() >= rank_bound {
            break;
        }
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
            if denom <= 0.0 {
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

/// Signed residual correlations `c_j` within this relative distance of the
/// current maximum `C` are tied with it (plus a rounding allowance relative
/// to `‖x_j‖·‖y‖`, which dominates once `C` is small).
const TIE_TOL: f64 = 1e-12;

/// Direction of the coefficients of the active predictors along which all
/// their signed correlations `s_j x_jᵀr` fall at unit rate: the solution `d`
/// of `X_Aᵀ X_A d = s_A`, from a QR decomposition of `X_A`. `None` when the
/// last active column depends linearly on the others (residual norm at most
/// `ALIAS_TOL` times its own, as for aliasing).
fn equiangular_direction(
    x: &Mat<f64>,
    active: &[usize],
    sign: &[f64],
    norm: &[f64],
) -> Option<Vec<f64>> {
    let k = active.len();
    if k > x.nrows() {
        return None;
    }
    if k == 0 {
        return Some(Vec::new());
    }
    let xa = Mat::from_fn(x.nrows(), k, |i, jj| x[(i, active[jj])]);
    let qr = xa.qr();
    let r = qr.thin_R();
    if r[(k - 1, k - 1)].abs() <= ALIAS_TOL * norm[active[k - 1]] {
        return None;
    }
    // Rᵀ z = s, then R d = z.
    let mut d: Vec<f64> = active.iter().map(|&j| sign[j]).collect();
    for i in 0..k {
        for l in 0..i {
            d[i] -= r[(l, i)] * d[l];
        }
        d[i] /= r[(i, i)];
    }
    for i in (0..k).rev() {
        for l in i + 1..k {
            d[i] -= r[(i, l)] * d[l];
        }
        d[i] /= r[(i, i)];
    }
    d.iter().all(|v| v.is_finite()).then_some(d)
}

/// `x[:, cols] · d`.
fn mat_vec(x: &Mat<f64>, cols: &[usize], d: &[f64]) -> Vec<f64> {
    (0..x.nrows())
        .map(|i| cols.iter().zip(d).map(|(&j, v)| x[(i, j)] * v).sum())
        .collect()
}

/// `x_jᵀ v`.
fn col_dot(x: &Mat<f64>, j: usize, v: &[f64]) -> f64 {
    v.iter().enumerate().map(|(i, vi)| x[(i, j)] * vi).sum()
}

/// The LARS state at a knot.
struct Knot<'a> {
    x: &'a Mat<f64>,
    norm: &'a [f64],
    beta: &'a [f64],
    /// Signs of the residual correlations of the active and tied predictors.
    sign: &'a [f64],
    method: LarsMethod,
    max_active: usize,
}

impl Knot<'_> {
    /// Admit the `tied` predictors to the active set and return the direction
    /// of the next segment, or `Ok(None)` if `max_active` leaves no room for one
    /// that has to enter (the segment then has length zero).
    ///
    /// The Lasso direction minimises `½‖X d‖² − sᵀd` over the predictors with
    /// maximal correlation, subject to `s_j d_j ≥ 0` where `β_j = 0`. This is
    /// non-negative least squares on the tied predictors and is solved as in
    /// Lawson & Hanson (1974). With one entering predictor it is the textbook
    /// LARS step, with one just-dropped predictor that predictor stays out,
    /// and it stays correct when several predictors enter or leave at once.
    /// Plain LARS has no sign constraint: every tied predictor enters.
    fn direction(
        &self,
        active: &mut Vec<usize>,
        tied: &[usize],
    ) -> Result<Option<Vec<f64>>, RegressionError> {
        let mut waiting: Vec<usize> = tied.to_vec();
        let mut d = equiangular_direction(self.x, active, self.sign, self.norm)
            .ok_or(RegressionError::SingularMatrix)?;
        while let Some(j) = self.next_entry(active, &d, &mut waiting) {
            active.push(j);
            let Some(next) = equiangular_direction(self.x, active, self.sign, self.norm) else {
                // Dependent on the active predictors: adds nothing.
                active.pop();
                continue;
            };
            if self.method == LarsMethod::Lasso && next[active.len() - 1] * self.sign[j] <= 0.0 {
                // Violation at rounding level only.
                active.pop();
                continue;
            }
            if active.len() > self.max_active {
                active.pop();
                return Ok(None);
            }
            d.push(0.0);
            d = match self.method {
                LarsMethod::Lar => next,
                LarsMethod::Lasso => self.restore_signs(active, d, next, &mut waiting)?,
            };
        }
        Ok(Some(d))
    }

    /// Remove from `waiting` and return the next predictor to enter: for the
    /// Lasso the one whose correlation would fall behind most, for plain LARS
    /// the first. Ties go to the lower column index.
    fn next_entry(&self, active: &[usize], d: &[f64], waiting: &mut Vec<usize>) -> Option<usize> {
        let mut best: Option<(usize, f64)> = None;
        if self.method == LarsMethod::Lar {
            best = (!waiting.is_empty()).then_some((0, 1.0));
        } else {
            let u = mat_vec(self.x, active, d);
            for (pos, &j) in waiting.iter().enumerate() {
                let lag = 1.0 - self.sign[j] * col_dot(self.x, j, &u);
                if lag > best.map_or(TIE_TOL, |(_, b)| b + TIE_TOL) {
                    best = Some((pos, lag));
                }
            }
        }
        best.map(|(pos, _)| waiting.remove(pos))
    }

    /// Lawson–Hanson inner loop: move from the feasible `d` towards `next`,
    /// taking out predictors at `β_j = 0` whose direction would get the wrong
    /// sign, until the unconstrained direction is feasible.
    fn restore_signs(
        &self,
        active: &mut Vec<usize>,
        mut d: Vec<f64>,
        mut next: Vec<f64>,
        waiting: &mut Vec<usize>,
    ) -> Result<Vec<f64>, RegressionError> {
        loop {
            let blocked = |k: usize| {
                let j = active[k];
                self.beta[j] == 0.0 && self.sign[j] * next[k] <= 0.0
            };
            let first = (0..active.len())
                .filter(|&k| blocked(k))
                .map(|k| (k, d[k] / (d[k] - next[k])))
                .map(|(k, t)| (k, if t.is_finite() { t } else { 0.0 }))
                .min_by(|a, b| a.1.total_cmp(&b.1));
            let Some((out, t)) = first else {
                return Ok(next);
            };
            for k in 0..d.len() {
                d[k] += t * (next[k] - d[k]);
            }
            d.remove(out);
            waiting.push(active.remove(out));
            waiting.sort_unstable();
            next = equiangular_direction(self.x, active, self.sign, self.norm)
                .ok_or(RegressionError::SingularMatrix)?;
        }
    }
}

/// Distance (as a decrease of the maximal correlation `cmax`) to the next
/// predictor reaching it, and that predictor. `a[j] = x_jᵀ X d`; a predictor
/// in `tied` stayed out at this knot, so only its opposite sign can enter.
fn next_event(
    c: &[f64],
    a: &[f64],
    sign: &[f64],
    cmax: f64,
    active: &[usize],
    tied: &[usize],
) -> (f64, Option<usize>) {
    // At the latest the correlations reach zero: least squares on the
    // active set.
    let mut step = cmax;
    let mut entering = None;
    for j in (0..c.len()).filter(|j| !active.contains(j)) {
        for s in [1.0, -1.0] {
            if s == sign[j] && tied.contains(&j) {
                continue;
            }
            let closing = 1.0 - s * a[j];
            // Correlations closing in more slowly than this stay tied.
            if closing > TIE_TOL {
                let v = ((cmax - s * c[j]) / closing).max(0.0);
                if v < step {
                    step = v;
                    entering = Some(j);
                }
            }
        }
    }
    (step, entering)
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
    let norm_of = |v: &mut dyn Iterator<Item = f64>| v.map(|e| e * e).sum::<f64>().sqrt();
    let norm: Vec<f64> = (0..p)
        .map(|j| norm_of(&mut (0..n).map(|i| x[(i, j)])))
        .collect();
    let y_norm = norm_of(&mut y.iter().copied());
    let max_abs = |c: &[f64]| c.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));

    // c_j = x_jᵀ(y − Xβ), starting at β = 0.
    let mut resid: Vec<f64> = y.iter().copied().collect();
    let mut c: Vec<f64> = (0..p).map(|j| col_dot(x, j, &resid)).collect();
    let mut beta = vec![0.0_f64; p];
    let mut sign = vec![0.0_f64; p];
    let mut active: Vec<usize> = Vec::new();

    let alpha0 = max_abs(&c);
    let mut path = LarsPath {
        coefs: vec![beta.clone()],
        alphas: vec![alpha0],
        active: Vec::new(),
    };

    // The Lasso path can have many more knots than predictors; the limit only
    // guards against an endless loop.
    let max_steps = 1000 + 100 * p;
    let mut cmax = alpha0;
    // Predictors known to be at the maximal correlation: the one whose entry
    // ended the last segment and those dropped there.
    let mut at_knot: Vec<usize> = Vec::new();
    // Rounding level of the correlations; at or below it they are zero.
    let rounding = 16.0 * f64::EPSILON * max_abs(&norm) * y_norm;
    while cmax > rounding.max(eps * alpha0) {
        if path.alphas.len() > max_steps {
            return Err(RegressionError::ConvergenceFailed {
                iterations: max_steps,
            });
        }
        let tied: Vec<usize> = (0..p)
            .filter(|j| !active.contains(j))
            .filter(|&j| {
                let slack = TIE_TOL * cmax + rounding;
                at_knot.contains(&j) || c[j].abs() >= cmax - slack && c[j] != 0.0
            })
            .collect();
        for &j in &tied {
            sign[j] = c[j].signum();
        }
        let knot = Knot {
            x,
            norm: &norm,
            beta: &beta,
            sign: &sign,
            method,
            max_active,
        };
        let Some(d) = knot.direction(&mut active, &tied)? else {
            break;
        };
        if active.is_empty() {
            break;
        }

        let u = mat_vec(x, &active, &d);
        let a: Vec<f64> = (0..p).map(|j| col_dot(x, j, &u)).collect();
        let (mut step, entering) = next_event(&c, &a, &sign, cmax, &active, &tied);
        at_knot = entering.into_iter().collect();

        // Lasso: stop where the first active coefficient crosses zero.
        let mut dropped: Vec<usize> = Vec::new();
        if method == LarsMethod::Lasso {
            let crossing = |k: usize| {
                let j = active[k];
                (beta[j] * d[k] < 0.0).then(|| -beta[j] / d[k])
            };
            let first = (0..active.len())
                .filter_map(crossing)
                .fold(f64::INFINITY, f64::min);
            if first < step {
                step = first;
                at_knot.clear();
            }
            dropped = (0..active.len())
                .filter(|&k| crossing(k).is_some_and(|v| v <= step * (1.0 + TIE_TOL)))
                .map(|k| active[k])
                .collect();
        }

        for (&j, v) in active.iter().zip(&d) {
            beta[j] += step * v;
        }
        for &j in &dropped {
            beta[j] = 0.0;
        }
        active.retain(|j| !dropped.contains(j));
        at_knot.extend(&dropped);

        // Recomputed rather than updated, so rounding does not accumulate.
        let fit = mat_vec(
            x,
            &active,
            &active.iter().map(|&j| beta[j]).collect::<Vec<_>>(),
        );
        resid = y.iter().zip(&fit).map(|(yi, f)| yi - f).collect();
        for j in 0..p {
            c[j] = col_dot(x, j, &resid);
        }
        let reached_zero = step >= cmax;
        cmax -= step;
        path.coefs.push(beta.clone());
        path.alphas.push(max_abs(&c));

        if reached_zero
            || (active.len() >= max_active && dropped.is_empty())
            || (method == LarsMethod::Lasso && target_alpha > 0.0 && cmax <= target_alpha)
        {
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

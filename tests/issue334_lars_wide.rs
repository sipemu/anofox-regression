//! #334: LARS / LassoLars with `n_samples <= n_features`, and knots where
//! several predictors enter or leave at once.
//!
//! The Lasso solution is checked against its optimality (KKT) conditions:
//! `x_jᵀr = alpha · sign(b_j)` for `b_j ≠ 0` and `|x_jᵀr| <= alpha` otherwise,
//! with centred columns when an intercept is fitted.

use anofox_regression::solvers::{
    FittedLars, FittedRegressor, LarsMethod, LarsRegressor, Regressor,
};
use faer::{Col, Mat};

fn fit(x: &Mat<f64>, y: &Col<f64>, method: LarsMethod, intercept: bool, alpha: f64) -> FittedLars {
    LarsRegressor::builder()
        .method(method)
        .with_intercept(intercept)
        .alpha(alpha)
        .build()
        .fit(x, y)
        .unwrap()
}

/// Largest KKT violation relative to the largest initial correlation.
fn kkt_violation(x: &Mat<f64>, y: &Col<f64>, fit: &FittedLars, intercept: bool, alpha: f64) -> f64 {
    let n = x.nrows();
    let r = fit.result();
    let y_mean = y.iter().sum::<f64>() / n as f64;
    let (mut worst, mut scale) = (0.0_f64, 0.0_f64);
    for j in 0..x.ncols() {
        let mean = (0..n).map(|i| x[(i, j)]).sum::<f64>() / n as f64;
        let (mx, my) = if intercept {
            (mean, y_mean)
        } else {
            (0.0, 0.0)
        };
        let corr: f64 = (0..n).map(|i| (x[(i, j)] - mx) * r.residuals[i]).sum();
        scale = scale.max(
            (0..n)
                .map(|i| (x[(i, j)] - mx) * (y[i] - my))
                .sum::<f64>()
                .abs(),
        );
        let b = r.coefficients[j];
        assert!(b.is_finite(), "column {j} is aliased");
        worst = worst.max(if b == 0.0 {
            corr.abs() - alpha
        } else {
            (corr - alpha * b.signum()).abs()
        });
    }
    worst / scale
}

/// Deterministic uniform numbers in [-1, 1).
fn uniform(seed: &mut u64) -> f64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*seed >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

#[test]
fn lasso_is_optimal_for_square_wide_and_tied_designs() {
    let mut seed = 334;
    for (n, p) in [(5, 5), (6, 6), (6, 10), (8, 30), (10, 6), (20, 6)] {
        for rep in 0..40 {
            // Every second design has small integer entries: many exact ties.
            let mut draw = || {
                let u = uniform(&mut seed);
                if rep % 2 == 0 {
                    u
                } else {
                    (3.5 * u).round()
                }
            };
            let x = Mat::from_fn(n, p, |_, _| draw());
            let y = Col::from_fn(n, |_| draw());
            // The tall integer designs could be exactly collinear (#62).
            if n > p && rep % 2 == 1 {
                continue;
            }
            for intercept in [false, true] {
                for alpha in [0.001, 0.01, 0.1, 0.5] {
                    let alpha = alpha * n as f64;
                    let f = fit(&x, &y, LarsMethod::Lasso, intercept, alpha);
                    if f.result().aliased.contains(&true) {
                        continue;
                    }
                    let v = kkt_violation(&x, &y, &f, intercept, alpha);
                    assert!(v < 1e-9, "{n}x{p} rep {rep} intercept {intercept}: {v}");
                }
            }
        }
    }
}

#[test]
fn full_path_of_a_wide_design_interpolates() {
    let mut seed = 7;
    let x = Mat::from_fn(6, 10, |_, _| uniform(&mut seed));
    let y = Col::from_fn(6, |_| uniform(&mut seed));
    for method in [LarsMethod::Lar, LarsMethod::Lasso] {
        for intercept in [false, true] {
            let f = fit(&x, &y, method, intercept, 0.0);
            let r = f.result();
            assert!(r.residuals.iter().all(|e| e.abs() < 1e-10));
            assert!(f.active().len() <= 6 - usize::from(intercept));
            assert_eq!(r.rank, 6);
            assert!(r.aliased.iter().all(|a| !a));
        }
    }
}

/// Two predictors tie for entry at the first knot (reported in #335).
#[test]
fn simultaneous_entry() {
    let rows = [
        [-3, -3, -2],
        [-4, -1, 1],
        [3, 0, -3],
        [-3, 0, -1],
        [-3, -3, -5],
    ];
    let x = Mat::from_fn(5, 3, |i, j| f64::from(rows[i][j]));
    let y = Col::from_fn(5, |i| [-3.0, 4.0, 6.0, 1.0, 2.0][i]);
    let f = fit(&x, &y, LarsMethod::Lasso, false, 0.5);
    let exact = [-227.0 / 642.0, 323.0 / 214.0, -719.0 / 642.0];
    for (b, e) in f.result().coefficients.iter().zip(exact) {
        assert!((b - e).abs() < 1e-12, "{b} vs {e}");
    }
}

/// A duplicate in a wide design: one copy enters, the other stays at zero.
#[test]
fn duplicate_column_in_a_wide_design() {
    let mut seed = 11;
    let base = Mat::from_fn(5, 7, |_, _| uniform(&mut seed));
    let x = Mat::from_fn(
        5,
        8,
        |i, j| if j == 7 { base[(i, 0)] } else { base[(i, j)] },
    );
    let y = Col::from_fn(5, |i| 2.0 * x[(i, 0)] + 0.1 * uniform(&mut seed));
    for alpha in [0.01, 0.1] {
        let f = fit(&x, &y, LarsMethod::Lasso, false, alpha);
        assert!(kkt_violation(&x, &y, &f, false, alpha) < 1e-9);
        assert!(f.result().coefficients[0] != 0.0);
        assert_eq!(f.result().coefficients[7], 0.0);
    }
}

/// Plain LARS on the 4 × 4 design of #334 ends at the exact solution of
/// `X b = y`, as R's `lars::lars(type = "lar", normalize = FALSE,
/// intercept = FALSE)`, whose knots these are. (sklearn 1.9.1 flips the sign
/// of a predictor whose coefficient crosses zero and leaves that path.)
#[test]
fn plain_lars_square_matches_r_lars() {
    let rows = [
        [1.0, 2.0, 0.5, -1.0],
        [0.0, 1.0, 3.0, 2.0],
        [2.0, -1.0, 1.0, 0.0],
        [1.0, 0.0, -2.0, 1.0],
    ];
    let x = Mat::from_fn(4, 4, |i, j| rows[i][j]);
    let y = Col::from_fn(4, |i| [1.0, 2.0, -1.0, 0.5][i]);
    let f = fit(&x, &y, LarsMethod::Lar, false, 0.0);
    let knots = [5.0, 4.0, 3.420454545454545, 0.5, 0.0];
    assert_eq!(f.alphas().nrows(), knots.len());
    for (a, k) in f.alphas().iter().zip(knots) {
        assert!((a - k).abs() < 1e-12, "{a} vs {k}");
    }
    let exact = [-1.0 / 12.0, 5.0 / 6.0, 0.0, 7.0 / 12.0];
    for (b, e) in f.result().coefficients.iter().zip(exact) {
        assert!((b - e).abs() < 1e-12, "{b} vs {e}");
    }
}

/// Three predictors tie at the first knot, and the first one admitted has to
/// leave again: with `x1` in, `x2`'s entry would move `x1` against the sign of
/// its correlation. Solution: `b = (0, 1 − alpha, 1 − alpha)` for
/// `alpha >= 1/2`.
#[test]
fn tied_predictor_with_the_wrong_sign_stays_out() {
    let rows = [[2.0, 1.0, 0.0], [1.0, 0.0, 1.0], [2.0, 0.0, 0.0]];
    let x = Mat::from_fn(3, 3, |i, j| rows[i][j]);
    let y = Col::from_fn(3, |i| [1.0, 1.0, -1.0][i]);
    let f = fit(&x, &y, LarsMethod::Lasso, false, 0.75);
    for (b, e) in f.result().coefficients.iter().zip([0.0, 0.25, 0.25]) {
        assert!((b - e).abs() < 1e-14, "{b} vs {e}");
    }
    assert!(kkt_violation(&x, &y, &f, false, 0.75) < 1e-14);
}

/// Plain LARS admits one of several dependent tied predictors.
#[test]
fn plain_lars_skips_dependent_ties() {
    // Rank 1 with one row: the second column cannot enter.
    let x = Mat::from_fn(1, 2, |_, _| 1.0);
    let y = Col::from_fn(1, |_| 3.0);
    let f = fit(&x, &y, LarsMethod::Lar, false, 0.0);
    assert_eq!(f.active(), &[0]);
    assert_eq!(f.result().coefficients[0], 3.0);
    assert_eq!(f.result().coefficients[1], 0.0);

    // The third column repeats the first, after the rank is used up.
    let rows = [[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]];
    let x = Mat::from_fn(2, 3, |i, j| rows[i][j]);
    let y = Col::from_fn(2, |i| [3.0, 1.0][i]);
    let f = fit(&x, &y, LarsMethod::Lar, false, 0.0);
    assert_eq!(f.active(), &[0, 1]);
    for (b, e) in f.result().coefficients.iter().zip([3.0, 1.0, 0.0]) {
        assert!((b - e).abs() < 1e-14, "{b} vs {e}");
    }
}

/// `n_nonzero_coefs` at a tie: the segment of the first predictor has length
/// zero because the second one has to enter at the same knot.
#[test]
fn active_limit_at_a_tie() {
    let x = Mat::from_fn(2, 2, |i, j| f64::from(u8::from(i == j)));
    let y = Col::from_fn(2, |_| 1.0);
    for (limit, active) in [(0, vec![]), (1, vec![0])] {
        let f = LarsRegressor::builder()
            .with_intercept(false)
            .n_nonzero_coefs(limit)
            .build()
            .fit(&x, &y)
            .unwrap();
        assert_eq!(f.active(), active);
        assert!(f.result().coefficients.iter().all(|b| *b == 0.0));
    }
}

//! Checks of the second-order solves, for DiffSL equations and for C callbacks.
// the loops use the indices of the formulas
#![allow(clippy::needless_range_loop)]

use super::{
    all_ode_solvers, assert_close, batched_vector_tensor, lane_f64, lane_matrix, matrix_tensor,
    set_tolerances, value_f64, vector_tensor,
};
use diffsol_c::{
    tensor::{Tensor, TensorView},
    Adjoint2CheckpointWrapper, DiffsolRtError, OdeSolverType, OdeWrapper, SolutionWrapper,
    Vjp2CheckpointWrapper,
};
use ndarray::Array2;

// The logistic equation `dy/dt = r y (1 - y)`, `y(0) = y0`, with the parameters `(r, y0)` and the
// outputs `y` and `y^2`

pub const P: [f64; 2] = [2.0, 0.1];
pub const T_EVAL: [f64; 3] = [0.4, 1.0, 1.7];
/// The Hessian of the loss with respect to the outputs at time `j`, divided by `j + 1`
pub const LOSS_HESSIAN: [[f64; 2]; 2] = [[1.0, 0.5], [0.5, 2.0]];
/// The direction lanes of the seed
pub const SEED: [[f64; 2]; 3] = [[1.0, 0.0], [0.5, -0.2], [-1.0, 0.3]];
pub const UNIT: [[f64; 2]; 2] = [[1.0, 0.0], [0.0, 1.0]];

/// Check that the error is less than `tol`, relative to `expected` if it is larger than 1.
pub fn check(actual: f64, expected: f64, tol: f64, label: &str) {
    assert_close(actual, expected, tol * expected.abs().max(1.0), label);
}

pub fn seed_tensor(seed: Option<&[[f64; 2]]>) -> Option<Tensor> {
    seed.map(|s| batched_vector_tensor(&s.iter().map(|v| &v[..]).collect::<Vec<_>>()))
}

/// The pairs of `n` directions that a solve uses by default
pub fn upper_pairs(n: usize) -> Vec<(usize, usize)> {
    (0..n).flat_map(|k| (k..n).map(move |l| (k, l))).collect()
}

/// The outputs of [LOGISTIC] at a time, and their first and second derivatives.
pub struct Exact {
    pub out: [f64; 2],
    /// `[output][parameter]`
    pub first: [[f64; 2]; 2],
    /// `[output][parameter][parameter]`
    pub second: [[[f64; 2]; 2]; 2],
}

pub fn exact(t: f64) -> Exact {
    let [r, y0] = P;
    let e = (r * t).exp();
    let d = 1.0 - y0 + y0 * e;
    let y = y0 * e / d;
    let dy = [t * y * (1.0 - y), e / (d * d)];
    let mixed = t * (1.0 - 2.0 * y) * dy[1];
    let ddy = [
        [t * t * y * (1.0 - y) * (1.0 - 2.0 * y), mixed],
        [mixed, -2.0 * e * (e - 1.0) / (d * d * d)],
    ];
    let mut ddz = [[0.0; 2]; 2];
    for k in 0..2 {
        for l in 0..2 {
            ddz[k][l] = 2.0 * (dy[k] * dy[l] + y * ddy[k][l]);
        }
    }
    Exact {
        out: [y, y * y],
        first: [dy, dy.map(|dy| 2.0 * y * dy)],
        second: [ddy, ddz],
    }
}

/// `a^T h b`
pub fn bilinear(h: &[[f64; 2]; 2], a: &[f64; 2], b: &[f64; 2]) -> f64 {
    let mut sum = 0.0;
    for k in 0..2 {
        for l in 0..2 {
            sum += a[k] * h[k][l] * b[l];
        }
    }
    sum
}

pub fn dot(a: &[f64; 2], b: &[f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

/// The gradient and the Hessian of the loss `sum_j (j + 1) / 2 u_j^T H u_j`.
pub fn exact_loss_derivatives() -> ([f64; 2], [[f64; 2]; 2]) {
    let (mut gradient, mut hessian) = ([0.0; 2], [[0.0; 2]; 2]);
    for (j, &t) in T_EVAL.iter().enumerate() {
        let u = exact(t);
        let weight = (j + 1) as f64;
        for a in 0..2 {
            let dg = weight * dot(&LOSS_HESSIAN[a], &u.out);
            for k in 0..2 {
                gradient[k] += dg * u.first[a][k];
                for l in 0..2 {
                    hessian[k][l] += dg * u.second[a][k][l];
                    for b in 0..2 {
                        hessian[k][l] +=
                            weight * LOSS_HESSIAN[a][b] * u.first[a][k] * u.first[b][l];
                    }
                }
            }
        }
    }
    (gradient, hessian)
}

/// `dgdu_eval` and `d2gdu2_eval` for the loss of [exact_loss_derivatives]
pub fn loss_inputs(ys: &Array2<f64>) -> (Vec<f64>, Vec<f64>) {
    let (mut dgdu, mut d2gdu2) = (Vec::new(), Vec::new());
    for j in 0..ys.ncols() {
        let weight = (j + 1) as f64;
        for row in &LOSS_HESSIAN {
            dgdu.push(weight * dot(row, &[ys[(0, j)], ys[(1, j)]]));
        }
        // (the block is symmetric)
        d2gdu2.extend(LOSS_HESSIAN.iter().flatten().map(|h| weight * h));
    }
    (dgdu, d2gdu2)
}

/// The two methods for the gradient and the Hessian-vector products of a loss on the outputs. They
/// have the same arguments and results.
#[derive(Clone, Copy, Debug)]
pub enum Split {
    /// the continuous adjoint
    Adjoint2,
    /// back through the solver steps
    Vjp2,
}

pub const SPLITS: [Split; 2] = [Split::Adjoint2, Split::Vjp2];

pub enum SplitCheckpoint {
    Adjoint2(Adjoint2CheckpointWrapper),
    Vjp2(Vjp2CheckpointWrapper),
}

impl Split {
    pub fn forward(
        self,
        ode: &OdeWrapper,
        params: TensorView<'_>,
        t_eval: TensorView<'_>,
        seed: Option<TensorView<'_>>,
    ) -> Result<(SolutionWrapper, SplitCheckpoint), DiffsolRtError> {
        Ok(match self {
            Split::Adjoint2 => {
                let (solution, checkpoint) = ode.solve_adjoint2_fwd(params, t_eval, seed)?;
                (solution, SplitCheckpoint::Adjoint2(checkpoint))
            }
            Split::Vjp2 => {
                let (solution, checkpoint) = ode.solve_vjp2_fwd(params, t_eval, seed)?;
                (solution, SplitCheckpoint::Vjp2(checkpoint))
            }
        })
    }
}

impl SplitCheckpoint {
    pub fn backward(
        &self,
        ode: &OdeWrapper,
        dgdu: TensorView<'_>,
        d2gdu2: TensorView<'_>,
    ) -> Result<(Tensor, Tensor), DiffsolRtError> {
        match self {
            SplitCheckpoint::Adjoint2(c) => ode.solve_adjoint2_bkwd(c, dgdu, d2gdu2),
            SplitCheckpoint::Vjp2(c) => ode.solve_vjp2_bkwd(c, dgdu, d2gdu2),
        }
    }
}

/// Check the gradient and the products of the loss of [exact_loss_derivatives], for the two
/// methods.
pub fn check_split_adjoint(ode: &OdeWrapper, seed: Option<&[[f64; 2]]>, label: &str) {
    for split in SPLITS {
        check_split(ode, split, seed, &format!("{label} {split:?}"));
    }
}

fn check_split(ode: &OdeWrapper, split: Split, seed: Option<&[[f64; 2]]>, label: &str) {
    let seed_tensor = seed_tensor(seed);
    let (solution, checkpoint) = split
        .forward(
            ode,
            vector_tensor(&P).view(),
            vector_tensor(&T_EVAL).view(),
            seed_tensor.as_ref().map(|s| s.view()),
        )
        .unwrap();
    assert!(solution.get_sens().unwrap().is_empty());
    assert_eq!(lane_f64(&solution.get_ts().unwrap(), 0), T_EVAL);
    let (dgdu, d2gdu2) = loss_inputs(&lane_matrix(&solution.get_ys().unwrap(), 0));
    let (gradient, hessian) = exact_loss_derivatives();
    let directions = seed.unwrap_or(&UNIT);
    // the checkpoint can be used again
    for _ in 0..2 {
        let (actual_gradient, products) = checkpoint
            .backward(
                ode,
                matrix_tensor(2, T_EVAL.len(), &dgdu).view(),
                matrix_tensor(2, 2 * T_EVAL.len(), &d2gdu2).view(),
            )
            .unwrap();
        assert_eq!(actual_gradient.shape(), &[2, 1, 1]);
        assert_eq!(products.shape(), &[2, directions.len(), 1]);
        for p in 0..2 {
            let actual = value_f64(&actual_gradient, &[p, 0, 0]);
            check(actual, gradient[p], 2e-5, &format!("{label} gradient {p}"));
            for (k, v) in directions.iter().enumerate() {
                let actual = value_f64(&products, &[p, k, 0]);
                let label = format!("{label} product {p} {k}");
                check(actual, bilinear(&hessian, &UNIT[p], v), 1e-4, &label);
            }
        }
    }
}

/// Check the first- and second-order forward sensitivities.
pub fn check_forward(
    ode: &OdeWrapper,
    seed: Option<&[[f64; 2]]>,
    pairs: Option<&[(usize, usize)]>,
    label: &str,
) {
    let seed_tensor = seed_tensor(seed);
    let solution = ode
        .solve_fwd_sens2(
            vector_tensor(&P).view(),
            vector_tensor(&T_EVAL).view(),
            seed_tensor.as_ref().map(|s| s.view()),
            pairs,
        )
        .unwrap();
    let directions = seed.unwrap_or(&UNIT);
    let all_pairs = upper_pairs(directions.len());
    let pairs = pairs.unwrap_or(&all_pairs);
    let ys = solution.get_ys().unwrap();
    let sens = solution.get_sens().unwrap();
    let sens2 = solution.get_sens2().unwrap();
    assert_eq!(sens.len(), directions.len());
    assert_eq!(sens2.len(), pairs.len());
    for (j, &t) in T_EVAL.iter().enumerate() {
        let expected = exact(t);
        for i in 0..2 {
            let at = [i, j, 0];
            check(value_f64(&ys, &at), expected.out[i], 1e-6, label);
            for (s, v) in sens.iter().zip(directions) {
                let expected = dot(&expected.first[i], v);
                check(value_f64(s, &at), expected, 1e-5, &format!("{label} sens"));
            }
            for (s, &(k, l)) in sens2.iter().zip(pairs) {
                assert_eq!(s.shape(), &[2, T_EVAL.len(), 1]);
                let expected = bilinear(&expected.second[i], &directions[k], &directions[l]);
                let label = format!("{label} sens2 out {i} t {t} pair ({k}, {l})");
                check(value_f64(s, &at), expected, 1e-4, &label);
            }
        }
    }
}

/// Check the integrals of the outputs to the last time, and their derivatives, against Simpson's
/// rule for the analytical values.
pub fn check_continuous_adjoint(ode: &OdeWrapper, seed: Option<&[[f64; 2]]>, label: &str) {
    let final_time = 1.7;
    const N: usize = 400;
    let h = final_time / N as f64;
    let points: Vec<(f64, Exact)> = (0..=N)
        .map(|i| {
            let weight = match i {
                0 | N => 1.0,
                i if i % 2 == 1 => 4.0,
                _ => 2.0,
            };
            (weight * h / 3.0, exact(i as f64 * h))
        })
        .collect();
    let integrate = |f: &dyn Fn(&Exact) -> f64| points.iter().map(|(w, e)| w * f(e)).sum::<f64>();

    let seed_tensor = seed_tensor(seed);
    let (integral, gradient, products) = ode
        .solve_continuous_adjoint2(
            vector_tensor(&P).view(),
            final_time,
            seed_tensor.as_ref().map(|s| s.view()),
        )
        .unwrap();
    let directions = seed.unwrap_or(&UNIT);
    assert_eq!(gradient.shape(), &[2, 2, 1]);
    assert_eq!(products.len(), 2);
    for i in 0..2 {
        assert_eq!(products[i].shape(), &[2, directions.len(), 1]);
        let expected = integrate(&|e| e.out[i]);
        check(lane_f64(&integral, 0)[i], expected, 1e-5, label);
        for p in 0..2 {
            let expected = integrate(&|e| e.first[i][p]);
            let actual = value_f64(&gradient, &[p, i, 0]);
            check(actual, expected, 2e-5, &format!("{label} gradient {i} {p}"));
            for (k, v) in directions.iter().enumerate() {
                let expected = integrate(&|e| bilinear(&e.second[i], &UNIT[p], v));
                let actual = value_f64(&products[i], &[p, k, 0]);
                check(
                    actual,
                    expected,
                    1e-4,
                    &format!("{label} product {i} {p} {k}"),
                );
            }
        }
    }
}

/// The gradient of `sum_j |y_j|^2 / 2` from the first-order adjoint.
pub fn first_order_split(ode: &OdeWrapper, p: &[f64], t_eval: &[f64]) -> Vec<f64> {
    let (solution, checkpoint) = ode
        .solve_adjoint_fwd(vector_tensor(p).view(), vector_tensor(t_eval).view())
        .unwrap();
    let ys: Vec<f64> = lane_matrix(&solution.get_ys().unwrap(), 0)
        .into_iter()
        .collect();
    let gradient = ode
        .solve_adjoint_bkwd(
            &solution,
            &checkpoint,
            matrix_tensor(1, ys.len(), &ys).view(),
        )
        .unwrap();
    lane_matrix(&gradient, 0).into_iter().collect()
}

/// Check all the second-order solves of the logistic model, with and without a seed, for all the
/// solvers.
pub fn check_logistic_ode(ode: &OdeWrapper, name: &str) {
    set_tolerances(ode, 1e-9, 1e-8, 1e-8);
    for ode_solver in all_ode_solvers() {
        ode.set_ode_solver(ode_solver).unwrap();
        for seed in [None, Some(&SEED[..]), Some(&SEED[1..2])] {
            let label = format!("{ode_solver:?} {name} {seed:?}");
            check_forward(ode, seed, None, &label);
            check_split_adjoint(ode, seed, &label);
            check_continuous_adjoint(ode, seed, &label);
        }
        check_forward(ode, Some(&SEED), Some(&[(2, 1), (0, 0)]), "seed and pairs");
        // the seed and the pairs are for one solve only
        check_forward(ode, None, None, "after a seed");
    }
}

/// Compare the second-order results at the parameters `p` with central differences of the
/// first-order results, for all the solvers. The model has one output.
///
/// With `stop`, the solve stops at a root before the last time.
pub fn check_finite_differences(ode: &OdeWrapper, p: &[f64; 4], has_mass: bool, stop: bool) {
    const H: f64 = 1e-3;
    let t_eval = [0.3, 0.6, 0.9, 1.1, 1.35, 1.5];
    let final_time = 1.5;
    let params = vector_tensor(p);
    let times = vector_tensor(&t_eval);
    let pairs = upper_pairs(p.len());

    // The first-order results at `P + H e_l` and `P - H e_l`, for each parameter l. The
    // differences divide the error of the first-order results by 2 H, so use an accurate method
    // for all the solvers, and the forward sensitivities for the gradient of the loss.
    set_tolerances(ode, 1e-9, 1e-9, 1e-9);
    let first_order = |l: usize, step: f64| {
        let mut p = *p;
        p[l] += step;
        let params = vector_tensor(&p);
        let solution = ode
            .solve_fwd_sens(params.view(), times.view(), None)
            .unwrap();
        let ys = lane_matrix(&solution.get_ys().unwrap(), 0);
        let sens: Vec<_> = solution
            .get_sens()
            .unwrap()
            .iter()
            .map(|s| lane_matrix(s, 0))
            .collect();
        let loss: Vec<f64> = sens.iter().map(|s| (s * &ys).sum()).collect();
        let (_, integral) = ode
            .solve_continuous_adjoint(params.view(), final_time)
            .unwrap();
        (sens, loss, lane_matrix(&integral, 0))
    };
    let reference: Vec<_> = (0..p.len())
        .map(|l| (first_order(l, H), first_order(l, -H)))
        .collect();
    let diff = |plus: f64, minus: f64| (plus - minus) / (2.0 * H);

    set_tolerances(ode, 1e-8, 1e-8, 1e-8);
    for ode_solver in all_ode_solvers() {
        if has_mass && matches!(ode_solver, OdeSolverType::Tsit45) {
            // the explicit solver has no support for a mass matrix
            continue;
        }
        ode.set_ode_solver(ode_solver).unwrap();
        let forward = ode
            .solve_fwd_sens2(params.view(), times.view(), None, None)
            .unwrap();
        let ts = lane_f64(&forward.get_ts().unwrap(), 0);
        let nt = ts.len();
        if stop {
            assert!(nt < t_eval.len(), "the solve must stop at the root");
        } else {
            assert_eq!(ts, t_eval);
        }
        let ys = lane_matrix(&forward.get_ys().unwrap(), 0);
        let sens = forward.get_sens().unwrap();
        let sens2 = forward.get_sens2().unwrap();
        assert_eq!(sens2.len(), pairs.len());

        let split_results = SPLITS.map(|split| {
            let (solution, checkpoint) = split
                .forward(ode, params.view(), times.view(), None)
                .unwrap();
            let dgdu: Vec<f64> = lane_matrix(&solution.get_ys().unwrap(), 0)
                .into_iter()
                .collect();
            assert_eq!(dgdu.len(), nt);
            let (gradient, products) = checkpoint
                .backward(
                    ode,
                    matrix_tensor(1, nt, &dgdu).view(),
                    matrix_tensor(1, nt, &vec![1.0; nt]).view(),
                )
                .unwrap();
            (split, gradient, products)
        });
        let (integral, integral_gradient, integral_products) = ode
            .solve_continuous_adjoint2(params.view(), final_time, None)
            .unwrap();
        let (expected_integral, expected_gradient) = ode
            .solve_continuous_adjoint(params.view(), final_time)
            .unwrap();
        let check = |actual: f64, expected: f64, what: &str| {
            let label = format!("{ode_solver:?} mass {has_mass} stop {stop} {what}");
            check(actual, expected, 2e-3, &label);
        };
        check(
            lane_f64(&integral, 0)[0],
            lane_f64(&expected_integral, 0)[0],
            "integral",
        );
        let split = first_order_split(ode, p, &t_eval);
        for (k, &split) in split.iter().enumerate() {
            for (method, gradient, _) in &split_results {
                let what = format!("{method:?} gradient");
                check(value_f64(gradient, &[k, 0, 0]), split, &what);
            }
            let expected = value_f64(&expected_gradient, &[k, 0, 0]);
            check(
                value_f64(&integral_gradient, &[k, 0, 0]),
                expected,
                "integral gradient",
            );
        }

        for (l, (plus, minus)) in reference.iter().enumerate() {
            for k in 0..p.len() {
                let pair = (k.min(l), k.max(l));
                let pair = pairs.iter().position(|&p| p == pair).unwrap();
                let mut loss = 0.0;
                for col in 0..nt {
                    let actual = value_f64(&sens2[pair], &[0, col, 0]);
                    let expected = diff(plus.0[k][(0, col)], minus.0[k][(0, col)]);
                    check(actual, expected, &format!("forward ({k}, {l}) {col}"));
                    let sens = |i: usize| value_f64(&sens[i], &[0, col, 0]);
                    loss += sens(k) * sens(l) + ys[(0, col)] * actual;
                }
                for (method, _, products) in &split_results {
                    let product = value_f64(products, &[k, l, 0]);
                    check(
                        product,
                        diff(plus.1[k], minus.1[k]),
                        &format!("{method:?} ({k}, {l})"),
                    );
                    // the forward and the reverse methods agree
                    check(product, loss, &format!("forward and {method:?} ({k}, {l})"));
                }
                let actual = value_f64(&integral_products[0], &[k, l, 0]);
                let expected = diff(plus.2[(k, 0)], minus.2[(k, 0)]);
                check(actual, expected, &format!("continuous ({k}, {l})"));
            }
        }
    }
}

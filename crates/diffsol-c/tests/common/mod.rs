#![allow(dead_code)]

pub mod second_order;

use diffsol_c::{
    tensor::Tensor, JitBackendType, MatrixType, OdeSolverType, OdeWrapper, SolutionWrapper,
};

pub const ASSERT_TOL: f64 = 1e-5;
pub const LOGISTIC_X0: f64 = 0.1;

#[cfg(not(miri))]
pub const ALL_MATRIX_TYPES: [MatrixType; 3] = [
    MatrixType::NalgebraDense,
    MatrixType::FaerDense,
    MatrixType::FaerSparse,
];

// TODO: add `MatrixType::FaerSparse` again when dyn-stack has a fix. The sparse LU of faer uses
// `dyn_stack::MemStack::collect` (dyn-stack 0.13.2), which is UB under Tree Borrows:
// https://codeberg.org/sarah-quinones/dyn-stack
#[cfg(miri)]
pub const ALL_MATRIX_TYPES: [MatrixType; 2] = [MatrixType::NalgebraDense, MatrixType::FaerDense];

/// The logistic model with the growth rate `r` as input.
pub const LOGISTIC_CODE: &str = "
    in_i { r = 1 }
    k { r * 1 }
    u_i { y = 0.1 }
    F_i { k * y * (1 - y) }
    out_i { y }
";

pub fn all_ode_solvers() -> [OdeSolverType; 4] {
    [
        OdeSolverType::Bdf,
        OdeSolverType::Esdirk34,
        OdeSolverType::TrBdf2,
        OdeSolverType::Tsit45,
    ]
}

/// True when the tests run under Miri and `DIFFSOL_MIRI_FULL` was not set at compile time.
///
/// For the full tests under Miri, compile with the variable set:
/// `DIFFSOL_MIRI_FULL=1 cargo +nightly miri test ...`.
pub const MIRI_REDUCED: bool = cfg!(miri) && option_env!("DIFFSOL_MIRI_FULL").is_none();

/// All the `items`. If [`MIRI_REDUCED`], only the item at index `pick` (modulo the length).
///
/// A test that loops over matrix types and solvers uses the same `pick` for both, so that it
/// uses one pair. Give each test a different `pick`, so that the tests together use each
/// matrix type and each solver.
pub fn test_items<T: Copy>(items: &[T], pick: usize) -> Vec<T> {
    if MIRI_REDUCED {
        vec![items[pick % items.len()]]
    } else {
        items.to_vec()
    }
}

pub fn available_jit_backends() -> Vec<JitBackendType> {
    let backends: &[JitBackendType] = &[
        #[cfg(feature = "diffsl-cranelift")]
        JitBackendType::Cranelift,
        #[cfg(feature = "diffsl-llvm")]
        JitBackendType::Llvm,
    ];
    backends.to_vec()
}

/// An `[n, 1]` array: one lane of values, for example `params`, `y` or `t_eval`.
pub fn vector_tensor(values: &[f64]) -> Tensor {
    batched_vector_tensor(&[values])
}

/// An `[n, nlanes]` array from `nlanes` lanes of `n` values.
pub fn batched_vector_tensor(lanes: &[&[f64]]) -> Tensor {
    let n = lanes.first().map_or(0, |lane| lane.len());
    assert!(
        lanes.iter().all(|lane| lane.len() == n),
        "lanes must have the same length"
    );
    Tensor::from_vec(lanes.concat(), &[n, lanes.len()])
}

/// A `[rows, cols, 1]` array (one lane) from column-major values.
pub fn matrix_tensor(rows: usize, cols: usize, values_col_major: &[f64]) -> Tensor {
    // one lane: `[rows, cols, 1]`, in the column-major order of the values
    Tensor::from_vec(values_col_major.to_vec(), &[rows, cols, 1])
}

pub fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let err = (actual - expected).abs();
    assert!(
        err <= tol,
        "{label}: expected {expected:.8}, got {actual:.8}, abs err {err:.8} > {tol:.8}"
    );
}

pub fn logistic_state(x0: f64, r: f64, t: f64) -> f64 {
    let exp_rt = (r * t).exp();
    (x0 * exp_rt) / (1.0 - x0 + x0 * exp_rt)
}

pub fn logistic_state_dr(x0: f64, r: f64, t: f64) -> f64 {
    let x = logistic_state(x0, r, t);
    t * x * (1.0 - x)
}

pub fn logistic_integral(x0: f64, r: f64, t: f64) -> f64 {
    let a = (1.0 - x0) / x0;
    t + ((1.0 + a * (-r * t).exp()).ln() - (1.0 + a).ln()) / r
}

pub fn logistic_integral_dr(x0: f64, r: f64, t: f64) -> f64 {
    let a = (1.0 - x0) / x0;
    let exp_term = (-r * t).exp();
    let numerator = (1.0 + a * exp_term).ln() - (1.0 + a).ln();
    let numerator_dr = -a * t * exp_term / (1.0 + a * exp_term);
    (r * numerator_dr - numerator) / (r * r)
}

pub fn hybrid_logistic_period(r: f64) -> f64 {
    81.0_f64.ln() / r
}

pub fn hybrid_logistic_state(r: f64, t: f64) -> f64 {
    let tau = hybrid_logistic_period(r);
    let cycles = (t / tau).floor();
    let local_t = t - cycles * tau;
    logistic_state(LOGISTIC_X0, r, local_t)
}

pub fn hybrid_logistic_state_dr(r: f64, t: f64) -> f64 {
    let tau = hybrid_logistic_period(r);
    let cycles = (t / tau).floor();
    let local_t = t - cycles * tau;
    let x = hybrid_logistic_state(r, t);
    (local_t + cycles * tau) * x * (1.0 - x)
}

/// The value of `tensor` at `index` as `f64`. The array has the scalar type of the solver, `f32`
/// or `f64`.
pub fn value_f64(tensor: &Tensor, index: &[usize]) -> f64 {
    match tensor.index::<f64>(index) {
        Ok(&value) => value,
        Err(_) => *tensor.index::<f32>(index).unwrap() as f64,
    }
}

/// Lane `lane` of a `[n, nlanes]` array, or the values of a 1D array (lane 0), as `f64` values.
pub fn lane_f64(tensor: &Tensor, lane: usize) -> Vec<f64> {
    match tensor.shape() {
        [n] => (0..*n).map(|i| value_f64(tensor, &[i])).collect(),
        [n, _] => (0..*n).map(|i| value_f64(tensor, &[i, lane])).collect(),
        shape => panic!("expected a 1D or 2D array, got the shape {shape:?}"),
    }
}

/// Lane `lane` of a `[nrows, ncols, nlanes]` array as an `f64` matrix.
pub fn lane_matrix(tensor: &Tensor, lane: usize) -> ndarray::Array2<f64> {
    let shape = tensor.shape();
    ndarray::Array2::from_shape_fn((shape[0], shape[1]), |(i, j)| {
        value_f64(tensor, &[i, j, lane])
    })
}

pub fn assert_solution_tail(
    solution: &SolutionWrapper,
    expected_ts: &[f64],
    x0: f64,
    r: f64,
    tol: f64,
) {
    let ys_tensor = solution.get_ys().unwrap();
    let ys = lane_matrix(&ys_tensor, 0);
    let ts = lane_f64(&solution.get_ts().unwrap(), 0);

    assert_eq!(ys.nrows(), 1, "expected a single state/output row");
    assert!(
        ys.ncols() >= expected_ts.len(),
        "expected at least {} columns, got {}",
        expected_ts.len(),
        ys.ncols()
    );
    assert!(
        ts.len() >= expected_ts.len(),
        "expected at least {} time points, got {}",
        expected_ts.len(),
        ts.len()
    );

    let start = ts
        .windows(expected_ts.len())
        .enumerate()
        .filter_map(|(start, window)| {
            window
                .iter()
                .zip(expected_ts.iter())
                .all(|(&actual, &expected)| (actual - expected).abs() <= tol)
                .then_some(start)
        })
        .next_back()
        .unwrap_or_else(|| {
            panic!(
                "could not find expected time window {:?} inside actual times {:?}",
                expected_ts, ts
            )
        });

    for (i, &t) in expected_ts.iter().enumerate() {
        assert_close(ts[start + i], t, tol, "solution time");
        assert_close(
            ys[(0, start + i)],
            logistic_state(x0, r, t),
            tol,
            &format!("solution value[{i}]"),
        );
    }
}

/// The message of the error in `result`.
pub fn err_string<T>(result: Result<T, diffsol_c::DiffsolRtError>) -> String {
    match result {
        Ok(_) => panic!("expected an error"),
        Err(err) => err.to_string(),
    }
}

/// Set the relative and absolute tolerances of the state, of the sensitivities and the parameter
/// gradient, and of the output.
pub fn set_tolerances(ode: &OdeWrapper, tol: f64, sens_tol: f64, out_tol: f64) {
    ode.set_rtol(tol).unwrap();
    ode.set_atol(tol).unwrap();
    ode.set_sens_rtol(Some(sens_tol)).unwrap();
    ode.set_sens_atol(Some(sens_tol)).unwrap();
    ode.set_param_rtol(Some(sens_tol)).unwrap();
    ode.set_param_atol(Some(sens_tol)).unwrap();
    ode.set_out_rtol(Some(out_tol)).unwrap();
    ode.set_out_atol(Some(out_tol)).unwrap();
}

/// A hybrid model where the rhs, the stop, the reset and the output use `N`, with roots that
/// depend on the state: root 1 is active for `N = 0`, and root 2 for `N = 1`.
pub const MODEL_INDEX_ODE: &str = "
    in_i { p0 = 1.0, p1 = 0.9, p2 = 0.8, q = 0.5 }
    u_i { y = 1 }
    F_i { in_i[N] * y * (1 - 0.05 * y) }
    stop_i { 1, y - 2 * in_i[N], y - 3.5 * in_i[N] }
    reset_i { y * (1 + 0.1 * in_i[N]) + 0.05 * q * t }
    out_i { in_i[N] * y + 0.1 * q * y * y }
";

/// As [MODEL_INDEX_ODE], with a mass matrix and an algebraic state.
pub const MODEL_INDEX_DAE: &str = "
    in_i { p0 = 1.0, p1 = 0.9, p2 = 0.8, q = 0.5 }
    u_i { y = 1, z = 1.05 }
    dudt_i { dydt = 0, dzdt = 0 }
    M_i { 2 * dydt, 0 }
    F_i { 2 * in_i[N] * y * (1 - 0.05 * z), z - y - 0.1 * q * in_i[N] * y * y }
    stop_i { 1, z - 2 * in_i[N], z - 3.5 * in_i[N] }
    reset_i { y * (1 + 0.1 * in_i[N]) + 0.05 * q * t + 0.01 * z, z }
    out_i { in_i[N] * z + 0.1 * q * y * y }
";

/// Compare the gradients of a VJP solve with the forward sensitivities, for two losses that are
/// weighted sums of the output (one row). The two backward passes use the same checkpoint, after a
/// solve with other parameters. Returns the number of times of the solution.
pub fn assert_vjp_matches_fwd_sens(
    ode: &OdeWrapper,
    params: &[f64],
    t_eval: &[f64],
    tol: f64,
    label: &str,
) -> usize {
    let (params_t, t_eval_t) = (vector_tensor(params), vector_tensor(t_eval));
    let forward = ode
        .solve_fwd_sens(params_t.view(), t_eval_t.view(), None)
        .unwrap();
    let sens = forward.get_sens().unwrap();
    let (solution, checkpoint) = ode.solve_vjp_fwd(params_t.view(), t_eval_t.view()).unwrap();
    let forward_ts = lane_f64(&forward.get_ts().unwrap(), 0);
    let ts = lane_f64(&solution.get_ts().unwrap(), 0);
    let forward_ys = lane_matrix(&forward.get_ys().unwrap(), 0);
    let ys = lane_matrix(&solution.get_ys().unwrap(), 0);
    let nt = ts.len();
    assert_eq!((forward_ts.len(), ys.dim()), (nt, (1, nt)), "{label}");
    for i in 0..nt {
        assert_close(ts[i], forward_ts[i], tol, &format!("{label} time {i}"));
        let what = format!("{label} value {i}");
        assert_close(ys[(0, i)], forward_ys[(0, i)], tol, &what);
    }

    let other: Vec<f64> = params.iter().map(|p| 1.1 * p).collect();
    ode.solve_dense(vector_tensor(&other).view(), t_eval_t.view())
        .unwrap();
    for (loss, (w0, w1)) in [(0.4, 0.3), (1.0, -0.7)].into_iter().enumerate() {
        let weights: Vec<f64> = (0..nt).map(|i| w0 + w1 * i as f64).collect();
        let gradient = ode
            .solve_vjp_bkwd(&checkpoint, matrix_tensor(1, nt, &weights).view())
            .unwrap();
        let gradient = lane_matrix(&gradient, 0);
        assert_eq!(gradient.dim(), (params.len(), 1), "{label}");
        for (j, sens) in sens.iter().enumerate() {
            let sens = lane_matrix(sens, 0);
            let expected: f64 = (0..nt).map(|i| weights[i] * sens[(0, i)]).sum();
            let what = format!("{label} loss {loss} gradient {j}");
            assert_close(gradient[(j, 0)], expected, tol, &what);
        }
    }
    nt
}

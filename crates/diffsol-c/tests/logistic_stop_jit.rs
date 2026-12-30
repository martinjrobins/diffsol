#![cfg(feature = "diffsl-llvm")]

mod common;
use common::lane_matrix;

use common::{
    assert_close, lane_f64, logistic_integral, matrix_tensor, vector_tensor, ASSERT_TOL,
    LOGISTIC_X0,
};
use diffsol_c::{
    JitBackendType, LinearSolverType, MatrixType, OdeSolverType, OdeWrapper, ScalarType,
};

fn make_no_reset_stop_ode(ode_solver: OdeSolverType) -> OdeWrapper {
    let logistic_stop_model = r#"
        in_i { r = 1, k = 1, y0 = 0.1 }
        u_i { y = y0 }
        dudt_i { dydt = 0 }
        F_i { r * y * (1.0 - y / k) }
        stop_i { y - 0.6 }
        out_i { r * y }
    "#;
    let ode = OdeWrapper::new_jit(
        logistic_stop_model,
        JitBackendType::Llvm,
        ScalarType::F64,
        MatrixType::NalgebraDense,
        LinearSolverType::Default,
        ode_solver,
        false,
        1,
    )
    .unwrap();
    ode.set_rtol(1e-8).unwrap();
    ode.set_atol(1e-8).unwrap();
    ode.set_sens_rtol(Some(1e-6)).unwrap();
    ode.set_sens_atol(Some(1e-6)).unwrap();
    ode.set_param_rtol(Some(1e-6)).unwrap();
    ode.set_param_atol(Some(1e-6)).unwrap();
    ode.set_out_rtol(Some(1e-6)).unwrap();
    ode.set_out_atol(Some(1e-6)).unwrap();
    ode
}

fn logistic_stop_time(x0: f64, r: f64, k: f64, y_stop: f64) -> f64 {
    let initial_odds = x0 / (k - x0);
    let stop_odds = y_stop / (k - y_stop);
    (stop_odds / initial_odds).ln() / r
}

/// The gradient of `J = ∫₀^τ r x dt` with respect to `(r, k, x0)`, with the stop time `τ` at
/// `x(τ) = y_stop`. As `r x dt = dx / (1 - x / k)`, `J = k ln((k - x0) / (k - y_stop))`, which
/// does not depend on `r`.
fn logistic_stop_integral_grad(x0: f64, k: f64, y_stop: f64) -> [f64; 3] {
    [
        0.0,
        ((k - x0) / (k - y_stop)).ln() + k / (k - x0) - k / (k - y_stop),
        -k / (k - x0),
    ]
}

#[test]
fn bdf_no_reset_stop_terminates_forward_solves_at_first_root() {
    let params = [2.0, 1.0, LOGISTIC_X0];
    let final_time = 2.0;
    let root_time = logistic_stop_time(LOGISTIC_X0, params[0], params[1], 0.6);
    let t_eval = [0.5, 1.0, 1.5, final_time];

    let ode = make_no_reset_stop_ode(OdeSolverType::Bdf);
    let solution = ode
        .solve(vector_tensor(&params).view(), final_time)
        .unwrap();
    let ts = lane_f64(&solution.get_ts().unwrap(), 0);
    let ys = solution.get_ys().unwrap();
    let ys = lane_matrix(&ys, 0);
    assert_close(*ts.last().unwrap(), root_time, 5e-4, "solve stop time");
    assert_close(
        ys[(0, ys.ncols() - 1)],
        params[0] * 0.6,
        5e-4,
        "solve stop value",
    );
    assert!(*ts.last().unwrap() < final_time);

    let dense_solution = ode
        .solve_dense(vector_tensor(&params).view(), vector_tensor(&t_eval).view())
        .unwrap();
    let dense_ts = lane_f64(&dense_solution.get_ts().unwrap(), 0);
    let dense_ys = dense_solution.get_ys().unwrap();
    let dense_ys = lane_matrix(&dense_ys, 0);
    assert_eq!(dense_ts.len(), 3);
    assert_close(dense_ts[0], 0.5, ASSERT_TOL, "dense first time");
    assert_close(dense_ts[1], 1.0, ASSERT_TOL, "dense second time");
    assert_close(dense_ts[2], root_time, 5e-4, "dense stop time");
    assert_eq!(dense_ys.ncols(), dense_ts.len());
    assert_close(
        dense_ys[(0, dense_ys.ncols() - 1)],
        params[0] * 0.6,
        5e-4,
        "dense stop value",
    );

    let sens_solution = ode
        .solve_fwd_sens(
            vector_tensor(&params).view(),
            vector_tensor(&t_eval).view(),
            None,
        )
        .unwrap();
    let sens_ts = lane_f64(&sens_solution.get_ts().unwrap(), 0);
    let sens_ys = sens_solution.get_ys().unwrap();
    let sens_ys = lane_matrix(&sens_ys, 0);
    let sens = sens_solution.get_sens().unwrap();
    assert_eq!(sens_ts.len(), dense_ts.len());
    for (i, (&actual, &expected)) in sens_ts.iter().zip(dense_ts.iter()).enumerate() {
        assert_close(actual, expected, 5e-4, &format!("sensitivity time {i}"));
    }
    assert_eq!(sens_ys.ncols(), sens_ts.len());
    assert_eq!(sens.len(), params.len());
    let sens_r = lane_matrix(&sens[0], 0);
    // at the stop x(τ) = 0.6 for all r, so the total derivative of the output r x(τ) is x(τ)
    assert_close(
        sens_r[(0, sens_r.ncols() - 1)],
        0.6,
        5e-4,
        "sensitivity stop value",
    );
    let sens: Vec<_> = sens
        .iter()
        .map(|sens_component| lane_matrix(sens_component, 0))
        .collect();
    for sens_component in &sens {
        assert_eq!(sens_component.ncols(), sens_ts.len());
    }

    let (integral, gradient) = ode
        .solve_continuous_adjoint(vector_tensor(&params).view(), final_time)
        .unwrap();
    let integral = lane_f64(&integral, 0);
    let gradient = lane_matrix(&gradient, 0);
    assert_close(
        integral[0],
        params[0] * logistic_integral(LOGISTIC_X0, params[0], root_time),
        5e-4,
        "continuous adjoint stop integral",
    );
    assert_eq!(gradient.shape(), &[params.len(), 1]);
    let expected = logistic_stop_integral_grad(LOGISTIC_X0, params[1], 0.6);
    for (j, expected) in expected.iter().enumerate() {
        assert_close(
            gradient[(j, 0)],
            *expected,
            5e-4,
            &format!("continuous adjoint stop gradient {j}"),
        );
    }

    let (adjoint_solution, checkpoint) = ode
        .solve_adjoint_fwd(vector_tensor(&params).view(), vector_tensor(&t_eval).view())
        .unwrap();
    let adjoint_ts = lane_f64(&adjoint_solution.get_ts().unwrap(), 0);
    let adjoint_ys = adjoint_solution.get_ys().unwrap();
    let adjoint_ys = lane_matrix(&adjoint_ys, 0);
    assert_eq!(adjoint_ts.len(), dense_ts.len());
    for (i, (&actual, &expected)) in adjoint_ts.iter().zip(dense_ts.iter()).enumerate() {
        assert_close(actual, expected, 5e-4, &format!("adjoint time {i}"));
    }
    assert_eq!(adjoint_ys.ncols(), adjoint_ts.len());

    let gradient = ode
        .solve_adjoint_bkwd(
            &adjoint_solution,
            &checkpoint,
            matrix_tensor(1, adjoint_ts.len(), &vec![0.0; adjoint_ts.len()]).view(),
        )
        .unwrap();
    assert_eq!(lane_matrix(&gradient, 0).shape(), &[params.len(), 1]);

    // a loss with data at every time, the stop time too: the adjoint gradient is the sum of the
    // forward sensitivities with the same weights
    let weights = [0.3, -0.5, 1.0];
    assert_eq!(weights.len(), adjoint_ts.len());
    let gradient = ode
        .solve_adjoint_bkwd(
            &adjoint_solution,
            &checkpoint,
            matrix_tensor(1, weights.len(), &weights).view(),
        )
        .unwrap();
    let gradient = lane_matrix(&gradient, 0);
    for (j, sens_component) in sens.iter().enumerate() {
        let expected: f64 = (0..weights.len())
            .map(|c| weights[c] * sens_component[(0, c)])
            .sum();
        assert_close(
            gradient[(j, 0)],
            expected,
            5e-4,
            &format!("split adjoint stop gradient {j}"),
        );
    }
}

#[test]
fn stop_vjp_matches_forward_sensitivities() {
    let params = [2.0, 1.0, LOGISTIC_X0];
    for ode_solver in common::all_ode_solvers() {
        let ode = make_no_reset_stop_ode(ode_solver);
        let t_eval = [0.5, 1.0, 1.5, 2.0];
        let label = format!("{ode_solver:?} stop VJP");
        let nt = common::assert_vjp_matches_fwd_sens(&ode, &params, &t_eval, 1e-4, &label);
        // the stop is between the second and the third time
        assert_eq!(nt, 3);
    }
}

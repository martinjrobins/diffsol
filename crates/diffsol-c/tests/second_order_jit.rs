//! Second-order sensitivities and adjoints of DiffSL equations.
#![cfg(feature = "diffsl-llvm")]

mod common;

use common::{
    assert_close, batched_vector_tensor, err_string, lane_matrix, matrix_tensor,
    second_order::{
        check, check_continuous_adjoint, check_finite_differences, check_forward,
        check_logistic_ode, check_split_adjoint, exact, loss_inputs, Split, P, SEED, SPLITS,
        T_EVAL,
    },
    set_tolerances, value_f64, vector_tensor, MODEL_INDEX_DAE, MODEL_INDEX_ODE,
};
use diffsol_c::{
    JitBackendType, LinearSolverType, MatrixType, OdeSolverType, OdeWrapper, ScalarType,
};

/// The logistic equation with the initial value as a parameter, and the outputs `y` and `y^2`.
const LOGISTIC: &str = "
    in_i { r = 1, y0 = 0.1 }
    u_i { y = y0 }
    F_i { r * y * (1 - y) }
    out_i { y, y * y }
";
fn new_ode(
    code: &str,
    matrix_type: MatrixType,
    linear_solver: LinearSolverType,
    ode_solver: OdeSolverType,
    second_order: bool,
) -> OdeWrapper {
    OdeWrapper::new_jit(
        code,
        JitBackendType::Llvm,
        ScalarType::F64,
        matrix_type,
        linear_solver,
        ode_solver,
        second_order,
        1,
    )
    .unwrap()
}

fn logistic(ode_solver: OdeSolverType) -> OdeWrapper {
    let (matrix, linear_solver) = (MatrixType::NalgebraDense, LinearSolverType::Default);
    let ode = new_ode(LOGISTIC, matrix, linear_solver, ode_solver, true);
    set_tolerances(&ode, 1e-9, 1e-8, 1e-8);
    ode
}

/// The `seed` of a solve, with one lane for each direction
fn check_logistic(matrix_type: MatrixType, linear_solver: LinearSolverType) {
    // one compilation for all the solvers
    let ode = new_ode(
        LOGISTIC,
        matrix_type,
        linear_solver,
        OdeSolverType::Bdf,
        true,
    );
    check_logistic_ode(&ode, &format!("{matrix_type:?}"));
}

#[test]
fn logistic_nalgebra_dense_matches_analytical_second_derivatives() {
    check_logistic(MatrixType::NalgebraDense, LinearSolverType::Default);
}

#[test]
fn logistic_faer_dense_matches_analytical_second_derivatives() {
    check_logistic(MatrixType::FaerDense, LinearSolverType::Lu);
}

#[test]
fn logistic_faer_sparse_matches_analytical_second_derivatives() {
    check_logistic(MatrixType::FaerSparse, LinearSolverType::Default);
}

/// Compare the second-order results of a model that changes with `N` with central differences of
/// the first-order results, for all the solvers. The roots depend on the state, so an error in the
/// order of the old and the new `N` at an event gives an incorrect result.
///
/// With `stop`, the model has no reset, so the solve stops at the first root.
fn check_model_index(code: &str, has_mass: bool, stop: bool) {
    let code: String = code
        .lines()
        .filter(|line| !(stop && line.contains("reset_i")))
        .map(|line| format!("{line}\n"))
        .collect();
    assert_eq!(code.contains("reset_i"), !stop);
    let (matrix, linear_solver) = (MatrixType::NalgebraDense, LinearSolverType::Default);
    // one compilation for the reference and all the solvers
    let ode = new_ode(&code, matrix, linear_solver, OdeSolverType::Esdirk34, true);
    check_finite_differences(&ode, &[1.0, 0.9, 0.8, 0.5], has_mass, stop);
}

#[test]
fn model_index_ode_matches_finite_differences() {
    check_model_index(MODEL_INDEX_ODE, false, false);
}

#[test]
fn model_index_dae_matches_finite_differences() {
    check_model_index(MODEL_INDEX_DAE, true, false);
}

#[test]
fn stop_at_a_root_ode_matches_finite_differences() {
    check_model_index(MODEL_INDEX_ODE, false, true);
}

#[test]
fn stop_at_a_root_dae_matches_finite_differences() {
    check_model_index(MODEL_INDEX_DAE, true, true);
}

#[test]
fn backward_pass_uses_the_forward_method_and_seed() {
    for split in SPLITS {
        let ode = logistic(OdeSolverType::Bdf);
        let (params, times) = (vector_tensor(&P), vector_tensor(&T_EVAL));
        let seed = batched_vector_tensor(&[&SEED[1]]);
        let (solution, checkpoint) = split
            .forward(&ode, params.view(), times.view(), Some(seed.view()))
            .unwrap();
        let (dgdu, d2gdu2) = loss_inputs(&lane_matrix(&solution.get_ys().unwrap(), 0));
        let dgdu = matrix_tensor(2, T_EVAL.len(), &dgdu);
        let d2gdu2 = matrix_tensor(2, 2 * T_EVAL.len(), &d2gdu2);
        let backward = || {
            checkpoint
                .backward(&ode, dgdu.view(), d2gdu2.view())
                .unwrap()
        };
        let (_, expected) = backward();
        // other solves and options of the ODE do not change the result
        ode.set_ode_solver(OdeSolverType::Tsit45).unwrap();
        ode.solve_dense(vector_tensor(&[1.0, 0.3]).view(), times.view())
            .unwrap();
        let (_, actual) = backward();
        assert_eq!(actual.shape(), &[2, 1, 1]);
        assert_eq!(lane_matrix(&actual, 0), lane_matrix(&expected, 0));
    }
}

/// A solve with more steps than one checkpoint interval (500 steps): the backward passes solve
/// the earlier intervals again.
#[test]
fn backward_passes_replay_a_long_solve() {
    let ode = logistic(OdeSolverType::TrBdf2);
    set_tolerances(&ode, 1e-10, 1e-8, 1e-8);
    let (params, final_time) = (vector_tensor(&P), T_EVAL[2]);
    let steps = ode.solve(params.view(), final_time).unwrap();
    let nsteps = steps.get_ts().unwrap().shape()[0];
    assert!(nsteps > 1000, "only {nsteps} steps");
    check_split_adjoint(&ode, None, "long");
    check_continuous_adjoint(&ode, None, "long");
    // the first-order adjoint
    let (_, gradient) = ode
        .solve_continuous_adjoint(params.view(), final_time)
        .unwrap();
    let (_, expected, _) = ode
        .solve_continuous_adjoint2(params.view(), final_time, None)
        .unwrap();
    for (i, p) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
        let at = [p, i, 0];
        check(
            value_f64(&gradient, &at),
            value_f64(&expected, &at),
            1e-5,
            "long first-order gradient",
        );
    }
}

#[test]
fn errors_leave_the_ode_usable() {
    let ode = logistic(OdeSolverType::Bdf);
    let (params, times) = (vector_tensor(&P), vector_tensor(&T_EVAL));
    let seed = batched_vector_tensor(&[&SEED[1]]);
    for pairs in [&[(0, 1)][..], &[]] {
        let err = err_string(ode.solve_fwd_sens2(
            params.view(),
            times.view(),
            Some(seed.view()),
            Some(pairs),
        ));
        assert!(err.contains("Invalid sensitivity pairs"), "{err}");
    }
    let bad_seed = vector_tensor(&[1.0; 3]);
    for split in SPLITS {
        let err =
            err_string(split.forward(&ode, params.view(), times.view(), Some(bad_seed.view())));
        assert!(err.contains("seed"), "{err}");

        let (_, checkpoint) = split
            .forward(&ode, params.view(), times.view(), Some(seed.view()))
            .unwrap();
        let dgdu = matrix_tensor(2, 3, &[1.0; 6]);
        let d2gdu2 = matrix_tensor(2, 6, &[1.0; 12]);
        let err = err_string(checkpoint.backward(&ode, dgdu.view(), dgdu.view()));
        assert!(err.contains("d2gdu2_eval"), "{err}");
        let err = err_string(checkpoint.backward(&ode, d2gdu2.view(), d2gdu2.view()));
        assert!(err.contains("dgdu_eval"), "{err}");
        let other = new_ode(
            LOGISTIC,
            MatrixType::FaerDense,
            LinearSolverType::Default,
            OdeSolverType::Bdf,
            true,
        );
        let err = err_string(checkpoint.backward(&other, dgdu.view(), d2gdu2.view()));
        assert!(err.contains("incompatible"), "{err}");
    }
    ode.set_integrate_out(true).unwrap();
    let err = err_string(Split::Vjp2.forward(&ode, params.view(), times.view(), None));
    assert!(err.contains("integrating the output"), "{err}");
    ode.set_integrate_out(false).unwrap();

    // the seed and the pairs of the failed solves are not kept
    let solution = ode
        .solve_fwd_sens(params.view(), times.view(), None)
        .unwrap();
    let sens = solution.get_sens().unwrap();
    assert_eq!(sens.len(), 2);
    assert!(solution.get_sens2().unwrap().is_empty());
    assert_close(
        value_f64(&sens[1], &[0, 1, 0]),
        exact(1.0).first[0][1],
        1e-5,
        "sens",
    );
    assert!(!ode.get_integrate_out().unwrap());
    check_forward(&ode, None, None, "after errors");
}

#[test]
fn second_order_solves_need_the_second_order_option() {
    let ode = new_ode(
        LOGISTIC,
        MatrixType::NalgebraDense,
        LinearSolverType::Default,
        OdeSolverType::Bdf,
        false,
    );
    let (params, times) = (vector_tensor(&P), vector_tensor(&T_EVAL));
    for err in [
        err_string(ode.solve_fwd_sens2(params.view(), times.view(), None, None)),
        err_string(ode.solve_adjoint2_fwd(params.view(), times.view(), None)),
        err_string(ode.solve_vjp2_fwd(params.view(), times.view(), None)),
        err_string(ode.solve_continuous_adjoint2(params.view(), 1.0, None)),
    ] {
        assert!(err.contains("second_order"), "{err}");
    }
    ode.solve_fwd_sens(params.view(), times.view(), None)
        .unwrap();
}

#[cfg(feature = "diffsl-cranelift")]
#[test]
fn cranelift_rejects_the_second_order_option() {
    let err = err_string(OdeWrapper::new_jit(
        LOGISTIC,
        JitBackendType::Cranelift,
        ScalarType::F64,
        MatrixType::NalgebraDense,
        LinearSolverType::Default,
        OdeSolverType::Bdf,
        true,
        1,
    ));
    assert!(err.contains("Cranelift"), "{err}");
}

#[test]
fn a_serialized_ode_keeps_the_second_derivatives() {
    let ode = logistic(OdeSolverType::Bdf);
    let json = serde_json::to_string(&ode).unwrap();
    let ode: OdeWrapper = serde_json::from_str(&json).unwrap();
    check_forward(&ode, None, None, "serialized");
    check_split_adjoint(&ode, Some(&SEED), "serialized");
    check_continuous_adjoint(&ode, None, "serialized");
}

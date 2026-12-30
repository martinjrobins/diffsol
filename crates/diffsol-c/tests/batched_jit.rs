//! DiffSL models with several lanes, each with its own growth rate `r`.
#![cfg(any(feature = "diffsl-cranelift", feature = "diffsl-llvm"))]

mod common;

use common::{
    assert_close, available_jit_backends, batched_vector_tensor, err_string, logistic_state,
    set_tolerances, value_f64, vector_tensor, ALL_MATRIX_TYPES, LOGISTIC_CODE, LOGISTIC_X0,
};
use diffsol_c::{
    JitBackendType, LinearSolverType, MatrixType, OdeSolverType, OdeWrapper, ScalarType,
};

const RATES: [f64; 3] = [1.0, 2.0, 3.0];
const T_EVAL: [f64; 3] = [0.25, 0.5, 1.0];

fn new_ode(
    code: &str,
    jit_backend: JitBackendType,
    matrix_type: MatrixType,
    nbatch: usize,
) -> Result<OdeWrapper, diffsol_c::DiffsolRtError> {
    OdeWrapper::new_jit(
        code,
        jit_backend,
        ScalarType::F64,
        matrix_type,
        LinearSolverType::Default,
        OdeSolverType::Bdf,
        false,
        nbatch,
    )
}

fn check_dense(ode: &OdeWrapper, label: &str) {
    let params = batched_vector_tensor(&RATES.each_ref().map(std::slice::from_ref));
    let solution = ode
        .solve_dense(params.view(), vector_tensor(&T_EVAL).view())
        .unwrap();
    let ys = solution.get_ys().unwrap();
    assert_eq!(ys.shape(), &[1, T_EVAL.len(), RATES.len()]);
    for (b, &r) in RATES.iter().enumerate() {
        for (i, &t) in T_EVAL.iter().enumerate() {
            let label = format!("{label} lane {b} y[{i}]");
            let expected = logistic_state(LOGISTIC_X0, r, t);
            assert_close(value_f64(&ys, &[0, i, b]), expected, 1e-5, &label);
        }
    }
}

#[test]
fn each_lane_has_its_own_parameters() {
    for jit_backend in available_jit_backends() {
        for matrix_type in ALL_MATRIX_TYPES {
            let ode = new_ode(LOGISTIC_CODE, jit_backend, matrix_type, RATES.len()).unwrap();
            assert_eq!(ode.get_nbatch().unwrap(), RATES.len());
            set_tolerances(&ode, 1e-8, 1e-8, 1e-8);
            check_dense(&ode, &format!("{jit_backend:?}/{matrix_type:?}"));
        }
    }
}

#[cfg(feature = "diffsl-llvm")]
#[test]
fn sensitivities_and_a_serialized_ode_keep_the_lanes() {
    let ode = new_ode(
        LOGISTIC_CODE,
        JitBackendType::Llvm,
        MatrixType::NalgebraDense,
        RATES.len(),
    )
    .unwrap();
    set_tolerances(&ode, 1e-8, 1e-8, 1e-8);
    let json = serde_json::to_string(&ode).unwrap();
    let copy: OdeWrapper = serde_json::from_str(&json).unwrap();
    assert_eq!(copy.get_nbatch().unwrap(), RATES.len());
    for (ode, label) in [(&ode, "original"), (&copy, "copy")] {
        check_dense(ode, label);
        let params = batched_vector_tensor(&RATES.each_ref().map(std::slice::from_ref));
        let solution = ode
            .solve_fwd_sens(params.view(), vector_tensor(&T_EVAL).view(), None)
            .unwrap();
        let sens = &solution.get_sens().unwrap()[0];
        for (b, &r) in RATES.iter().enumerate() {
            for (i, &t) in T_EVAL.iter().enumerate() {
                assert_close(
                    value_f64(sens, &[0, i, b]),
                    common::logistic_state_dr(LOGISTIC_X0, r, t),
                    1e-5,
                    &format!("{label} lane {b} sensitivity[{i}]"),
                );
            }
        }
    }

    // a snapshot from before `nbatch` was added has one lane
    let mut json: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert!(json.as_object_mut().unwrap().remove("nbatch").is_some());
    let old: OdeWrapper = serde_json::from_value(json).unwrap();
    assert_eq!(old.get_nbatch().unwrap(), 1);
}

#[test]
fn invalid_lanes_are_rejected() {
    let matrix_type = MatrixType::NalgebraDense;
    let stop = format!("{LOGISTIC_CODE} stop_i {{ y - 0.5 }}");
    for jit_backend in available_jit_backends() {
        let err = err_string(new_ode(LOGISTIC_CODE, jit_backend, matrix_type, 0));
        assert!(err.contains("nbatch must be greater than 0"), "{err}");
        let err = err_string(new_ode(LOGISTIC_CODE, jit_backend, matrix_type, usize::MAX));
        assert!(err.contains("nbatch"), "{err}");

        new_ode(&stop, jit_backend, matrix_type, 1).unwrap();
        let err = err_string(new_ode(&stop, jit_backend, matrix_type, 2));
        assert!(err.contains("cannot depend on the state"), "{err}");
    }
}

const K: [f64; 2] = [0.5, 1.5];
const DOSE: [f64; 2] = [1.0, 2.0];
const T_DOSE: f64 = 0.4;
/// The stop depends on the input `tdose` through a tensor.
const DOSING: &str = "
    in_i { k = 1, dose = 1, tdose = 1 }
    tstop { 1 * tdose }
    u_i { y = 1 }
    F_i { -k * y }
    stop_i { t - tstop }
    reset_i { y + dose }
    out_i { y }
";

fn dosing_params(t_dose: [f64; 2]) -> diffsol_c::Tensor {
    batched_vector_tensor(&[&[K[0], DOSE[0], t_dose[0]], &[K[1], DOSE[1], t_dose[1]]])
}

fn dosing_state(b: usize, t: f64) -> f64 {
    let dosed = if t > T_DOSE {
        DOSE[b] * (-K[b] * (t - T_DOSE)).exp()
    } else {
        0.0
    };
    (-K[b] * t).exp() + dosed
}

#[test]
fn lanes_with_different_resets_stop_together() {
    for jit_backend in available_jit_backends() {
        for matrix_type in ALL_MATRIX_TYPES {
            for ode_solver in common::all_ode_solvers() {
                let label = format!("{jit_backend:?}/{matrix_type:?}/{ode_solver:?}");
                let ode = new_ode(DOSING, jit_backend, matrix_type, 2).unwrap();
                ode.set_ode_solver(ode_solver).unwrap();
                set_tolerances(&ode, 1e-8, 1e-8, 1e-8);
                let params = dosing_params([T_DOSE; 2]);
                let solution = ode
                    .solve_dense(params.view(), vector_tensor(&T_EVAL).view())
                    .unwrap();
                let ys = solution.get_ys().unwrap();
                for b in 0..2 {
                    for (i, &t) in T_EVAL.iter().enumerate() {
                        let label = format!("{label} lane {b} y[{i}]");
                        assert_close(value_f64(&ys, &[0, i, b]), dosing_state(b, t), 1e-5, &label);
                    }
                }

                let params = dosing_params([T_DOSE, 0.6]);
                let err = err_string(ode.solve_dense(params.view(), vector_tensor(&T_EVAL).view()));
                assert!(err.contains("parameter 2"), "{err}");
            }
        }
    }
}

#[cfg(all(feature = "diffsl-llvm", not(target_os = "windows")))]
#[test]
fn sensitivities_of_the_stop_time_match_in_each_lane() {
    let ode = new_ode(DOSING, JitBackendType::Llvm, MatrixType::NalgebraDense, 2).unwrap();
    set_tolerances(&ode, 1e-8, 1e-8, 1e-8);
    let params = dosing_params([T_DOSE; 2]);
    let solution = ode
        .solve_fwd_sens(params.view(), vector_tensor(&[1.0]).view(), None)
        .unwrap();
    let (_, gradient) = ode.solve_continuous_adjoint(params.view(), 1.0).unwrap();
    for b in 0..2 {
        let (k, dose, dt) = (K[b], DOSE[b], 1.0 - T_DOSE);
        let decay = (-k * dt).exp();
        let dy = [-(-k).exp() - dose * dt * decay, decay, k * dose * decay];
        // the derivatives of (1 - exp(-k)) / k + dose * (1 - exp(-k * dt)) / k
        let dk = |t: f64| ((k * t + 1.0) * (-k * t).exp() - 1.0) / (k * k);
        let dg = [dk(1.0) + dose * dk(dt), (1.0 - decay) / k, -dose * decay];
        for i in 0..3 {
            let sens = value_f64(&solution.get_sens().unwrap()[i], &[0, 0, b]);
            assert_close(sens, dy[i], 1e-5, &format!("lane {b} sensitivity {i}"));
            let gradient = value_f64(&gradient, &[i, 0, b]);
            assert_close(gradient, dg[i], 1e-5, &format!("lane {b} gradient {i}"));
        }
    }
}

//! Second-order sensitivities and adjoints of equations from C callbacks.
// Test code: see the reason in `src/lib.rs`. `unsafe_op_in_unsafe_fn` stays on.
#![allow(
    clippy::undocumented_unsafe_blocks,
    clippy::multiple_unsafe_ops_per_block,
    clippy::missing_safety_doc
)]
// Miri is too slow for these solves. It runs the same callbacks in the unit tests.
#![cfg(not(miri))]

mod common;
#[path = "common/dual_callbacks.rs"]
mod dual_callbacks;

use common::{
    all_ode_solvers, batched_vector_tensor, err_string, lane_f64,
    second_order::{
        check, check_finite_differences, check_logistic_ode, exact, upper_pairs, P, SPLITS,
    },
    set_tolerances, value_f64, vector_tensor,
};
use diffsol_c::{
    tensor::Tensor, CallbackScalar, LinearSolverType, MatrixType, OdeCallbacksDesc, OdeSolverType,
    OdeWrapper,
};
use dual_callbacks::{desc, set_dae_mass, set_out, set_reset, set_root, Dual, Function, Real};

const MATRIX_TYPES: [MatrixType; 3] = [
    MatrixType::NalgebraDense,
    MatrixType::FaerDense,
    MatrixType::FaerSparse,
];

fn new_ode<T: CallbackScalar>(
    desc: OdeCallbacksDesc<T>,
    matrix_type: MatrixType,
    ode_solver: OdeSolverType,
    nbatch: usize,
) -> OdeWrapper {
    let linear_solver = LinearSolverType::Default;
    // SAFETY: the test callbacks are valid and use the documented lengths
    unsafe { OdeWrapper::new_callbacks(desc, matrix_type, linear_solver, ode_solver, nbatch) }
        .unwrap()
}

/// Define functions of a model: `Name(x, p, t) => [values]`.
macro_rules! functions {
    ($($name:ident($x:ident, $p:ident, $t:ident) => $values:expr;)*) => {
        $(
            struct $name;
            impl Function for $name {
                #[allow(unused_variables)]
                fn eval($x: &[Dual], $p: &[Dual], $t: f64) -> Vec<Dual> {
                    $values.to_vec()
                }
            }
        )*
    };
}

functions! {
    // the logistic equation of `common::second_order`, with the parameters `(r, y0)`
    LogisticRhs(x, p, t) => [p[0] * x[0] * (Dual::from(1.0) - x[0])];
    LogisticInit(x, p, t) => [p[1]];
    LogisticOut(x, p, t) => [x[0], x[0] * x[0]];

    // a model with 2 states, 3 parameters and 2 outputs, for the batch lanes
    BatchRhs(x, p, t) => [
        p[0] * x[0] * (Dual::from(1.0) - p[1] * x[0]) + 0.1 * x[1],
        -(p[2] * x[1]) + t * (x[0] * x[0]),
    ];
    BatchInit(x, p, t) => [0.4 * (p[1] * p[1]), p[0] * p[2]];
    BatchOut(x, p, t) => [x[0] * x[1] + p[0] * x[0], p[2] * (x[1] * x[1])];

    // a model with a root and a reset: each function is non-linear in x and p, and the rhs, the
    // root and the reset also depend on t
    EventRhs(x, p, t) => [
        p[0] * x[0] * (Dual::from(1.0) - p[1] * x[0]) + (0.1 * t * t) * (x[0] * p[3]),
    ];
    EventInit(x, p, t) => [p[3] * (Dual::from(0.8) + 0.4 * p[3])];
    EventRoot(x, p, t) => [
        (1.0 + 0.2 * t) * (x[0] * (Dual::from(1.0) + 0.1 * (x[0] * p[1]))) - p[2],
    ];
    EventReset(x, p, t) => [(0.6 + 0.2 * t) * (p[3] * x[0] * x[0]) + 0.6 * (p[1] * p[3])];
    EventOut(x, p, t) => [x[0] * p[2] + (0.1 + 0.1 * t) * (p[3] * x[0] * x[0])];

    // the same model, with the algebraic state `z = p1 y^2`
    DaeRhs(x, p, t) => [
        2.0 * (p[0] * (x[0] - x[1]) + (0.1 * t * t) * (x[0] * p[3])),
        x[1] - p[1] * x[0] * x[0],
    ];
    DaeInit(x, p, t) => {
        let y = EventInit::eval(x, p, t)[0];
        [y, p[1] * y * y]
    };
    DaeRoot(x, p, t) => [(1.0 + 0.2 * t) * (x[0] + 0.1 * x[1]) - p[2]];
    DaeReset(x, p, t) => {
        let y = EventReset::eval(x, p, t)[0];
        [y, p[1] * y * y]
    };
    DaeOut(x, p, t) => [x[0] * p[2] + (0.1 + 0.1 * t) * (p[3] * x[0] * x[0] + x[1] * x[1])];
}

fn logistic<T: CallbackScalar + Real>() -> OdeCallbacksDesc<T> {
    let mut d = desc::<LogisticRhs, LogisticInit, T>(1, 2);
    d.nout = 2;
    set_out::<LogisticOut, T>(&mut d);
    d
}

#[test]
fn logistic_matches_analytical_second_derivatives() {
    std::thread::scope(|scope| {
        for matrix_type in MATRIX_TYPES {
            scope.spawn(move || {
                let ode = new_ode(logistic::<f64>(), matrix_type, OdeSolverType::Bdf, 1);
                check_logistic_ode(&ode, &format!("{matrix_type:?}"));
            });
        }
    });
}

#[test]
fn single_precision_matches_analytical_second_derivatives() {
    let ode = new_ode(
        logistic::<f32>(),
        MatrixType::NalgebraDense,
        OdeSolverType::TrBdf2,
        1,
    );
    set_tolerances(&ode, 1e-5, 1e-5, 1e-5);
    let params = Tensor::from_vec(P.map(|p| p as f32).to_vec(), &[2, 1]);
    let times = Tensor::from_vec(vec![1.0f32], &[1]);
    let solution = ode
        .solve_fwd_sens2(params.view(), times.view(), None, None)
        .unwrap();
    let expected = exact(1.0);
    for (sens2, (k, l)) in solution.get_sens2().unwrap().iter().zip(upper_pairs(2)) {
        for (i, second) in expected.second.iter().enumerate() {
            let actual = f64::from(*sens2.index::<f32>([i, 0, 0]).unwrap());
            let label = format!("f32 out {i} pair ({k}, {l})");
            check(actual, second[k][l], 5e-3, &label);
        }
    }
}

fn check_events(dae: bool, stop: bool) {
    let mut d = if dae {
        desc::<DaeRhs, DaeInit, f64>(2, 4)
    } else {
        desc::<EventRhs, EventInit, f64>(1, 4)
    };
    (d.nout, d.nroots) = (1, 1);
    if dae {
        set_dae_mass(&mut d);
        set_out::<DaeOut, _>(&mut d);
        set_root::<DaeRoot, _>(&mut d);
    } else {
        set_out::<EventOut, _>(&mut d);
        set_root::<EventRoot, _>(&mut d);
    }
    match (stop, dae) {
        (true, _) => {}
        (false, true) => set_reset::<DaeReset, _>(&mut d),
        (false, false) => set_reset::<EventReset, _>(&mut d),
    }
    let ode = new_ode(d, MatrixType::NalgebraDense, OdeSolverType::Bdf, 1);
    check_finite_differences(&ode, &[1.0, 0.9, 0.8, 0.5], dae, stop);
}

#[test]
fn reset_ode_matches_finite_differences() {
    check_events(false, false);
}

#[test]
fn reset_dae_matches_finite_differences() {
    check_events(true, false);
}

#[test]
fn stop_ode_matches_finite_differences() {
    check_events(false, true);
}

#[test]
fn stop_dae_matches_finite_differences() {
    check_events(true, true);
}

/// Compare each lane of a batched solve with the solve of one lane. The numbers of batch lanes,
/// directions, pairs and outputs are different, so an error in the order of the lanes gives an
/// incorrect value or shape.
#[test]
fn batch_lanes_match_solves_of_one_lane() {
    const NOUT: usize = 2;
    const NPARAMS: usize = 3;
    const NBATCH: usize = 5;
    const T_EVAL: [f64; 3] = [0.3, 0.8, 1.2];
    const NT: usize = T_EVAL.len();
    let final_time = 1.2;
    let batch_desc = || {
        let mut d = desc::<BatchRhs, BatchInit, f64>(2, NPARAMS);
        d.nout = NOUT;
        set_out::<BatchOut, _>(&mut d);
        d
    };
    let params: Vec<[f64; NPARAMS]> = (0..NBATCH)
        .map(|b| {
            [
                1.0 + 0.2 * b as f64,
                0.9 - 0.1 * b as f64,
                0.5 + 0.05 * b as f64,
            ]
        })
        .collect();
    // 4 directions, with different values in each batch lane
    let direction = |b: usize, k: usize| {
        let (b, k) = (b as f64, k as f64);
        [1.0 - 0.3 * k, 0.2 * b + 0.1, 0.5 * k - 0.1 * b]
    };
    // the loss derivatives of lane `b`: all the values are different, and each block of the second
    // derivatives is symmetric
    let dgdu = |b: usize| -> Vec<f64> {
        (0..NOUT * NT)
            .map(|i| 1.0 + 0.3 * i as f64 - 0.2 * b as f64)
            .collect()
    };
    let d2gdu2 = |b: usize| -> Vec<f64> {
        (0..NT)
            .flat_map(|j| {
                let (b, j) = (b as f64, j as f64);
                [
                    1.0 + j,
                    0.3 * b - 0.1,
                    0.3 * b - 0.1,
                    2.0 - 0.2 * j + 0.1 * b,
                ]
            })
            .collect()
    };
    let batch = |lanes: std::ops::Range<usize>, seeded: bool| {
        let nlanes = lanes.len();
        let p: Vec<&[f64]> = params[lanes.clone()].iter().map(|p| &p[..]).collect();
        let nseed = 4;
        let seed: Vec<f64> = lanes
            .clone()
            .flat_map(|b| (0..nseed).flat_map(move |k| direction(b, k)))
            .collect();
        (
            batched_vector_tensor(&p),
            seeded.then(|| Tensor::from_vec(seed, &[NPARAMS, nseed * nlanes])),
            Tensor::from_vec(lanes.clone().flat_map(dgdu).collect(), &[NOUT, NT, nlanes]),
            Tensor::from_vec(lanes.flat_map(d2gdu2).collect(), &[NOUT, NOUT * NT, nlanes]),
        )
    };
    let times = vector_tensor(&T_EVAL);

    // all the results of a solve, each with its label and the lanes on the last axis
    let solve = |ode: &OdeWrapper, lanes: std::ops::Range<usize>, seeded: bool| {
        let (p, seed, dgdu, d2gdu2) = batch(lanes, seeded);
        let seed = || seed.as_ref().map(|s| s.view());
        let mut results: Vec<(String, Tensor)> = Vec::new();
        let solution = ode
            .solve_fwd_sens2(p.view(), times.view(), seed(), None)
            .unwrap();
        results.push(("ys".into(), solution.get_ys().unwrap()));
        for (k, s) in solution.get_sens().unwrap().into_iter().enumerate() {
            results.push((format!("sens {k}"), s));
        }
        for (k, s) in solution.get_sens2().unwrap().into_iter().enumerate() {
            results.push((format!("sens2 {k}"), s));
        }
        for split in SPLITS {
            let (_, checkpoint) = split.forward(ode, p.view(), times.view(), seed()).unwrap();
            let (gradient, products) = checkpoint
                .backward(ode, dgdu.view(), d2gdu2.view())
                .unwrap();
            results.push((format!("{split:?} gradient"), gradient));
            results.push((format!("{split:?} products"), products));
        }
        let (integral, gradient, products) = ode
            .solve_continuous_adjoint2(p.view(), final_time, seed())
            .unwrap();
        results.push(("integral".into(), integral));
        results.push(("integral gradient".into(), gradient));
        for (i, products) in products.into_iter().enumerate() {
            results.push((format!("integral products {i}"), products));
        }
        results
    };
    let compare = |matrix_type: MatrixType, ode_solver: OdeSolverType| {
        // BDF converges to the same values as the other methods, but its error after each jump of the
        // adjoint at a time of the loss is larger, also with one lane
        let tol = match ode_solver {
            OdeSolverType::Bdf => 5e-4,
            _ => 1e-4,
        };
        let batched = new_ode(batch_desc(), matrix_type, ode_solver, NBATCH);
        let single = new_ode(batch_desc(), matrix_type, ode_solver, 1);
        for seeded in [false, true] {
            for ode in [&batched, &single] {
                set_tolerances(ode, 1e-9, 1e-8, 1e-8);
            }
            let actual = solve(&batched, 0..NBATCH, seeded);
            let (ndirections, npairs) = if seeded { (4, 10) } else { (3, 6) };
            assert_eq!(actual.len(), 1 + ndirections + npairs + 6 + NOUT);
            for b in 0..NBATCH {
                let expected = solve(&single, b..b + 1, seeded);
                for ((name, actual), (_, expected)) in actual.iter().zip(&expected) {
                    let label = format!("{matrix_type:?} {ode_solver:?} {seeded} {name} lane {b}");
                    let naxes = actual.shape().len() - 1;
                    assert_eq!(actual.shape()[naxes], NBATCH, "{label}");
                    assert_eq!(
                        actual.shape()[..naxes],
                        expected.shape()[..naxes],
                        "{label}"
                    );
                    if naxes == 1 {
                        let values = lane_f64(actual, b).into_iter().zip(lane_f64(expected, 0));
                        values.for_each(|(a, e)| check(a, e, tol, &label));
                        continue;
                    }
                    for i in 0..actual.shape()[0] {
                        for j in 0..actual.shape()[1] {
                            check(
                                value_f64(actual, &[i, j, b]),
                                value_f64(expected, &[i, j, 0]),
                                tol,
                                &format!("{label} ({i}, {j})"),
                            );
                        }
                    }
                }
            }
        }
    };
    std::thread::scope(|scope| {
        for ode_solver in all_ode_solvers() {
            scope.spawn(move || compare(MatrixType::NalgebraDense, ode_solver));
        }
        for matrix_type in [MatrixType::FaerDense, MatrixType::FaerSparse] {
            scope.spawn(move || compare(matrix_type, OdeSolverType::Bdf));
        }
    });
}

#[test]
fn missing_hessian_callbacks_are_errors() {
    let (params, times) = (vector_tensor(&P), vector_tensor(&[0.5, 1.0]));
    let make = |remove: fn(&mut OdeCallbacksDesc<f64>)| {
        let mut d = logistic::<f64>();
        remove(&mut d);
        new_ode(d, MatrixType::NalgebraDense, OdeSolverType::Bdf, 1)
    };
    let expect = |err: String, operation: &str, name: &str| {
        let expected = format!("{operation} requires the '{name}' callback");
        assert!(err.contains(&expected), "{err}");
    };

    let ode = make(|d| d.out_hess = None);
    let err = err_string(ode.solve_fwd_sens2(params.view(), times.view(), None, None));
    let forward = "a second-order forward sensitivity solve";
    expect(err, forward, "out_hess");
    // the other solves do not need it
    ode.solve_fwd_sens(params.view(), times.view(), None)
        .unwrap();
    ode.solve_adjoint2_fwd(params.view(), times.view(), None)
        .unwrap();
    ode.solve_vjp2_fwd(params.view(), times.view(), None)
        .unwrap();
    ode.solve_continuous_adjoint2(params.view(), 1.0, None)
        .unwrap();

    let ode = make(|d| d.rhs_hess_adjoint = None);
    let adjoint = "a second-order adjoint solve";
    let err = err_string(ode.solve_adjoint2_fwd(params.view(), times.view(), None));
    expect(err, adjoint, "rhs_hess_adjoint");
    let err = err_string(ode.solve_vjp2_fwd(params.view(), times.view(), None));
    expect(err, "a second-order VJP solve", "rhs_hess_adjoint");
    let err = err_string(ode.solve_continuous_adjoint2(params.view(), 1.0, None));
    expect(err, adjoint, "rhs_hess_adjoint");
    ode.solve_fwd_sens2(params.view(), times.view(), None, None)
        .unwrap();

    // only the split adjoint needs the sensitivities of the output
    let ode = make(|d| d.out_sens = None);
    let err = err_string(ode.solve_adjoint2_fwd(params.view(), times.view(), None));
    expect(err, adjoint, "out_sens");
    ode.solve_continuous_adjoint2(params.view(), 1.0, None)
        .unwrap();
}

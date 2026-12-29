//! Checks that the callbacks [`OdeCallbacks`] requires before a solve (its requirement table)
//! are exactly the callbacks that the solve calls.
//!
//! For each model, operation and solver method, each optional derivative callback is removed
//! in turn. The operation is then run directly (not through `GenericSolve`, so without the
//! check before the solve), and the result is compared with the requirement table:
//! - a callback the table does not require must never be found missing during the solve, and
//! - a callback the table requires must be found missing during the solve.

use std::ffi::c_void;
use std::panic::AssertUnwindSafe;

use diffsol::{
    DefaultSolver, DenseMatrix, NalgebraContext, NalgebraMat, OdeBuilder, OdeSolverProblem, Op,
};

use crate::linear_solver_type::LinearSolverType;
use crate::ode_callbacks::{for_each_batch, OdeCallbackError, OdeCallbacks, OdeCallbacksDesc};
use crate::ode_solver_type::OdeSolverType;
use crate::ode_solver_type2;
use crate::solve_eqn::{EqnRequirement, SolveEqn};
use crate::tensor::{TensorView, TensorViewMut};

type M = NalgebraMat<f64>;
type LS = <M as DefaultSolver>::LS;
type Eqn = OdeCallbacks<M>;

// The logistic model `dy/dt = r y (1 - y)`, `y(0) = 0.1`, with `out = y`, a root at `y = 0.9`
// that resets the state to `y = 0.1`. Every adjoint callback computes the negative transpose
// product.
//
// The models with a mass matrix are DAEs, with the second state `z` and the constraint
// `0 = y - z`, because an algebraic state needs more callbacks than a differential state.

type View<'a> = *const TensorView<'a>;
type ViewMut<'a> = *mut TensorViewMut<'a>;

/// Set `y[0] = f(inputs[0][0], ...)` and the other values of `y` to zero in each lane.
unsafe fn set<const N: usize>(
    inputs: [View<'_>; N],
    y: ViewMut<'_>,
    f: impl Fn([f64; N]) -> f64,
) -> i32 {
    unsafe {
        for_each_batch(inputs, y, |ins: [&[f64]; N], y: &mut [f64], _| {
            y.fill(0.0);
            y[0] = f(ins.map(|v| v[0]))
        })
    };
    0
}

/// Set `y[1] = f(x)` in each lane that has a second state.
unsafe fn set_z(x: View<'_>, y: ViewMut<'_>, f: impl Fn(&[f64]) -> f64) -> i32 {
    unsafe {
        for_each_batch([x], y, |[x], y: &mut [f64], _| {
            if let [_, z] = y {
                *z = f(x)
            }
        })
    };
    0
}

/// Set all the values of `y` to 0.1, the initial state and the state after the reset.
unsafe fn set_initial(y: ViewMut<'_>) -> i32 {
    unsafe { for_each_batch([], y, |_, y: &mut [f64], _| y.fill(0.1)) };
    0
}

unsafe extern "C" fn rhs(x: View<'_>, p: View<'_>, _: f64, y: ViewMut<'_>, _: *mut c_void) -> i32 {
    unsafe {
        set([x, p], y, |[x, p]| p * x * (1.0 - x));
        set_z(x, y, |x| x[0] - x[1])
    }
}

unsafe extern "C" fn rhs_jac(
    x: View<'_>,
    p: View<'_>,
    _: f64,
    v: View<'_>,
    y: ViewMut<'_>,
    _: *mut c_void,
) -> i32 {
    unsafe {
        set([x, p, v], y, |[x, p, v]| p * (1.0 - 2.0 * x) * v);
        set_z(v, y, |v| v[0] - v[1])
    }
}

unsafe extern "C" fn rhs_sens(
    x: View<'_>,
    _: View<'_>,
    _: f64,
    v: View<'_>,
    y: ViewMut<'_>,
    _: *mut c_void,
) -> i32 {
    unsafe { set([x, v], y, |[x, v]| x * (1.0 - x) * v) }
}

unsafe extern "C" fn rhs_adjoint(
    x: View<'_>,
    p: View<'_>,
    _: f64,
    v: View<'_>,
    y: ViewMut<'_>,
    _: *mut c_void,
) -> i32 {
    unsafe {
        for_each_batch([x, p, v], y, |[x, p, v], y: &mut [f64], _| {
            y[0] = -p[0] * (1.0 - 2.0 * x[0]) * v[0];
            if let [y, z] = y {
                *y -= v[1];
                *z = v[1];
            }
        })
    };
    0
}

unsafe extern "C" fn rhs_sens_adjoint(
    x: View<'_>,
    _: View<'_>,
    _: f64,
    v: View<'_>,
    y: ViewMut<'_>,
    _: *mut c_void,
) -> i32 {
    unsafe { set([x, v], y, |[x, v]| -x * (1.0 - x) * v) }
}

unsafe extern "C" fn init(_: View<'_>, _: f64, y: ViewMut<'_>, _: *mut c_void) -> i32 {
    unsafe { set_initial(y) }
}

unsafe extern "C" fn init_zero(
    _: View<'_>,
    _: f64,
    _: View<'_>,
    y: ViewMut<'_>,
    _: *mut c_void,
) -> i32 {
    unsafe { set([], y, |[]| 0.0) }
}

unsafe extern "C" fn identity(
    x: View<'_>,
    _: View<'_>,
    _: f64,
    y: ViewMut<'_>,
    _: *mut c_void,
) -> i32 {
    unsafe { set([x], y, |[x]| x) }
}

unsafe extern "C" fn root(x: View<'_>, _: View<'_>, _: f64, y: ViewMut<'_>, _: *mut c_void) -> i32 {
    unsafe { set([x], y, |[x]| x - 0.9) }
}

unsafe extern "C" fn reset(
    _: View<'_>,
    _: View<'_>,
    _: f64,
    y: ViewMut<'_>,
    _: *mut c_void,
) -> i32 {
    unsafe { set_initial(y) }
}

unsafe extern "C" fn identity_mul(
    _: View<'_>,
    _: View<'_>,
    _: f64,
    v: View<'_>,
    y: ViewMut<'_>,
    _: *mut c_void,
) -> i32 {
    unsafe { set([v], y, |[v]| v) }
}

unsafe extern "C" fn neg_identity_mul(
    _: View<'_>,
    _: View<'_>,
    _: f64,
    v: View<'_>,
    y: ViewMut<'_>,
    _: *mut c_void,
) -> i32 {
    unsafe { set([v], y, |[v]| -v) }
}

unsafe extern "C" fn zero_mul(
    _: View<'_>,
    _: View<'_>,
    _: f64,
    _: View<'_>,
    y: ViewMut<'_>,
    _: *mut c_void,
) -> i32 {
    unsafe { set([], y, |[]| 0.0) }
}

unsafe extern "C" fn mass(
    v: View<'_>,
    _: View<'_>,
    _: f64,
    beta: f64,
    y: ViewMut<'_>,
    _: *mut c_void,
) -> i32 {
    // `y` is also an input: `y = diag(1, 0) v + beta y`
    unsafe {
        for_each_batch([v], y, |[v], y: &mut [f64], _| {
            y[0] = v[0] + beta * y[0];
            y[1] *= beta;
        })
    };
    0
}

unsafe extern "C" fn rhs_hess(
    x: View<'_>,
    p: View<'_>,
    _: f64,
    u1: View<'_>,
    v1: View<'_>,
    u2: View<'_>,
    v2: View<'_>,
    y: ViewMut<'_>,
    _: *mut c_void,
) -> i32 {
    unsafe {
        set([x, p, u1, v1, u2, v2], y, |[x, p, u1, v1, u2, v2]| {
            -2.0 * p * u1 * u2 + (1.0 - 2.0 * x) * (u1 * v2 + u2 * v1)
        })
    }
}

unsafe extern "C" fn rhs_hess_adjoint(
    x: View<'_>,
    p: View<'_>,
    _: f64,
    w: View<'_>,
    u: View<'_>,
    v: View<'_>,
    y: ViewMut<'_>,
    _: *mut c_void,
) -> i32 {
    unsafe {
        set([x, p, w, u, v], y, |[x, p, w, u, v]| {
            (2.0 * p * u - (1.0 - 2.0 * x) * v) * w
        })
    }
}

unsafe extern "C" fn rhs_sens_hess_adjoint(
    x: View<'_>,
    _: View<'_>,
    _: f64,
    w: View<'_>,
    u: View<'_>,
    _: View<'_>,
    y: ViewMut<'_>,
    _: *mut c_void,
) -> i32 {
    unsafe { set([x, w, u], y, |[x, w, u]| -(1.0 - 2.0 * x) * u * w) }
}

unsafe extern "C" fn zero_hess(
    _: View<'_>,
    _: View<'_>,
    _: f64,
    _: View<'_>,
    _: View<'_>,
    _: View<'_>,
    _: View<'_>,
    y: ViewMut<'_>,
    _: *mut c_void,
) -> i32 {
    unsafe { set([], y, |[]| 0.0) }
}

unsafe extern "C" fn zero_hess_adjoint(
    _: View<'_>,
    _: View<'_>,
    _: f64,
    _: View<'_>,
    _: View<'_>,
    _: View<'_>,
    y: ViewMut<'_>,
    _: *mut c_void,
) -> i32 {
    unsafe { set([], y, |[]| 0.0) }
}

unsafe extern "C" fn init_zero_hess(
    _: View<'_>,
    _: f64,
    _: View<'_>,
    _: View<'_>,
    y: ViewMut<'_>,
    _: *mut c_void,
) -> i32 {
    unsafe { set([], y, |[]| 0.0) }
}

/// The root function and the reset function of a model.
#[derive(Clone, Copy, PartialEq)]
enum Event {
    None,
    /// The solve stops at the root.
    Stop,
    /// The solve resets the state at the root.
    Reset,
}

/// The logistic model with every derivative callback. `out`, `event` and `with_mass` add those
/// parts of the model.
fn model(out: bool, event: Event, with_mass: bool) -> OdeCallbacksDesc<f64> {
    let mut d = OdeCallbacksDesc::new(if with_mass { 2 } else { 1 }, 1, rhs, init);
    d.rhs_jac = Some(rhs_jac);
    d.rhs_sens = Some(rhs_sens);
    d.rhs_adjoint = Some(rhs_adjoint);
    d.rhs_sens_adjoint = Some(rhs_sens_adjoint);
    d.init_sens = Some(init_zero);
    d.init_sens_adjoint = Some(init_zero);
    d.rhs_hess = Some(rhs_hess);
    d.rhs_hess_adjoint = Some(rhs_hess_adjoint);
    d.rhs_sens_hess_adjoint = Some(rhs_sens_hess_adjoint);
    d.init_hess = Some(init_zero_hess);
    d.init_sens_hess_adjoint = Some(init_zero_hess);
    if out {
        d.nout = 1;
        d.out = Some(identity);
        d.out_jac = Some(identity_mul);
        d.out_sens = Some(zero_mul);
        d.out_adjoint = Some(neg_identity_mul);
        d.out_sens_adjoint = Some(zero_mul);
        d.out_hess = Some(zero_hess);
        d.out_hess_adjoint = Some(zero_hess_adjoint);
        d.out_sens_hess_adjoint = Some(zero_hess_adjoint);
    }
    if event != Event::None {
        d.nroots = 1;
        d.root = Some(root);
        d.root_jac = Some(identity_mul);
        d.root_sens = Some(zero_mul);
        d.root_adjoint = Some(neg_identity_mul);
        d.root_sens_adjoint = Some(zero_mul);
        d.root_hess = Some(zero_hess);
        d.root_hess_adjoint = Some(zero_hess_adjoint);
        d.root_sens_hess_adjoint = Some(zero_hess_adjoint);
    }
    if event == Event::Reset {
        d.reset = Some(reset);
        d.reset_jac = Some(zero_mul);
        d.reset_sens = Some(zero_mul);
        d.reset_adjoint = Some(zero_mul);
        d.reset_sens_adjoint = Some(zero_mul);
        d.reset_hess = Some(zero_hess);
        d.reset_hess_adjoint = Some(zero_hess_adjoint);
        d.reset_sens_hess_adjoint = Some(zero_hess_adjoint);
    }
    if with_mass {
        d.mass = Some(mass);
        d.mass_adjoint = Some(mass);
    }
    d
}

/// The optional derivative callbacks, which are removed in turn.
const OPTIONAL: [&str; 33] = [
    "rhs_jac",
    "rhs_sens",
    "rhs_adjoint",
    "rhs_sens_adjoint",
    "init_sens",
    "init_sens_adjoint",
    "mass_adjoint",
    "out_jac",
    "out_sens",
    "out_adjoint",
    "out_sens_adjoint",
    "root_jac",
    "root_sens",
    "root_adjoint",
    "root_sens_adjoint",
    "reset_jac",
    "reset_sens",
    "reset_adjoint",
    "reset_sens_adjoint",
    "rhs_hess",
    "rhs_hess_adjoint",
    "rhs_sens_hess_adjoint",
    "out_hess",
    "out_hess_adjoint",
    "out_sens_hess_adjoint",
    "root_hess",
    "root_hess_adjoint",
    "root_sens_hess_adjoint",
    "reset_hess",
    "reset_hess_adjoint",
    "reset_sens_hess_adjoint",
    "init_hess",
    "init_sens_hess_adjoint",
];

/// `desc` without the callback `name`, or `None` if `desc` does not have it.
fn without(mut d: OdeCallbacksDesc<f64>, name: &str) -> Option<OdeCallbacksDesc<f64>> {
    let present = match name {
        "rhs_jac" => d.rhs_jac.take().is_some(),
        "rhs_sens" => d.rhs_sens.take().is_some(),
        "rhs_adjoint" => d.rhs_adjoint.take().is_some(),
        "rhs_sens_adjoint" => d.rhs_sens_adjoint.take().is_some(),
        "init_sens" => d.init_sens.take().is_some(),
        "init_sens_adjoint" => d.init_sens_adjoint.take().is_some(),
        "mass_adjoint" => d.mass_adjoint.take().is_some(),
        "out_jac" => d.out_jac.take().is_some(),
        "out_sens" => d.out_sens.take().is_some(),
        "out_adjoint" => d.out_adjoint.take().is_some(),
        "out_sens_adjoint" => d.out_sens_adjoint.take().is_some(),
        "root_jac" => d.root_jac.take().is_some(),
        "root_sens" => d.root_sens.take().is_some(),
        "root_adjoint" => d.root_adjoint.take().is_some(),
        "root_sens_adjoint" => d.root_sens_adjoint.take().is_some(),
        "reset_jac" => d.reset_jac.take().is_some(),
        "reset_sens" => d.reset_sens.take().is_some(),
        "reset_adjoint" => d.reset_adjoint.take().is_some(),
        "reset_sens_adjoint" => d.reset_sens_adjoint.take().is_some(),
        "rhs_hess" => d.rhs_hess.take().is_some(),
        "rhs_hess_adjoint" => d.rhs_hess_adjoint.take().is_some(),
        "rhs_sens_hess_adjoint" => d.rhs_sens_hess_adjoint.take().is_some(),
        "out_hess" => d.out_hess.take().is_some(),
        "out_hess_adjoint" => d.out_hess_adjoint.take().is_some(),
        "out_sens_hess_adjoint" => d.out_sens_hess_adjoint.take().is_some(),
        "root_hess" => d.root_hess.take().is_some(),
        "root_hess_adjoint" => d.root_hess_adjoint.take().is_some(),
        "root_sens_hess_adjoint" => d.root_sens_hess_adjoint.take().is_some(),
        "reset_hess" => d.reset_hess.take().is_some(),
        "reset_hess_adjoint" => d.reset_hess_adjoint.take().is_some(),
        "reset_sens_hess_adjoint" => d.reset_sens_hess_adjoint.take().is_some(),
        "init_hess" => d.init_hess.take().is_some(),
        "init_sens_hess_adjoint" => d.init_sens_hess_adjoint.take().is_some(),
        _ => unreachable!("unknown callback {name}"),
    };
    present.then_some(d)
}

#[derive(Clone, Copy, Debug)]
enum Operation {
    Solve,
    FwdSens,
    ContinuousAdjoint,
    SplitAdjoint,
    Vjp,
    FwdSens2,
    ContinuousAdjoint2,
    SplitAdjoint2,
    Vjp2,
}

impl Operation {
    fn requirement(self, method: OdeSolverType) -> EqnRequirement {
        match self {
            Operation::Solve => EqnRequirement::Solve(method),
            Operation::FwdSens => EqnRequirement::FwdSens,
            Operation::ContinuousAdjoint | Operation::SplitAdjoint => {
                EqnRequirement::Adjoint(method)
            }
            Operation::Vjp => EqnRequirement::Vjp(method),
            Operation::Vjp2 => EqnRequirement::Vjp2(method),
            Operation::FwdSens2 => EqnRequirement::FwdSens2,
            Operation::ContinuousAdjoint2 => EqnRequirement::Adjoint2 {
                method,
                integrate_out: true,
            },
            Operation::SplitAdjoint2 => EqnRequirement::Adjoint2 {
                method,
                integrate_out: false,
            },
        }
    }
}

const FINAL_TIME: f64 = 5.0;
const T_EVAL: [f64; 6] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];

fn problem(desc: OdeCallbacksDesc<f64>) -> OdeSolverProblem<Eqn> {
    // SAFETY: the test callbacks are valid and use the documented lengths
    let eqn = unsafe { OdeCallbacks::<M>::new(desc, NalgebraContext::default()) }.unwrap();
    OdeBuilder::<M>::new()
        .p(vec![2.0])
        .build_from_eqn(eqn)
        .unwrap()
}

fn ones(nrows: usize, ncols: usize) -> M {
    let ctx = NalgebraContext::default();
    M::from_vec(nrows, ncols, vec![1.0; nrows * ncols], ctx)
}

/// Run `op` with `method` directly, without the check before the solve. Return whether the
/// solve succeeded, and the error the callbacks recorded (if any).
fn run(
    desc: OdeCallbacksDesc<f64>,
    op: Operation,
    method: OdeSolverType,
) -> (bool, Option<OdeCallbackError>) {
    let mut problem = problem(desc);
    let linear_solver = LinearSolverType::Default;
    let ok = match op {
        Operation::Solve => method
            .solve_dense::<M, Eqn, LS>(&mut problem, &T_EVAL)
            .is_ok(),
        Operation::FwdSens => method
            .solve_fwd_sens::<M, Eqn, LS>(&mut problem, &T_EVAL)
            .is_ok(),
        Operation::ContinuousAdjoint => {
            problem.integrate_out = true;
            method
                .solve_continuous_adjoint::<M, Eqn, LS>(&mut problem, FINAL_TIME)
                .is_ok()
        }
        Operation::SplitAdjoint => {
            let fwd = method.solve_adjoint_fwd::<M, Eqn, LS>(
                &mut problem,
                &T_EVAL,
                LinearSolverType::Default,
            );
            let error = problem.eqn.take_callback_error();
            let (ts, checkpoint) = match (fwd, error) {
                (Ok((soln, checkpoint)), None) => (soln.ts, checkpoint),
                (fwd, error) => return (fwd.is_ok(), error),
            };
            let dgdu = ones(problem.eqn.nout(), ts.len());
            method
                .solve_adjoint_bkwd::<M, Eqn, LS>(&mut problem, &checkpoint, &dgdu, &ts)
                .is_ok()
        }
        Operation::Vjp => {
            let fwd = method.solve_vjp_fwd::<M, Eqn, LS>(
                &mut problem,
                &T_EVAL,
                LinearSolverType::Default,
            );
            let error = problem.eqn.take_callback_error();
            let (nt, checkpoint) = match (fwd, error) {
                (Ok((soln, checkpoint)), None) => (soln.ts.len(), checkpoint),
                (fwd, error) => return (fwd.is_ok(), error),
            };
            let dgdu = ones(problem.eqn.nout(), nt);
            OdeSolverType::solve_vjp_bkwd::<M, Eqn>(&mut problem, &checkpoint, &dgdu).is_ok()
        }
        Operation::FwdSens2 => {
            ode_solver_type2::solve_fwd_sens2(&mut problem, method, linear_solver, &T_EVAL).is_ok()
        }
        Operation::ContinuousAdjoint2 => {
            problem.integrate_out = true;
            ode_solver_type2::solve_continuous_adjoint2(
                &mut problem,
                method,
                linear_solver,
                FINAL_TIME,
            )
            .is_ok()
        }
        Operation::SplitAdjoint2 => {
            let fwd =
                ode_solver_type2::solve_adjoint2_fwd(&mut problem, method, linear_solver, &T_EVAL);
            let error = problem.eqn.take_callback_error();
            let (nt, checkpoint) = match (fwd, error) {
                (Ok((soln, checkpoint)), None) => (soln.ts.len(), checkpoint),
                (fwd, error) => return (fwd.is_ok(), error),
            };
            let nout = problem.eqn.nout();
            ode_solver_type2::solve_adjoint2_bkwd(
                &mut problem,
                &checkpoint,
                &ones(nout, nt),
                &ones(nout, nout * nt),
            )
            .is_ok()
        }
        Operation::Vjp2 => {
            let fwd =
                ode_solver_type2::solve_vjp2_fwd(&mut problem, method, linear_solver, &T_EVAL);
            let error = problem.eqn.take_callback_error();
            let (nt, checkpoint) = match (fwd, error) {
                (Ok((soln, checkpoint)), None) => (soln.ts.len(), checkpoint),
                (fwd, error) => return (fwd.is_ok(), error),
            };
            let nout = problem.eqn.nout();
            ode_solver_type2::solve_vjp2_bkwd(
                &mut problem,
                &checkpoint,
                &ones(nout, nt),
                &ones(nout, nout * nt),
            )
            .is_ok()
        }
    };
    (ok, problem.eqn.take_callback_error())
}

const METHODS: [OdeSolverType; 4] = [
    OdeSolverType::Bdf,
    OdeSolverType::Esdirk34,
    OdeSolverType::TrBdf2,
    OdeSolverType::Tsit45,
];

const OPERATIONS: [Operation; 9] = [
    Operation::Solve,
    Operation::FwdSens,
    Operation::ContinuousAdjoint,
    Operation::SplitAdjoint,
    Operation::Vjp,
    Operation::FwdSens2,
    Operation::ContinuousAdjoint2,
    Operation::SplitAdjoint2,
    Operation::Vjp2,
];

/// Compare the requirement table with the callbacks that each solve of the model `full` calls.
/// Return the number of comparisons and the mismatches.
fn check_model(model_name: &str, full: OdeCallbacksDesc<f64>) -> (usize, Vec<String>) {
    let mut mismatches = Vec::new();
    let mut checked = 0;
    for op in OPERATIONS {
        for method in METHODS {
            // only compare where the solve works with every callback provided
            let baseline = std::panic::catch_unwind(AssertUnwindSafe(|| run(full, op, method)));
            match baseline {
                Ok((true, None)) => {}
                Ok((_, error)) => {
                    let no_mass_support =
                        full.mass.is_some() && matches!(method, OdeSolverType::Tsit45);
                    if !no_mass_support {
                        mismatches.push(format!(
                            "{model_name}, {op:?}, {method:?}: fails with every callback \
                             ({error:?})"
                        ));
                    }
                    continue;
                }
                Err(_) => {
                    mismatches.push(format!(
                        "{model_name}, {op:?}, {method:?}: panics with every callback"
                    ));
                    continue;
                }
            }
            for name in OPTIONAL {
                let Some(desc) = without(full, name) else {
                    continue;
                };
                let required = problem(desc)
                    .eqn
                    .check_requirement(op.requirement(method))
                    .is_err();
                let Ok((_, error)) =
                    std::panic::catch_unwind(AssertUnwindSafe(|| run(desc, op, method)))
                else {
                    mismatches.push(format!(
                        "{model_name}, {op:?}, {method:?}, without '{name}': panics"
                    ));
                    continue;
                };
                let called = matches!(
                    error,
                    Some(OdeCallbackError::Missing { callback }) if callback == name
                );
                checked += 1;
                if required != called {
                    mismatches.push(format!(
                        "{model_name}, {op:?}, {method:?}, without '{name}': \
                         the table {} it, the solve {} it",
                        if required {
                            "requires"
                        } else {
                            "does not require"
                        },
                        if called { "calls" } else { "does not call" },
                    ));
                }
            }
        }
    }
    (checked, mismatches)
}

#[test]
fn requirement_table_matches_the_callbacks_each_solve_calls() {
    // Compile with `DIFFSOL_MIRI_FULL=1` to run this test under Miri.
    if cfg!(miri) && option_env!("DIFFSOL_MIRI_FULL").is_none() {
        eprintln!("skipped under Miri: set DIFFSOL_MIRI_FULL=1 to run it");
        return;
    }
    let models = [
        ("plain", model(false, Event::None, false)),
        ("out", model(true, Event::None, false)),
        ("root", model(false, Event::Stop, false)),
        ("out + root", model(true, Event::Stop, false)),
        ("out + root/reset", model(true, Event::Reset, false)),
        ("out + mass", model(true, Event::None, true)),
        ("out + root + mass", model(true, Event::Stop, true)),
        ("out + root/reset + mass", model(true, Event::Reset, true)),
    ];
    // one thread for each model, to make the test shorter
    let results: Vec<_> = std::thread::scope(|scope| {
        let threads = models.map(|(name, model)| scope.spawn(move || check_model(name, model)));
        threads.map(|thread| thread.join().unwrap()).into()
    });
    let checked: usize = results.iter().map(|(checked, _)| checked).sum();
    let mismatches: Vec<String> = results.into_iter().flat_map(|(_, m)| m).collect();
    assert!(checked > 0);
    assert!(
        mismatches.is_empty(),
        "{} mismatches:\n{}",
        mismatches.len(),
        mismatches.join("\n")
    );
}
